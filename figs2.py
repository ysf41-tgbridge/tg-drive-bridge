import os
"""Stage-2 pictures v2: many free sources fetched in parallel (short timeouts), metadata first, only top candidates downloaded,
loose gate (explicit-genital + medical + relevance in ONE vision call per topic), 2-5 word captions. lv = the lecture module (helpers)."""
import re, json, time, base64, io, html, hashlib, urllib.request, urllib.parse, sys
from concurrent.futures import ThreadPoolExecutor

UA = {"User-Agent": "LectureBridge/1.0 (https://github.com/ysf41-tgbridge/tg-drive-bridge; private study tool) python-urllib"}
T = 9   # per-request timeout (s)
GEN = {"anatomy","anatomical","diagram","labeled","labelled","part","parts","section","overview","general","human","body","figure","scheme","schematic","drawing","view","male","female","structure","structures"}
BAD = re.compile(r"\b(mri|ct scan|ultrasound|histolog|micrograph|carcinoma|cancer|tumou?r|neoplasm|radiograph|x-ray|cadaver|surgery|surgical|photograph|fetus|embryo|cat|dog|rat|mouse|horse|cow)\b", re.I)

def _get(url, tries=5):
    """429 from Wikimedia/Openverse: wait Retry-After (or 4/8/16/30 s) and retry instead of losing the candidate; a cap of 3 parallel workers keeps the rate polite"""
    for i in range(tries):
        try: return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=T + 6).read()
        except urllib.error.HTTPError as e:
            if i == tries - 1: raise
            ra = 0
            try: ra = int(e.headers.get("Retry-After") or 0)
            except Exception: pass
            time.sleep(min(max(ra, [4, 8, 16, 30][min(i, 3)]) if e.code in (429, 503) else 1.5, 40))
        except Exception as e:
            if i == tries - 1: raise
            time.sleep(1.5)

def _stems(s): return {w[:6] for w in re.findall(r"[a-z]{4,}", (s or "").lower())} - {w[:6] for w in GEN}

def src_commons(q):
    u = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({"action":"query","generator":"search","gsrnamespace":6,"gsrsearch":q+" filetype:bitmap|drawing","gsrlimit":12,
        "prop":"imageinfo","iiprop":"url|extmetadata|size|mime","iiurlwidth":900,"format":"json"})
    d = json.loads(_get(u)); out = []
    for p in (d.get("query", {}).get("pages", {}) or {}).values():
        ii = (p.get("imageinfo") or [{}])[0]; md = ii.get("extmetadata", {}); lic = md.get("LicenseShortName", {}).get("value", "")
        if not ii.get("thumburl") or ii.get("mime") not in ("image/jpeg", "image/png", "image/svg+xml"): continue
        if not re.match(r"(cc[ -]by|cc0|public domain|pd|attribution)", lic, re.I) or re.search(r"\bnc\b|-nc", lic, re.I): continue
        if re.search(r"logo|icon|ambox|flag|map of|portrait|commons-", p["title"], re.I): continue
        if re.search(r"[-_ ](es|fr|de|pt|it|ru|zh|ja|ko|tr|pl|nl|sv|fi|uk|cs|hu|id|vi|he|fa|ar)\.(png|jpe?g|svg)$", p["title"], re.I): continue
        desc = re.sub(r"<[^>]+>", "", md.get("ImageDescription", {}).get("value", ""))
        out.append({"src": "commons", "id": p["title"], "title": p["title"][5:], "text": html.unescape(desc)[:300], "url": ii["thumburl"], "lic": lic, "svg": ii["mime"] == "image/svg+xml", "p": 1.0})
    return out

def src_openverse(q):
    u = "https://api.openverse.org/v1/images/?" + urllib.parse.urlencode({"q": q, "license": "cc0,pdm", "page_size": 12, "mature": "false"})
    d = json.loads(_get(u)); out = []
    for r in d.get("results", []):
        out.append({"src": "openverse", "id": r["id"], "title": r.get("title") or "", "text": " ".join(t.get("name", "") for t in (r.get("tags") or [])[:12]),
                    "url": r.get("thumbnail") or r.get("url"), "alt_url": r.get("url"), "lic": r.get("license", ""), "svg": False, "p": 0.9})
    return [o for o in out if o["url"]]

def src_wellcome(q):
    u = "https://api.wellcomecollection.org/catalogue/v2/images?" + urllib.parse.urlencode({"query": q, "locations.license": "pdm,cc-0", "pageSize": 12})
    d = json.loads(_get(u)); out = []
    for r in d.get("results", []):
        loc = (r.get("locations") or [{}])[0]; base = (loc.get("url") or "").replace("/info.json", "")
        if not base: continue
        out.append({"src": "wellcome", "id": r["id"], "title": (r.get("source") or {}).get("title", ""), "text": "", "url": base + "/full/!900,900/0/default.jpg", "lic": (loc.get("license") or {}).get("id", ""), "svg": False, "p": 0.8})
    return out

def src_openi(q):
    u = "https://openi.nlm.nih.gov/api/search?" + urllib.parse.urlencode({"query": q, "it": "xg", "m": 1, "n": 12})
    d = json.loads(_get(u)); out = []
    for r in d.get("list", []):
        if (r.get("ccLicense") or "") not in ("by", "bysa", "cc0", "pd"): continue
        img = r.get("image") or {}
        out.append({"src": "openi", "id": r.get("imgLarge", ""), "title": r.get("title", ""), "text": re.sub(r"<[^>]+>", "", str(img.get("caption", "")))[:300],
                    "url": "https://openi.nlm.nih.gov" + r["imgLarge"], "lic": "cc-" + r["ccLicense"], "svg": False, "p": 0.7})
    return out

def src_wikiart(q):
    u = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({"action":"query","generator":"images","titles":q,"redirects":1,"gimlimit":40,"prop":"imageinfo","iiprop":"url|extmetadata|size|mime","iiurlwidth":900,"format":"json"})
    d = json.loads(_get(u)); out = []
    for p in (d.get("query", {}).get("pages", {}) or {}).values():
        ii = (p.get("imageinfo") or [{}])[0]; md = ii.get("extmetadata", {}); lic = md.get("LicenseShortName", {}).get("value", "")
        if not ii.get("thumburl") or ii.get("mime") not in ("image/jpeg", "image/png", "image/svg+xml"): continue
        if not re.match(r"(cc[ -]by|cc0|public domain|pd|attribution)", lic, re.I) or re.search(r"\bnc\b|-nc", lic, re.I): continue
        if re.search(r"logo|icon|ambox|flag|commons-|edit|symbol|stub|question", p["title"], re.I): continue
        desc = re.sub(r"<[^>]+>", "", md.get("ImageDescription", {}).get("value", ""))
        out.append({"src": "wikiart", "id": p["title"], "title": p["title"].replace("File:", ""), "text": html.unescape(desc)[:300], "url": ii["thumburl"], "lic": lic, "svg": ii["mime"] == "image/svg+xml", "p": 1.1})
    return out

def src_commons_cat(q):
    return [dict(x, src="commonscat", p=1.1) for x in src_commons('incategory:"%s"' % q.replace(" ", "_"))]

SOURCES = [("commons", src_commons), ("wikiart", src_wikiart), ("commonscat", src_commons_cat), ("openverse", src_openverse), ("wellcome", src_wellcome)]   # Open-i times out from the runner IP: dropped

def search_topic(t, state, lv):
    STOPQ = {"and","of","the","in","a","an","to","for","with","on","by","its","overall","course","parts","part"}
    def words(x): return [w for w in re.findall(r"[A-Za-z]+", x or "") if w.lower() not in STOPQ and w.lower() not in ("labeled","labelled","diagram","schematic","view","anatomy")]
    qs = []
    hw = words(t.get("heading", ""))
    cand_q = [" ".join(hw[k:k+2]) for k in range(max(1, len(hw) - 1))] + [" ".join(hw[:3])]
    for q in (t.get("queries") or []): cand_q.append(" ".join(words(q)[:3]))
    cand_q.append((" ".join(hw[-1:]) + " anatomy").strip())
    for q in cand_q:
        q = q.strip()
        if len(q) > 3 and q.lower() not in [x.lower() for x in qs]: qs.append(q)
    qs = qs[:5]
    jobs = [(n, f, q) for qi, q in enumerate(qs) for n, f in SOURCES if n == "commons" or (qi < 2 and n not in ("wikiart", "commonscat"))]
    arts = [t.get("article")] if t.get("article") else []
    arts += [" ".join(hw[-2:]).title(), " ".join(hw[-1:]).title()] if hw else []
    for a in dict.fromkeys([x for x in arts if x]): jobs.append(("wikiart", src_wikiart, a))
    for a in dict.fromkeys([x for x in arts[:2] if x]): jobs.append(("commonscat", src_commons_cat, a))
    def run(j):
        n, f, q = j
        key = "f2s|" + n + "|" + q
        c = state / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".s2.json")
        if c.exists(): return json.loads(c.read_text())
        try: r = f(q)
        except Exception as e: print(f"  src {n} '{q[:40]}' failed {str(e)[:60]}", flush=True); return []
        if r: c.write_text(json.dumps(r))
        return r
    with ThreadPoolExecutor(3) as ex: res = list(ex.map(run, jobs))
    seen, cands = set(), []
    for r in res:
        for x in r:
            k = re.sub(r"[^a-z0-9]", "", x["title"].lower())[:40] or x["id"]
            if k in seen or x["id"] in lv.USED or x["title"] in lv.USED: continue
            seen.add(k); cands.append(x)
    cw = _stems(" ".join([t.get("heading", "")] + list(t.get("queries") or [])[:2]))
    def score(x):
        tw = _stems(x["title"]); dw = _stems(x["text"])
        s = 2.0 * len(tw & cw) + 1.0 * len(dw & cw)
        if x["svg"]: s += 1.0
        if BAD.search(x["title"] + " " + x["text"]): s -= 4
        if re.search(r"gray|anatom|urethra|bladder|pelvi|prostat|perine|sphincter|urinar", x["title"] + " " + x["text"], re.I): s += 1
        return s * x["p"]
    for c in cands: c['_s'] = score(c)
    cands.sort(key=score, reverse=True)
    print(f"fig2 '{t.get('heading','')}': {len(cands)} candidates; top: " + " | ".join(f"{c['src']}:{c['title'][:40]}" for c in cands[:3]), flush=True)
    return [c for c in cands if score(c) > 0][:4]

def fetch_img(c):
    for u in (c["url"], c.get("alt_url")):
        if not u: continue
        try:
            raw = _get(u)
            from PIL import Image
            im = Image.open(io.BytesIO(raw)); im.load()
            if min(im.size) < 250: return None
            if im.mode in ("P", "RGBA", "LA"): im = im.convert("RGBA"); bg = Image.new("RGB", im.size, "white"); bg.paste(im, mask=im.split()[-1]); im = bg
            else: im = im.convert("RGB")
            im.thumbnail((1000, 1000)); buf = io.BytesIO(); im.save(buf, "JPEG", quality=85)
            return dict(c, b64=base64.b64encode(buf.getvalue()).decode(), mime="image/jpeg")
        except Exception as e: print("  fetch failed", c["src"], str(e)[:50], flush=True)
    return None

GATE = """For each image I give the intended lecture topic. Return per image: explicit = true if it is a photograph or realistic picture of external genitalia (penis, glans, scrotum, vulva, anus) in any state; schematic plates, sagittal sections, internal organs and labelled diagrams are NOT explicit. medical = true only if it is a clear anatomical or medical DIAGRAM, plate or schematic (not a photograph of a body, a microscope picture, a pattern, a poster or infographic with logos or social icons, a logo, a map, an animal or an unrelated object). rel = 0, 1 or 2: 2 = shows the topic's main structure, 1 = related urinary/pelvic/reproductive anatomy that helps the topic, 0 = unrelated. sexes = "male", "female", "both" (plate shows both male and female anatomy side by side or labels both) or "none" (sex-neutral organ, e.g. kidney or pelvic floor muscles). credit = true if a source/author/institute credit or watermark text is visible at an edge. Return JSON only: {"verdicts":[{"i":1,"explicit":false,"medical":true,"rel":2,"sexes":"male","credit":false}]}"""

def gate_topic(t, imgs, lv):
    prompt = GATE + "\n\n" + "\n".join(f"Image {j}: topic = {t.get('heading','')}" for j in range(1, len(imgs) + 1))
    shr = [lv._shrink(x["b64"], x["mime"], 420) for x in imgs]
    import os; os.environ["VIS_TRIES"] = "1"
    try: raw = lv.groq_vision(prompt, shr)
    except Exception as e:
        print("  groq gate failed:", str(e)[:70], flush=True)
        if os.environ.get("_GEM_VIS_DEAD"): return None
        try: raw = lv.gemini_vision(prompt, shr); print("  gate via gemini vision", flush=True)   # second vision engine so a Groq rate limit does not drop every figure
        except Exception as e2:
            print("  gemini gate failed:", str(e2)[:70], flush=True)
            if "429" in str(e2): os.environ["_GEM_VIS_DEAD"] = "1"
            return None
    try: return {int(v["i"]): v for v in json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip()).strip())["verdicts"]}
    except Exception as e: print("  gate parse failed", str(e)[:60], flush=True); return None

def caption(t, f, lv):
    if t.get("caption"): return t["caption"]
    head = str(t.get("heading") or "").strip()
    try:
        j = lv.groq_chat('Write a 2-5 word Flow-style anatomical figure caption for a medical lecture note. Name only the primary structure or view. No articles, no punctuation, no verbs, no source or author names. Topic: %s. Source title: %s. Return JSON {"caption": str}.' % (head, re.sub(r"\.(svg|png|jpg|jpeg)$", "", f.get("title", ""), flags=re.I)[:100]), as_json=True)
        if isinstance(j, str): j = json.loads(re.sub(r"^```(?:json)?|```$", "", j.strip()).strip())
        c = re.sub(r"\s+", " ", str((j or {}).get("caption") or "")).strip().strip('"').rstrip(".")
        if 1 <= len(c.split()) <= 6 and not re.search(r"gray|wikimedia|commons|cc[ -]by|public domain|wellcome|nih|openverse", c, re.I): return c.title().replace("Of","of").replace("And","and")
    except Exception as e: print("  caption failed", str(e)[:60], flush=True)
    return " ".join(head.split()[:5]).title()

VISION = {"ok": __import__("os").environ.get("FIGS2_VISION", "1") == "1"}   # Groq/Gemini vision quota is exhausted most days and its retries cost minutes: first failed call turns it off for the run
GENW = re.compile(r"penis|glans|scrot|testi|vulva|clitor|labia|foreskin|prepuce|circumcis|uncircumcis|phallus|erect|nude|naked|orifice|meatus|opening", re.I)
CUE = re.compile(r"diagram|schem|section|sagittal|coronal|gray|plate|illustrat|labell?ed|anatomy of|svg|drawing|plan|cross", re.I)
NONMED = re.compile(r"erotic|porn|boudoir|pin-?up|glamou?r|fetish|cosplay|selfie|dating|sculpture|painting|statue|logo|banner|cover|shutterstock|getty|alamy|watermark|poster|infographic|pattern|texture|cartoon", re.I)
MEDSIG = re.compile(r"anatom|urethr|bladder|prostat|pelvi|perine|sphincter|urinar|ureter|kidney|renal|gray|lymph|vagin|uter|ovar|muscle|diaphragm|genit|reproduct|urogen|sagittal|coronal", re.I)

FEMW = re.compile(r"female|vagin|uter|ovar|clitor|vulva|labia|womb|woman|women|both sexes|male and female|male & female|female and male|cervix|fallopian", re.I)
MALEW = re.compile(r"membranous|bulbar|prostatic|\bmale\b|\bmen\b|prostat|penile|penis|testi|scrot|seminal|ejaculat|epididym|vas deferens|bulbourethral|spongy", re.I)
def scope(t):
    tx = " ".join([t.get("heading", "")] + list(t.get("queries") or []))
    f, m = bool(FEMW.search(tx)), bool(MALEW.search(tx))
    return "male" if m and not f else "female" if f and not m else "any"

# plates the vision gate judged as female or both-sex (kept here so the metadata-only fallback does not re-pick them for single-sex topics)
SEXDENY = {"male": re.compile(r"Anatomy of the lymphatic system|TE-Lymphatic system|Female and Male Urethra|Male and female urethra|Position of the urinary bladder 1|Anatomytool Male and female", re.I)}

ALLDENY = re.compile(r"Pelvic-floor-of-human|Muscles? of the (Pelvic Floor|Perineum)|Urinary system\.svg|Position of the urinary bladder", re.I)   # seen by eye: female-only pelvic floor plate; unlabeled numbered urinary schematic

def det_gate(x, t):
    """metadata-only gates: license/source (already filtered at search), medical signal, non-medical blocklist, photo-of-genitals guard, size."""
    txt = x["title"] + " " + x["text"]
    if NONMED.search(txt) or BAD.search(txt) or re.search(r"histolog|microanat|micro|sinus|persist|visuali|adenocarcin|dissertation|stricture|hypospad|unlabell?ed|\bct\b|\bmri\b|mice|mouse|infographic|tutorial|\bhole\b|being opened|large male|disorders|diseases|malform|trauma|injur|catheter|tube", txt, re.I): return False
    if not (MEDSIG.search(txt) or x["src"] == "wellcome"): return False
    if not x["svg"] and GENW.search(txt) and not CUE.search(x["title"]): return False   # a bare photo about genital parts: out (explicit in the plain obvious sense)
    if re.search(r"\.(jpe?g)$", x["title"], re.I) and not CUE.search(txt) and not x["src"] == "wellcome" and GENW.search(txt): return False
    if ALLDENY.search(x["title"]): return False
    sc = scope(t)
    if sc in SEXDENY and SEXDENY[sc].search(x["title"]): return False
    if sc in ("male", "female") and re.search(r"male and female|female and male|male & female|female & male|both sexes|\bmale/female|comparison|\bvs\b|versus", txt, re.I): return False
    if sc == "male" and FEMW.search(txt): return False
    if sc == "female" and MALEW.search(txt) and not re.search(r"female", txt, re.I): return False
    if x.get("_s", 0) < 2: return False   # needs real topic overlap
    return True

def vision_check(t, imgs, lv):
    """second opinion (explicit/medical/relevance/sex scope). Per-minute 429: wait out the window (max 2 waits in a row), then try again; two failed retries in a row = daily quota, vision off for the run."""
    if VISION.get("dead"): return None
    for k in range(3):
        wait = VISION.get("until", 0) - time.time()
        if wait > 0:
            if k == 0 and scope(t) == "any": return None
            time.sleep(min(wait, 70))
        v = gate_topic(t, imgs, lv)
        if v is not None: VISION["fails"] = 0; return v
        VISION["fails"] = VISION.get("fails", 0) + 1; VISION["until"] = time.time() + 65
        if VISION["fails"] >= 3: VISION["dead"] = True; print("  vision quota gone: metadata gates only", flush=True); return None
        print("  vision rate-limited: waiting for the window", flush=True)
    return None

def pinned_cands(t):
    import urllib.parse as up
    return [{"src": "commons", "id": "pin:" + n, "title": n, "text": "", "svg": False, "_s": 9, "pinned": True, "url": "https://commons.wikimedia.org/wiki/Special:FilePath/" + up.quote(n.replace(" ", "_")) + "?width=1000"} for n in (t.get("pin") or [])]

def prep_topic(t, state, lv):
    if t.get("pin"):   # plates chosen by eye (labeled Gray/Commons plates, sex scope checked by hand); vision only vetoes
        with ThreadPoolExecutor(3) as ex: return [i for i in ex.map(fetch_img, pinned_cands(t)) if i]
    cands = search_topic(t, state, lv)[:10]
    with ThreadPoolExecutor(3) as ex: return [i for i in ex.map(fetch_img, cands) if i]

def pick_from(t, allimgs, lv):
    if allimgs and allimgs[0].get("pinned"):
        for x in allimgs:
            v = vision_check(t, [x], lv)
            d = (v or {}).get(1) or {}
            if v is not None and d.get("explicit"): print("  pinned vetoed by vision:", x["title"], flush=True); continue
            print("  pick(pinned)", x["title"], "vision", "ok" if v is not None else "n/a", flush=True); return x | {"_credit": False}
        return None
    ok = [x for x in allimgs if det_gate(x, t)]
    ok.sort(key=lambda x: x.get("_s", 0), reverse=True)
    for x in allimgs:
        if x not in ok: print(f"  skip(meta) {x['src']}:{x['title'][:50]} s={x.get('_s',0):.1f}", flush=True)
    for c0 in range(0, len(ok), 3):
        imgs = ok[c0:c0 + 3]
        v = vision_check(t, imgs, lv)
        if v is None:
            # strict metadata-only path (vision down): only a labeled plate with strong topic overlap, a single-sex scope that is not contradicted, drawing/svg or titled plate, never a bare photo
            sc = scope(t)
            for x in ok:
                txt = x["title"] + " " + x["text"]
                if x.get("_s", 0) >= 3 and x["src"] in ("commons", "commonscat", "wellcome") and sc in ("male", "female") and (x["svg"] or CUE.search(txt)) and not GENW.search(txt):
                    print("  no vision verdict: strict metadata pick", x["title"][:60], "s=%.1f" % x.get("_s", 0), flush=True); return x | {"_credit": False}
            print("  no vision verdict for this topic and no strict metadata candidate: no figure", flush=True); return None
        best = None
        for j, x in enumerate(imgs, 1):
            d = v.get(j) or {}
            print(f"  gate {x['src']}:{x['title'][:45]} explicit={d.get('explicit')} medical={d.get('medical')} rel={d.get('rel')} sexes={d.get('sexes')} credit={d.get('credit')}", flush=True)
            sx = str(d.get("sexes") or "none").lower(); sc = scope(t)
            if (sc == "male" and sx in ("female", "both")) or (sc == "female" and sx in ("male", "both")): print("    sex mismatch", sx, flush=True); continue
            if d.get("explicit") or not d.get("medical") or int(d.get("rel") or 0) < 1: continue
            if best is None or int(d.get("rel") or 0) > best[0]: best = (int(d.get("rel") or 0), x, d)
        if best: return best[1] | {"_credit": bool(best[2].get("credit"))}
    return None

def build(topics, state, lv):
    """returns list aligned with topics: figure dict (with b64) or None. Search+download in parallel, vision gate one topic at a time (Groq vision rate limit)."""
    with ThreadPoolExecutor(2) as ex: pre = list(ex.map(lambda t: prep_topic(t, state, lv), topics))
    out, used = [], set()
    for t, imgs in zip(topics, pre):
        imgs = [x for x in imgs if x["id"] not in used and x["title"] not in used]
        f = pick_from(t, imgs, lv) if imgs else None
        if f: used.add(f["id"]); used.add(f["title"]); lv.USED.add(f["id"])
        out.append(f)
    return out

def render(d, figs, lv):
    h = f"<div class=banner>{lv.E(d['title'])}</div>"; n = 0
    for t, f in zip(d["topics"], figs):
        if not f: continue
        if f.get("_credit"): f = lv.strip_credit(dict(f, title=f["title"]))
        n += 1; h += f"<div class=sec><b>{n:02d}</b>{lv.E(t['heading'])}</div>" + f"<div class=fig><img src='data:{f['mime']};base64,{f['b64']}'><div class=cap>{lv.E(caption(t, f, lv))}</div></div>"
    return lv.page(d["title"], h), n
