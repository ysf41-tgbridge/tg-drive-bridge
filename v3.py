"""v3: audio-only transcript improvement (flag ASR_V3 / pipeline.json). Input is ONLY the first-pass transcript. Steps: (1) topic + auto glossary (Groq text) + course prior (priors/<course>.txt), (2) replace-only selector restoration (restore.py), (3) consensus pass: three independent proposers (block detector on Groq, whole-transcript Gemini, Gemini proposer+skeptic) propose (span -> English) fixes; a mapping is applied to all occurrences only if proposed 2+ times and not contradicted, word-bounded, 1-3 tokens, never touching Arabic function words. Every proposal and edit is logged. The raw transcript is kept. Any failure returns the input text unchanged."""
import os, re, json, pathlib, collections, time
import restore, lecture
AR = re.compile(r"^[\u0600-\u06FF\u0750-\u077F]+$"); LAT = re.compile(r"^[A-Za-z][A-Za-z\-']*$"); TS = re.compile(r"^\[\d+:\d+\]\s*")
TERM = re.compile(r"[A-Za-z][A-Za-z\-' ]{2,45}")
FOC = ["named anatomical parts, subdivisions, openings, folds and recesses", "glands, ducts, organs and neighbouring structures", "muscles, sphincters, fascia, ligaments and membranes",
       "arteries, veins, lymph nodes, nerves and plexuses", "histology, epithelium types, embryology and development",
       "physiology, clinical conditions, injuries, procedures, directions and standard English phrases lecturers say"]
def _j(r):
    if isinstance(r, str):
        r = r.strip()
        if r.startswith("```"): r = re.sub(r"^```(?:json)?|```$", "", r).strip()
        r = json.loads(r)
    return r if isinstance(r, dict) else {}
def groq(p, mo=2500, tries=2):
    """One block call in JSON mode. A parse failure here is almost always a truncated object (the reply hit
    max_tokens mid-edit), so the retry re-sends the SAME request with double the output budget instead of
    dropping this block's proposals for the whole lecture."""
    last = ""
    for a in range(tries):
        try: return _j(lecture.groq_chat(p, as_json=True, max_out=(mo if a == 0 else mo * 2)))
        except Exception as e:
            last = str(e)[:100]
            print("v3 groq call failed (try %d/%d):" % (a + 1, tries), last, flush=True)
            if a + 1 < tries: time.sleep(2)
    return {}
def slug(s): return re.sub(r"[^a-z0-9]+", "-", (s or "general").lower()).strip("-")[:40] or "general"
def valid_edit(span, en, text_line=None):
    toks = span.split()
    if not (1 <= len(toks) <= 3) or span.lower() == en.lower(): return False
    if not (all(AR.match(t) for t in toks) or all(LAT.match(t) for t in toks)): return False
    if any(t in restore.ARSTOP for t in toks): return False
    return bool(TERM.fullmatch(en)) and len(en.split()) <= 4
def build_glossary(text, topic_hint, prior):
    plain = TS.sub("", text) if False else re.sub(r"^\[\d+:\d+\]\s*", "", text, flags=re.M)
    head = plain[:3500] + "\n...\n" + plain[len(plain) // 2:len(plain) // 2 + 2500]
    t = groq("Below is a noisy Arabic-English (Egyptian) ASR transcript of a medical lecture" + (" titled %r" % topic_hint if topic_hint else "") + ". Return JSON {\"course\":str,\"topic\":str,\"subtopics\":[str]} naming the course (one or two words, e.g. anatomy) and the exact medical topic in English. Transcript:\n" + head)
    terms = []
    for f in FOC:
        r = groq("List up to 110 exact English medical terms in standard textbook spelling (lowercase unless proper noun) that a medical lecture on this topic could use: " + json.dumps(t) + ". Focus: " + f + ". Only terms you are sure exist in standard textbooks; no explanations. Return JSON {\"terms\":[str]}.")
        terms += [x.strip().lower() for x in (r.get("terms") or []) if isinstance(x, str) and 3 <= len(x) <= 45]
    terms = list(dict.fromkeys(terms))
    r = groq("These English terms were already listed for a lecture on " + json.dumps(t.get("topic")) + ": " + "; ".join(terms[:300]) + ". List up to 150 MORE exact textbook terms a lecturer on this topic could say that are NOT in that list. Return JSON {\"terms\":[str]}.")
    terms += [x.strip().lower() for x in (r.get("terms") or []) if isinstance(x, str) and 3 <= len(x) <= 45]
    words = re.findall(r"[A-Za-z][A-Za-z\-]{3,}(?: [A-Za-z][A-Za-z\-]{3,}){0,2}", plain)
    seeds = [w for w, c in collections.Counter(x.lower() for x in words).items() if c >= 1][:250]
    gl = list(dict.fromkeys(terms + list(prior) + seeds))
    return t, gl, terms
def detector(text):
    lines = text.split("\n"); props = []
    for b in range(0, len(lines), 20):
        blk = lines[b:b + 20]; body = "\n".join("%d|%s" % (i, TS.sub("", l)) for i, l in enumerate(blk))
        r = groq("Egyptian Arabic medical lecture, noisy ASR. Some English medical terms were written in Arabic letters (phonetic spelling, e.g. كيدني = kidney) or garbled. For each such span propose the exact English term. Rules: the span must be copied EXACTLY from the line (1-3 consecutive words); only genuine English medical/anatomical terms; do not translate ordinary Arabic words; do not guess if unsure. Return JSON {\"edits\":[{\"line\":int,\"span\":str,\"english\":str}]}. Lines:\n" + body, mo=6000)
        for e in r.get("edits") or []:
            if isinstance(e, dict) and "span" in e and "english" in e: props.append(("det", str(e["span"]).strip(), str(e["english"]).strip().lower()))
    return props
def gem(prompt, body, mo=30000, tries=2):
    """Same rule for the Gemini proposers: one failed call must not silently delete a third of the proposals."""
    for a in range(tries):
        try: return lecture.gemini_json(prompt, body, max_out=mo, think="medium")
        except Exception as e:
            print("v3 gemini call failed (try %d/%d):" % (a + 1, tries), str(e)[:100], flush=True)
            if a + 1 < tries: time.sleep(2)
    return {}
def _full_spans(n, size=120, cap=6):
    """Part boundaries for the whole-transcript proposer: ~120 lines a part, at most 6 parts."""
    parts = min(max(1, (n + size - 1) // size), cap)
    size = (n + parts - 1) // parts
    return [(i, min(n, i + size)) for i in range(0, n, size)]


def fullctx(text, hint):
    """One call for a short lecture, several for a long one. A single call on a 50-minute transcript
    collapsed to a handful of proposals (7 on Renal 8e against 117 on 8d), so the transcript is split
    and each part is tagged: the per-proposer counts then show full1, full2, ... instead of one full."""
    lines = text.split("\n"); spans = _full_spans(len(lines)); props = []
    for k, (a, b) in enumerate(spans):
        body = "\n".join("%d|%s" % (i, TS.sub("", lines[i])) for i in range(a, b))
        part = "" if len(spans) == 1 else " This is part %d of %d of the transcript and line numbers are global; only propose fixes for lines in this part." % (k + 1, len(spans))
        r = gem("This is a noisy ASR transcript (Egyptian Arabic with English medical terms) of ONE medical lecture." + part + " Use your understanding of the lecture to find English medical terms that the ASR wrote in Arabic letters or garbled, and give the exact standard English term. Rules: span copied EXACTLY from the line, 1-3 consecutive words; only genuine English medical terms that the lecturer evidently said; never translate ordinary Arabic words; never add content that was not said; skip when unsure. Possible terms (hint only): " + "; ".join(hint[:250]) + ". Return JSON {\"edits\":[{\"line\":int,\"span\":str,\"english\":str}]}.", body)
        tag = "full" if len(spans) == 1 else "full%d" % (k + 1)
        props += [(tag, str(e["span"]).strip(), str(e["english"]).strip().lower()) for e in (r.get("edits") or []) if isinstance(e, dict) and "span" in e and "english" in e]
    print("v3: full-context parts", [b - a for a, b in spans], flush=True)
    return props
def debate(text, topic):
    lines = text.split("\n"); n = len(lines); seg = (n + 2) // 3
    expert = str(topic.get("expert") or "medical educator")
    tp = gem("Read this ASR transcript of a medical lecture. Return JSON {\"topic\":str,\"expert\":str} where expert is the specific specialist who would teach it (e.g. 'renal physiologist').", "\n".join(lines[:60]), 2000)
    expert = str(tp.get("expert") or expert)[:60]; eds = []
    for a in range(0, n, seg):
        sb = "\n".join("%d|%s" % (i, TS.sub("", lines[i])) for i in range(a, min(n, a + seg)))
        r = gem("You are a " + expert + ". Propose fixes: English medical terms the ASR wrote in Arabic letters or garbled, in these lines (line numbers are global). Span copied EXACTLY from the line (1-3 words), exact standard English term, never add unsaid content. Return JSON {\"edits\":[{\"line\":int,\"span\":str,\"english\":str}]}.", sb, 12000)
        eds += [e for e in (r.get("edits") or []) if isinstance(e, dict) and "span" in e and "english" in e and "line" in e]
    items = []
    for k, e in enumerate(eds):
        try: i = int(e["line"]); items.append({"id": k, "span": str(e["span"]), "english": str(e["english"]), "context": lines[i] if 0 <= i < n else ""})
        except Exception: pass
    keep = set()
    for b in range(0, len(items), 20):
        sk = gem("You are a skeptical " + expert + " reviewing a junior's proposed term fixes. For EACH proposal check it against the context line: is the span really a rendering of that English term, is it what the lecturer would say here, does it avoid inventing unspoken words? Be strict; reject doubtful ones. Return JSON {\"verdicts\":[{\"id\":int,\"keep\":bool}]}. Proposals:\n" + json.dumps(items[b:b + 20], ensure_ascii=False), "(medical lecture)", 8000)
        keep |= {int(v["id"]) for v in (sk.get("verdicts") or []) if isinstance(v, dict) and v.get("keep") is True and str(v.get("id", "")).lstrip("-").isdigit()}
    return [("deb", it["span"].strip(), it["english"].strip().lower()) for it in items if it["id"] in keep]
def consensus(text, props, log):
    cnt = collections.Counter((s, e) for _, s, e in props if s and e); by = collections.defaultdict(dict)
    for (s, e), c in cnt.items(): by[s][e] = c
    out = text; applied = []
    for s, m in sorted(by.items(), key=lambda kv: -len(kv[0])):
        if len(m) != 1: continue
        e, c = next(iter(m.items()))
        if c < 2 or not valid_edit(s, e): continue
        pat = re.compile(r"(?<![\w])" + re.escape(s) + r"(?![\w])"); k = len(pat.findall(out))
        if k: out = pat.sub(e, out); applied.append({"span": s, "english": e, "votes": c, "occurrences": k})
    log["consensus_applied"] = applied
    return out
def improve(text, title, out_dir, prior_dir="priors", write_prior=False):
    log = {"title": title}
    try:
        topic, gl0, terms = build_glossary(text, title, [])
        course = slug(str(topic.get("course")))
        pf = pathlib.Path(prior_dir) / (course + ".txt")
        prior = [l.strip() for l in pf.read_text(encoding="utf-8").splitlines() if l.strip()] if pf.exists() else []
        gl = list(dict.fromkeys(terms + prior + [g for g in gl0 if g not in terms]))
        log.update({"topic": topic, "course": course, "glossary_size": len(gl), "prior_size": len(prior)})
        print("v3: course", course, "glossary", len(gl), "prior", len(prior), flush=True)
        t1, rlog = restore.restore_with_selector(text, gl, lambda p: groq(p))
        log["restore_applied"] = sum(1 for r in rlog if r.get("applied")); log["restore_log"] = rlog
        print("v3: restoration applied", log["restore_applied"], flush=True)
        props = detector(t1) + fullctx(t1, gl) + debate(t1, topic)
        log["proposals"] = [list(p) for p in props]
        print("v3: proposals by proposer", dict(collections.Counter(t for t, _, _ in props)), flush=True)
        log["unvetted"] = globals().get("UNVETTED", [0])[0]   # proposals kept without a skeptic verdict (see debate/_verdicts)
        print("v3: unvetted proposals", log["unvetted"], flush=True)
        final = consensus(t1, props, log)
        if lecture.flag("AR_FIX", "arfix"):   # Arabic letter repair: phrase library + two-proposer consensus proofread; replace-only, logged
            try:
                import arfix
                ph = arfix.load_phrases()
                final, plog = arfix.apply_phrases(final, ph)
                props2 = arfix.proofread(final, groq, lambda s: gem("", s))
                final, qlog = arfix.apply_consensus(final, props2)
                log["arfix"] = {"phrases": plog, "consensus": qlog}
                print("arfix: phrases", len(plog), "consensus", len(qlog), flush=True)
            except Exception as e:
                print("arfix failed, keeping text:", str(e)[:150], flush=True); log["arfix_error"] = str(e)[:200]
        print("v3: consensus edits", len(log["consensus_applied"]), "from", len(props), "proposals", flush=True)
        if write_prior:
            lat = collections.Counter(w.lower() for w in re.findall(r"[A-Za-z][A-Za-z\-]{3,}(?: [A-Za-z][A-Za-z\-]{3,}){0,2}", final))
            new = [w for w, c in lat.items() if c >= 2] + [a["english"] for a in log["consensus_applied"]]
            merged = list(dict.fromkeys(prior + new))[:400]
            pf.parent.mkdir(exist_ok=True); pf.write_text("\n".join(merged), encoding="utf-8"); log["prior_written"] = len(merged)
        return final, log
    except Exception as e:
        print("v3 failed, keeping first-pass transcript:", str(e)[:150], flush=True); log["error"] = str(e)[:200]
        return text, log
