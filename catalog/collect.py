#!/usr/bin/env python3
"""Collect candidate figures for the catalog from Wikimedia Commons (Gray 1918 PD, Blausen, NCI, Servier mirror).
Staging DB: /tmp/catdata/staging.db. Zero AI; text rules only. Per-image license recorded; unreadable license = rejected."""
import json, os, re, sqlite3, sys, time, urllib.request, urllib.parse, html, hashlib

UA = {"User-Agent": "LectureBridge-catalog/1.0 (https://github.com/ysf41-tgbridge/tg-drive-bridge; contact: youssefelsdeek41@gmail.com) python-urllib"}
OUT = "/tmp/catdata"; IMG = os.path.join(OUT, "images")
os.makedirs(IMG, exist_ok=True)

OKLIC = re.compile(r"^(cc[ -]?by [34]\.\d|cc0|public domain|pd\b|attribution)", re.I)
BAN = re.compile(r"penis|penile|glans|foreskin|scrot|testi|testicle|genital|phallus|clitor|vulva|labia|corpus (cavernosum|spongiosum)|self.?cath|condom|erect|circumcis|nude|naked|sexual|intercourse|arousal|explicit|pornograph|coitus|ejaculat.*photo", re.I)
BANTITLE = {"File:Gray1136.png", "File:Gray1156.png", "File:Female and Male Urethra.jpg",
            "File:Blausen 0400 FemaleReproSystem 02.png", "File:Blausen 0400 FemaleReproSystem 02b.png", "File:Foley Catheter.png"}
CHROME = re.compile(r"logo|icon|shackle|padlock|question book|commons-|wiktionary|wikidata|wikisource|wikibooks|wikipedia|wikimedia|aardvark|elephant|giraffe|zebra|lion|tiger|panda|leopard|eagle|bird|butterfly|insect|flower|ambox|stub|disambig|crystal |nuvola|OOjs|folder|sound|speaker|camera|portal|quiz|pinhead|unlabeled", re.I)
JUNK = re.compile(r"embryo|stain|slide|histolog|micrograph|x-?ray|radiograph|ct image|mri|ultrasound|surgery|intraoperative|specimen|cadaver|autopsy|patient|clinical|photograph of|museum|fossil|skeleton|skull|canis|canine|feline|\bcat\b|\bdog\b|equine|horse|bovine|porcine|murine|\brat\b|mouse|rabbit|veterinar|hernia|carcinoma|tumou?r|cancer cell|stones|mollusc|of animals|disease|pathology|infection", re.I)

def http(url, tries=4):
    for i in range(tries):
        time.sleep(0.3)
        try: return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30).read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and i < tries - 1: time.sleep(8 * (i + 1)); continue
            raise
        except Exception:
            if i < tries - 1: time.sleep(3); continue
            raise

def search(query, n=8):
    u = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "generator": "search", "gsrnamespace": 6, "gsrsearch": query, "gsrlimit": n,
        "prop": "imageinfo", "iiprop": "url|extmetadata|size|mime", "iiurlwidth": 900, "format": "json"})
    try: d = json.loads(http(u))
    except Exception as e: print("  search failed:", str(e)[:70], flush=True); return []
    out = []
    for p in sorted(d.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 99)):
        t = p["title"]
        if CHROME.search(t) or t in BANTITLE: continue
        ii = (p.get("imageinfo") or [{}])[0]; md = ii.get("extmetadata", {})
        lic = md.get("LicenseShortName", {}).get("value", "")
        if not ii.get("thumburl") or ii.get("mime") not in ("image/jpeg", "image/png", "image/svg+xml"): continue
        if ii.get("mime") != "image/svg+xml" and ii.get("width", 0) < 480: continue
        if not OKLIC.match(lic): continue
        cap = html.unescape(re.sub(r"<[^>]+>", "", md.get("ImageDescription", {}).get("value", "")))
        cap = re.sub(r"\s+", " ", cap).strip()[:280]
        if BAN.search(t + " " + cap) or JUNK.search(t): continue
        if re.search(r"[^\x00-\x7f]", t) or re.search(r"[-_ ](es|fr|de|pt|it|ru|zh|ja|ko|tr|pl|nl|sv|fi|uk|cs|hu|id|vi|he|fa|ar|sr|el|ro|hi|bn|ta|te|ur|fa|arz)(\.png|\.jpe?g|\.svg)$", t, re.I): continue
        out.append({"title": t, "thumb": ii["thumburl"], "page": ii.get("descriptionurl", ""), "license": lic,
                    "author": re.sub(r"<[^>]+>", "", md.get("Artist", {}).get("value", ""))[:90],
                    "credit": re.sub(r"<[^>]+>", "", md.get("Credit", {}).get("value", ""))[:120], "caption": cap or t[5:].rsplit(".", 1)[0]})
    return out

def queries_for(term):
    en = term["en"]; core3 = " ".join(en.split()[:3])
    qs = []
    for q, src in [
        ('incategory:"Gray\'s_Anatomy_plates" ' + core3, "Gray"),
        ('intitle:"Blausen" ' + core3 + " filetype:bitmap", "Blausen"),
        ('incategory:"SMART-Servier_Medical_Art" ' + core3, "Servier"),
        ('intitle:"Illu" ' + core3, "NCI"),
        (core3 + " anatomy diagram filetype:bitmap", "Commons"),
    ]: qs.append((q, src))
    for syn in term.get("syn", [])[:1]:
        c3 = " ".join(syn.split()[:3])
        qs.append(('incategory:"Gray\'s_Anatomy_plates" ' + c3, "Gray"))
        qs.append(('intitle:"Blausen" ' + c3 + " filetype:bitmap", "Blausen"))
    return qs

def main():
    terms = json.load(open("/tmp/br/catalog/terms.json"))["terms"]
    con = sqlite3.connect(os.path.join(OUT, "staging.db"))
    con.execute("""CREATE TABLE IF NOT EXISTS cand(term_id TEXT, title TEXT, thumb TEXT, page TEXT, license TEXT,
                   author TEXT, credit TEXT, caption TEXT, source TEXT, local TEXT, status TEXT DEFAULT 'new',
                   PRIMARY KEY(term_id, title))""")
    n_new = 0
    for t in terms:
        have = con.execute("SELECT COUNT(*) FROM cand WHERE term_id=?", (t["id"],)).fetchone()[0]
        if have >= 8: print(t["id"], "already", have); continue
        got = 0
        for q, src in queries_for(t):
            if got >= 8: break
            for x in search(q):
                if got >= 8: break
                h = hashlib.md5(x["title"].encode()).hexdigest()[:12]
                ext = ".png" if x["thumb"].lower().endswith(".png") else ".jpg"
                loc = os.path.join(IMG, h + ext)
                try:
                    if not os.path.exists(loc):
                        open(loc, "wb").write(http(x["thumb"]))
                    con.execute("INSERT OR IGNORE INTO cand VALUES(?,?,?,?,?,?,?,?,?,?,'new')",
                                (t["id"], x["title"], x["thumb"], x["page"], x["license"], x["author"], x["credit"], x["caption"], src, loc))
                    if con.total_changes: pass
                    got += 1; n_new += 1
                except Exception as e: print("  dl failed", x["title"][:50], str(e)[:50], flush=True)
        con.commit()
        print(f"{t['id']}: +{got} (total {have + got})", flush=True)
    tot = con.execute("SELECT COUNT(*) FROM cand").fetchone()[0]
    print("TOTAL candidates:", tot, "new:", n_new)

if __name__ == "__main__":
    main()
