#!/usr/bin/env python3
"""Lab-only: automatic per-lecture glossary (no hand list, no Flow text). topic from T1 text -> Groq text proposes textbook terms -> Wikipedia title validation -> restoration with each variant. Writes glossaries + restored texts."""
import sys, os, re, json, urllib.request, urllib.parse
import restore, lecture
sys.excepthook = lambda t, v, tb: (print("autogloss crashed:", repr(v)[:300], flush=True), sys.exit(0))
out = sys.argv[2]; os.makedirs(out, exist_ok=True)
text = open("lab_t1_clean.txt", encoding="utf-8").read()
plain = re.sub(r"^\[\d+:\d+\]\s*", "", text, flags=re.M)
def llm(p, as_json=True):
    r = lecture.groq_chat(p, as_json=as_json)
    if isinstance(r, str):
        r = r.strip()
        if r.startswith("```"): r = re.sub(r"^```(?:json)?|```$", "", r).strip()
        r = json.loads(r)
    return r
# 1 topic from the first pass only
head = plain[:3500] + "\n...\n" + plain[len(plain)//2:len(plain)//2+2500]
t = llm("Below is a noisy Arabic-English (Egyptian) ASR transcript of a medical lecture. Return JSON {\"course\":str,\"topic\":str,\"subtopics\":[str]} naming the course (e.g. anatomy) and the exact medical topic in English. Transcript:\n" + head)
topic = t if isinstance(t, dict) else {}
print("topic", json.dumps(topic)[:400], flush=True)
# 2 term proposal, two calls (anatomy structures; clinical/physiology/histology terms)
terms = []
for focus in ("anatomical structures, parts, glands, muscles, nerves, vessels and spaces", "histology, physiology, clinical and embryology terms, adjectives and standard phrases a lecturer would say in English"):
    r = llm("List up to 130 exact English medical terms in standard textbook spelling (lowercase unless proper noun) that an undergraduate medical lecture on this topic would use: " + json.dumps(topic) + ". Focus: " + focus + ". Only terms you are sure exist in standard textbooks; no explanations. Return JSON {\"terms\":[str]}.")
    terms += [x.strip() for x in (r.get("terms") if isinstance(r, dict) else []) if isinstance(x, str) and 3 <= len(x) <= 45]
terms = list(dict.fromkeys(t.lower() for t in terms))
print("proposed", len(terms), flush=True)
# 3 Wikipedia validation
def wiki_ok(batch):
    ok = {}
    q = urllib.parse.urlencode({"action": "query", "titles": "|".join(batch), "redirects": 1, "format": "json"})
    req = urllib.request.Request("https://en.wikipedia.org/w/api.php?" + q, headers={"User-Agent": "lab-glossary/0.1"})
    d = json.load(urllib.request.urlopen(req, timeout=30))["query"]
    norm = {n["from"]: n["to"] for n in d.get("normalized", [])}; red = {r["from"]: r["to"] for r in d.get("redirects", [])}
    pages = {p["title"]: ("missing" not in p) for p in d["pages"].values()}
    for b in batch:
        x = norm.get(b, b); x = red.get(x, x); ok[b] = pages.get(x, False)
    return ok
val = {}
try:
    for i in range(0, len(terms), 40): val.update(wiki_ok(terms[i:i+40]))
except Exception as e: print("wiki fail", str(e)[:150], flush=True)
valid = [t for t in terms if val.get(t)]
print("wikipedia validated", len(valid), "of", len(terms), flush=True)
# 4 ASR-seeded Latin words (in the transcript itself), kept only when validated
words = re.findall(r"[A-Za-z][A-Za-z\-]{3,}(?: [A-Za-z][A-Za-z\-]{3,}){0,2}", plain)
cnt = {}
for w in words: cnt[w.lower()] = cnt.get(w.lower(), 0) + 1
seeds = [w for w, c in cnt.items() if c >= 1][:200]
sval = {}
try:
    for i in range(0, len(seeds), 40): sval.update(wiki_ok(seeds[i:i+40]))
except Exception as e: print("wiki seed fail", str(e)[:150], flush=True)
seed_ok = [w for w in seeds if sval.get(w)]
print("seeds", len(seeds), "validated", len(seed_ok), flush=True)
variants = {"V": list(dict.fromkeys(valid + seed_ok)), "VU": list(dict.fromkeys(terms + seed_ok))}
json.dump({"topic": topic, "proposed": terms, "validated": valid, "seeds": seeds, "seed_ok": seed_ok}, open(f"{out}/autogloss_raw.json", "w"), ensure_ascii=False, indent=1)
calls = {"n": 0}
def sel(p):
    calls["n"] += 1
    try: r = llm(p); return r if isinstance(r, dict) else {}
    except Exception as e: print("llm fail", str(e)[:120], flush=True); return {}
for name, g in variants.items():
    open(f"{out}/gloss_{name}.txt", "w", encoding="utf-8").write("\n".join(g))
    t2, log = restore.restore_with_selector(text, g, sel)
    open(f"{out}/restored_{name}.txt", "w", encoding="utf-8").write(t2)
    json.dump(log, open(f"{out}/log_{name}.json", "w"), ensure_ascii=False)
    print("variant", name, "glossary", len(g), "cands", len(log), "applied", sum(1 for r in log if r["applied"]), flush=True)
