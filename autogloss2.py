#!/usr/bin/env python3
"""Lab-only: bigger automatic glossary (6 focused LLM calls, 400+ terms) from the first-pass transcript only, validated against free lexicons: Wikipedia titles OR MeSH exact (NLM lookup API), singular/plural variants. Also measures validator recall on the hand list. Variants V2 (validated) and V2U (all) are run through the same selector restoration."""
import sys, os, re, json, time, urllib.request, urllib.parse
import restore, lecture
sys.excepthook = lambda t, v, tb: (print("autogloss2 crashed:", repr(v)[:300], flush=True), sys.exit(0))
out = sys.argv[2]; os.makedirs(out, exist_ok=True)
text = open("lab_t1_clean.txt", encoding="utf-8").read()
plain = re.sub(r"^\[\d+:\d+\]\s*", "", text, flags=re.M)
def llm(p):
    try: r = lecture.groq_chat(p, as_json=True)
    except Exception: time.sleep(5); r = lecture.groq_chat(p, as_json=True)
    if isinstance(r, str):
        r = r.strip()
        if r.startswith("```"): r = re.sub(r"^```(?:json)?|```$", "", r).strip()
        r = json.loads(r)
    return r
def get(url):
    for k in range(4):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "lab-glossary/0.2"}), timeout=30))
        except urllib.error.HTTPError as e:
            if e.code == 429: time.sleep(5 * (k + 1)); continue
            return None
        except Exception: time.sleep(2)
    return None
def variants_of(t):
    t = t.strip(); v = {t}
    v.add(t + "s") if not t.endswith("s") else v.add(t[:-1])
    if t.endswith("y"): v.add(t[:-1] + "ies")
    return list(v)
def wiki(batch):
    q = urllib.parse.urlencode({"action": "query", "titles": "|".join(batch), "redirects": 1, "format": "json"})
    d = get("https://en.wikipedia.org/w/api.php?" + q)
    if not d or "query" not in d: return {b: False for b in batch}
    d = d["query"]; norm = {n["from"]: n["to"] for n in d.get("normalized", [])}; red = {r["from"]: r["to"] for r in d.get("redirects", [])}
    pages = {p["title"]: ("missing" not in p) for p in d["pages"].values()}
    res = {}
    for b in batch:
        x = norm.get(b, b); x = red.get(x, x); res[b] = pages.get(x, False)
    return res
def mesh(t):
    for v in variants_of(t):
        d = get("https://id.nlm.nih.gov/mesh/lookup/term?match=exact&limit=1&label=" + urllib.parse.quote(v))
        if d: return True
        time.sleep(0.1)
    return False
def validate(terms):
    w = {}
    for i in range(0, len(terms), 40):
        batch = terms[i:i+40]; b2 = []; m = {}
        for t in batch:
            for v in variants_of(t): b2.append(v); m[v] = t
        r = wiki(list(dict.fromkeys(b2)))
        for v, ok in r.items():
            if ok: w[m[v]] = True
        time.sleep(0.3)
    res = {}
    for t in terms:
        wk = bool(w.get(t)); ms = wk or mesh(t)
        res[t] = {"wiki": wk, "ok": wk or ms}
    return res
head = plain[:3500] + "\n...\n" + plain[len(plain)//2:len(plain)//2+2500]
tp = llm("Below is a noisy Arabic-English (Egyptian) ASR transcript of a medical lecture. Return JSON {\"course\":str,\"topic\":str,\"subtopics\":[str]} naming the course and the exact medical topic in English. Transcript:\n" + head)
topic = tp if isinstance(tp, dict) else {}; print("topic", json.dumps(topic)[:300], flush=True)
FOC = ["named anatomical parts, subdivisions, openings, folds and recesses", "glands, ducts, organs and neighbouring structures", "muscles, sphincters, fascia, ligaments and membranes", "arteries, veins, lymph nodes, nerves and plexuses", "histology, epithelium types, embryology and development", "physiology, clinical conditions, injuries, procedures, directions and standard English phrases lecturers say"]
terms = []
for f in FOC:
    try:
        r = llm("List up to 110 exact English medical terms in standard textbook spelling (lowercase unless proper noun) that a medical lecture on this topic could use: " + json.dumps(topic) + ". Focus: " + f + ". Only terms you are sure exist in standard textbooks; no explanations. Return JSON {\"terms\":[str]}.")
        terms += [x.strip().lower() for x in (r.get("terms") if isinstance(r, dict) else []) if isinstance(x, str) and 3 <= len(x) <= 45]
    except Exception as e: print("focus fail", str(e)[:100], flush=True)
terms = list(dict.fromkeys(terms))
try:
    r = llm("These English terms were already listed for a lecture on " + json.dumps(topic.get("topic")) + ": " + "; ".join(terms[:300]) + ". List up to 150 MORE exact textbook terms a lecturer on this topic could say that are NOT in that list (include synonyms, Latin names and common adjectives). Return JSON {\"terms\":[str]}.")
    terms += [x.strip().lower() for x in (r.get("terms") if isinstance(r, dict) else []) if isinstance(x, str) and 3 <= len(x) <= 45]
except Exception as e: print("extra fail", str(e)[:100], flush=True)
terms = list(dict.fromkeys(terms)); print("proposed", len(terms), flush=True)
val = validate(terms)
words = re.findall(r"[A-Za-z][A-Za-z\-]{3,}(?: [A-Za-z][A-Za-z\-]{3,}){0,2}", plain)
seeds = list(dict.fromkeys(w.lower() for w in words))[:250]
sval = validate(seeds)
hand = [l.strip().lower() for l in open("glossaries/urinary-restore-v2.txt", encoding="utf-8") if l.strip()]
hv = validate(hand)
print("validator recall on hand list: wiki %.2f, wiki+mesh %.2f (n=%d)" % (sum(v["wiki"] for v in hv.values()) / len(hand), sum(v["ok"] for v in hv.values()) / len(hand), len(hand)), flush=True)
print("proposed", len(terms), "valid(wiki)", sum(v["wiki"] for v in val.values()), "valid(wiki+mesh)", sum(v["ok"] for v in val.values()), "hand terms covered by proposal", len(set(hand) & set(terms)), flush=True)
valid = [t for t in terms if val[t]["ok"]]; sok = [t for t in seeds if sval[t]["ok"]]
V = {"V2": list(dict.fromkeys(valid + sok)), "V2U": list(dict.fromkeys(terms + sok))}
json.dump({"topic": topic, "proposed": terms, "val": val, "seeds_ok": sok, "hand_validator": hv}, open(f"{out}/autogloss2_raw.json", "w"), ensure_ascii=False, indent=1)
def sel(p):
    try: r = llm(p); return r if isinstance(r, dict) else {}
    except Exception as e: print("llm fail", str(e)[:100], flush=True); return {}
for name, g in V.items():
    open(f"{out}/gloss_{name}.txt", "w", encoding="utf-8").write("\n".join(g))
    t2, log = restore.restore_with_selector(text, g, sel)
    open(f"{out}/restored_{name}.txt", "w", encoding="utf-8").write(t2); json.dump(log, open(f"{out}/log_{name}.json", "w"), ensure_ascii=False)
    print("variant", name, "glossary", len(g), "cands", len(log), "applied", sum(1 for r in log if r["applied"]), flush=True)
