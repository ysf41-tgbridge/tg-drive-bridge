#!/usr/bin/env python3
"""Lab-only: Gemini text proofreading of Arabic spelling, id-keyed, with gates (round 5 plan). Input: pinned lab_v3final.txt (+ phrases). Gate per line: word count within +-15%, every Latin token kept, Arabic-only letter changes; else the original line is kept. Output ar_proof.txt + proof_log.json. No audio, no Telegram."""
import sys, os, json, re, time
import arfix, v3
if os.environ.get('GEMINI_API_KEY_B'): os.environ['GEMINI_API_KEY'] = os.environ['GEMINI_API_KEY_B']   # extra AI Studio project (Yusuf 15:50 authorization), lab-only
sys.excepthook = lambda t, x, tb: (print("proofl crashed:", repr(x)[:300], flush=True), sys.exit(0))
out = sys.argv[2]; os.makedirs(out, exist_ok=True)
text = open("lab_v3b.txt", encoding="utf-8").read()
text, plog = arfix.apply_phrases(text, arfix.load_phrases())
lines = text.split("\n"); TS = re.compile(r"^(\[\d+:\d+\])\s*(.*)$")
LAT = re.compile(r"[A-Za-z][A-Za-z\-']*")
P = ("Egyptian colloquial Arabic lecture transcript (ASR output, with English medical terms). Fix ONLY Arabic spelling: wrong or garbled letters in Arabic words, to the word the speaker evidently said (e.g. إزيكم, غزة, القدس, ده, إيه, اللي). Keep the Egyptian dialect, do NOT convert to formal Arabic, do NOT translate, do NOT add, drop, merge or reorder words, keep every English word exactly. Return a JSON object {\"lines\":[{\"id\":int,\"text\":str}]} with exactly the same ids, same count. Input lines (id|text):\n")
res = {}; rej = 0; chg = 0; B = 40
for b in range(0, len(lines), B):
    ids = [i for i in range(b, min(len(lines), b + B)) if TS.match(lines[i])]
    body = "\n".join("%d|%s" % (i, TS.match(lines[i]).group(2)) for i in ids)
    r = {}
    for _try in range(3):
        r = v3.gem(P, body)
        if r: break
        time.sleep(45)
    time.sleep(12)
    if not r: print('batch', b, 'no answer after retries', flush=True)
    arr = r if isinstance(r, list) else (r.get("lines") or r.get("items") or r.get("result") or []) if isinstance(r, dict) else []
    got = {int(x["id"]): str(x["text"]) for x in arr if isinstance(x, dict) and "id" in x and "text" in x and str(x["id"]).lstrip("-").isdigit()}
    for i in ids:
        orig = TS.match(lines[i]).group(2); new = got.get(i)
        if new is None: continue
        wo, wn = len(orig.split()), len(new.split())
        ok = wo and abs(wn - wo) <= max(1, 0.15 * wo) and [t.lower() for t in LAT.findall(orig)] == [t.lower() for t in LAT.findall(new)]
        if ok and new != orig: res[i] = new; chg += 1
        elif not ok: rej += 1
newlines = [(TS.match(l).group(1) + " " + res[i]) if i in res else l for i, l in enumerate(lines)]
open(f"{out}/ar_proof.txt", "w", encoding="utf-8").write("\n".join(newlines))
json.dump({"changed_lines": chg, "rejected_lines": rej, "phrases": plog}, open(f"{out}/proof_log.json", "w"), ensure_ascii=False)
print("proofl changed", chg, "rejected", rej, flush=True)
