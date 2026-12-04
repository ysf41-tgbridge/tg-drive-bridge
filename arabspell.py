#!/usr/bin/env python3
"""Lab-only: LLM spots English terms written in Arabic letters and gives the English spelling. Replace-only: span must be an exact existing substring of the line, Arabic script only, <=3 tokens, no Arabic function words; replacement Latin only <=3 words. Every proposal logged. Input texts: lab_t1_clean.txt (A) and lab_restoredV.txt if present (A+V)."""
import sys, os, re, json
import restore, lecture
sys.excepthook = lambda t, v, tb: (print("arabspell crashed:", repr(v)[:300], flush=True), sys.exit(0))
out = sys.argv[2]; os.makedirs(out, exist_ok=True)
TS = re.compile(r"^\[\d+:\d+\]\s*")
AR = re.compile(r"^[\u0600-\u06FF\u0750-\u077F]+$")
def llm(p):
    r = lecture.groq_chat(p, as_json=True)
    if isinstance(r, str):
        r = r.strip()
        if r.startswith("```"): r = re.sub(r"^```(?:json)?|```$", "", r).strip()
        r = json.loads(r)
    return r if isinstance(r, dict) else {}
def run(text, tag):
    lines = text.split("\n"); log = []; n = 0
    for b in range(0, len(lines), 20):
        blk = lines[b:b+20]
        body = "\n".join("%d|%s" % (i, TS.sub("", l)) for i, l in enumerate(blk))
        try:
            r = llm("Egyptian Arabic medical lecture, noisy ASR. Some English medical terms were written in Arabic letters (phonetic spelling, e.g. كيدني = kidney) or garbled. For each such span propose the exact English term. Rules: the span must be copied EXACTLY from the line (1-3 consecutive words, Arabic letters only); only genuine English medical/anatomical terms; do not translate ordinary Arabic words; do not guess if unsure. Return JSON {\"edits\":[{\"line\":int,\"span\":str,\"english\":str}]}. Lines:\n" + body)
        except Exception as e: print("llm fail", str(e)[:100], flush=True); continue
        n += 1
        for e in r.get("edits", []) if isinstance(r.get("edits"), list) else []:
            try: i = int(e["line"]); span = str(e["span"]).strip(); en = str(e["english"]).strip()
            except Exception: continue
            ok = 0 <= i < len(blk) and span and span in blk[i]
            toks = span.split() if span else []
            if ok: ok = 1 <= len(toks) <= 3 and all(AR.match(t) for t in toks) and not any(t in restore.ARSTOP for t in toks)
            if ok: ok = bool(re.fullmatch(r"[A-Za-z][A-Za-z\- ]{2,40}", en)) and len(en.split()) <= 3
            log.append({"line": b + i if 0 <= i < len(blk) else -1, "span": span, "english": en, "applied": bool(ok)})
            if ok: blk[i] = blk[i].replace(span, en, 1)
        lines[b:b+20] = blk
    print(tag, "calls", n, "proposed", len(log), "applied", sum(r["applied"] for r in log), flush=True)
    return "\n".join(lines), log
for tag, f in (("A", "lab_t1_clean.txt"), ("AV", "lab_restoredV.txt")):
    if not os.path.exists(f): continue
    t, log = run(open(f, encoding="utf-8").read(), tag)
    open(f"{out}/arab_{tag}.txt", "w", encoding="utf-8").write(t)
    json.dump(log, open(f"{out}/arablog_{tag}.json", "w"), ensure_ascii=False)
