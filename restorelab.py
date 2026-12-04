#!/usr/bin/env python3
"""Lab-only step 1: glossary-only restoration on the pinned clean T1 transcript. Variants: det (no LLM), llm (Groq text selects among local candidates). Replace-only, every candidate logged."""
import sys, os, re, json, pathlib
import restore, lecture
sys.excepthook = lambda t, v, tb: (print("restorelab crashed:", repr(v)[:300], flush=True), sys.exit(0))
out = sys.argv[2]; os.makedirs(out, exist_ok=True)
text = open("lab_t1_clean.txt", encoding="utf-8").read()
g = restore.load_glossary("glossaries/urinary-restore-v2.txt")
calls = {"n": 0, "bad": 0}
def sel(p):
    calls["n"] += 1
    try:
        r = lecture.groq_chat(p, as_json=True)
        if isinstance(r, str):
            r = r.strip()
            if r.startswith("```"): r = re.sub(r"^```(?:json)?|```$", "", r).strip()
            r = json.loads(r)
        return r if isinstance(r, dict) else {}
    except Exception as e: calls["bad"] += 1; print("llm fail", str(e)[:150], flush=True); return {}
t, log = restore.restore_with_selector(text, g, sel)
open(f"{out}/restored_llm.txt", "w", encoding="utf-8").write(t)
json.dump({"calls": calls, "log": log}, open(f"{out}/restore_llm_log.json", "w"), ensure_ascii=False)
print("restore llm: calls", calls, "cands", len(log), "applied", sum(1 for r in log if r["applied"]), flush=True)
