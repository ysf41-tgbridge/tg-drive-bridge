#!/usr/bin/env python3
"""Lab-only: logged glossary-only repair (repair2) on the pinned T1 transcript. Needs Groq TEXT quota. Writes repair_log.json and repaired transcript to OUT."""
import sys, os, re, json, pathlib
import asr2, repair2, lecture
sys.excepthook = lambda t, v, tb: (print("repairlab crashed:", repr(v)[:300], flush=True), sys.exit(0))
out = sys.argv[2]; os.makedirs(out, exist_ok=True)
text = open("lab_t1_transcript.txt", encoding="utf-8").read()
state = pathlib.Path("tstate"); state.mkdir(exist_ok=True)
seed = lecture.t1_title_seed(state, "Renal_8d. Anatomy of the urethra")
gloss = list(dict.fromkeys(seed + lecture.t1_terms(text, k=30)))
print("glossary", len(gloss), gloss, flush=True)
calls = {"n": 0, "bad": 0}
def llm(p):
    calls["n"] += 1
    try:
        r = lecture.ghmodels_chat(p, True) if os.environ.get('GHM') == 'first' else lecture.groq_chat(p, as_json=True)   # GHM=first: verify GitHub Models directly (lab)
        if isinstance(r, str):
            r = r.strip()
            if r.startswith("```"): r = re.sub(r"^```(?:json)?|```$", "", r).strip()
            r = json.loads(r)
        return r if isinstance(r, dict) else {}
    except Exception as e: calls["bad"] += 1; print("llm fail", str(e)[:150], flush=True); return {}
rep, log = repair2.repair(text, gloss, llm)
open(f"{out}/repaired_t1.txt", "w").write(rep)
json.dump({"glossary": gloss, "llm_calls": calls["n"], "llm_failed": calls["bad"], "edits": log}, open(f"{out}/repair_log.json", "w"), ensure_ascii=False, indent=1)
print("repair: calls", calls, "edits", len(log), "applied", sum(1 for r in log if r["applied"]), flush=True)
