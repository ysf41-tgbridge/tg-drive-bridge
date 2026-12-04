#!/usr/bin/env python3
"""Lab-only: Arabic repair layers on the pinned v3 transcript. Outputs ar_P (phrases), ar_Q (consensus proofread), ar_PQ (both)."""
import sys, os, json, re
import arfix, lecture, v3
sys.excepthook = lambda t, v, tb: (print("arfixlab crashed:", repr(v)[:300], flush=True), sys.exit(0))
out = sys.argv[2]; os.makedirs(out, exist_ok=True)
text = open("lab_v3final.txt", encoding="utf-8").read()
ph = arfix.load_phrases()
P, plog = arfix.apply_phrases(text, ph)
print("phrases applied", len(plog), flush=True)
props = arfix.proofread(P, v3.groq, lambda s: v3.gem("", s))
print("proposals groq", len(props["groq"]), "gem", len(props["gem"]), flush=True)
PQ, qlog = arfix.apply_consensus(P, props)
Q, qlog2 = arfix.apply_consensus(text, props)
print("consensus edits (after phrases)", len(qlog), "(alone)", len(qlog2), flush=True)
for n, t in (("P", P), ("Q", Q), ("PQ", PQ)): open(f"{out}/ar_{n}.txt", "w", encoding="utf-8").write(t)
json.dump({"phrases": plog, "proposals": props, "consensus_after_phrases": qlog, "consensus_alone": qlog2}, open(f"{out}/ar_log.json", "w"), ensure_ascii=False)
