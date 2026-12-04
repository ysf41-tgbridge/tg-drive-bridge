#!/usr/bin/env python3
"""Lab-only: full-context repair. The WHOLE first-pass transcript goes to one long-context Gemini text call (account 41 free); it returns edits only. Python applies replace-only: exact existing 1-3 token Arabic-script span -> Latin term (<=4 words); every proposal logged. Arms: F (no hint), FV (hint = auto glossary V)."""
import sys, os, re, json
import restore, lecture
sys.excepthook = lambda t, v, tb: (print("fullctx crashed:", repr(v)[:300], flush=True), sys.exit(0))
out = sys.argv[2]; os.makedirs(out, exist_ok=True)
AR = re.compile(r"^[\u0600-\u06FF\u0750-\u077F]+$"); TS = re.compile(r"^\[\d+:\d+\]\s*")
base = open("lab_t1_clean.txt", encoding="utf-8").read()
vg = open("lab_glossV.txt", encoding="utf-8").read().split("\n") if os.path.exists("lab_glossV.txt") else []
def run(tag, hint):
    lines = base.split("\n")
    body = "\n".join("%d|%s" % (i, TS.sub("", l)) for i, l in enumerate(lines))
    p = ("This is the complete noisy ASR transcript (Egyptian Arabic with English medical terms) of ONE medical lecture. Use your understanding of the whole lecture to find English medical terms that the ASR wrote in Arabic letters or garbled, and give the exact standard English term. Rules: span copied EXACTLY from the line, 1-3 consecutive words, Arabic letters only; only genuine English medical terms that the lecturer evidently said; never translate ordinary Arabic words; never add content that was not said; skip when unsure. "
         + ("Possible terms for this lecture (hint only, not mandatory): " + "; ".join(hint[:250]) + ". " if hint else "")
         + "Return JSON {\"edits\":[{\"line\":int,\"span\":str,\"english\":str}]} covering the whole transcript.")
    r = lecture.gemini_json(p, body, max_out=30000, think="medium")
    eds = r.get("edits") if isinstance(r.get("edits"), list) else []
    log = []
    for e in eds:
        try: i = int(e["line"]); span = str(e["span"]).strip(); en = str(e["english"]).strip()
        except Exception: continue
        ok = 0 <= i < len(lines) and span and span in lines[i]
        toks = span.split() if span else []
        if ok: ok = 1 <= len(toks) <= 3 and all(AR.match(t) for t in toks) and not any(t in restore.ARSTOP for t in toks)
        if ok: ok = bool(re.fullmatch(r"[A-Za-z][A-Za-z\-' ]{2,45}", en)) and len(en.split()) <= 4
        log.append({"line": i, "span": span, "english": en, "applied": bool(ok)})
        if ok: lines[i] = lines[i].replace(span, en, 1)
    open(f"{out}/full_{tag}.txt", "w", encoding="utf-8").write("\n".join(lines))
    json.dump(log, open(f"{out}/fulllog_{tag}.json", "w"), ensure_ascii=False)
    print(tag, "proposed", len(log), "applied", sum(x["applied"] for x in log), flush=True)
for tag, hint in (("F", []), ("FV", vg)):
    try: run(tag, hint)
    except Exception as e: print("fullctx arm failed", tag, str(e)[:200], flush=True)
