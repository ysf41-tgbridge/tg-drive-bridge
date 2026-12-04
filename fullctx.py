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
def debate():
    """Proposer (topic expert) -> Skeptic (must challenge each fix against context) -> Referee (Python applies only surviving, validated fixes)."""
    lines = base.split("\n"); body = "\n".join("%d|%s" % (i, TS.sub("", l)) for i, l in enumerate(lines))
    tp = lecture.gemini_json("Read this ASR transcript of a medical lecture. Return JSON {\"topic\":str,\"expert\":str} where expert is the specific specialist who would teach it (e.g. 'renal physiologist', 'clinical anatomist').", body, max_out=2000, think="low")
    expert = str(tp.get("expert", "medical educator"))[:60]; print("expert", expert, tp.get("topic"), flush=True)
    eds = []
    n = len(lines); seg = (n + 2) // 3
    for a in range(0, n, seg):
        sb = "\n".join("%d|%s" % (i, TS.sub("", lines[i])) for i in range(a, min(n, a + seg)))
        try:
            prop = lecture.gemini_json("You are a " + expert + ". Propose fixes: English medical terms the ASR wrote in Arabic letters or garbled, in these lines of a lecture transcript (line numbers are global). Span copied EXACTLY from the line (1-3 words, Arabic letters only), exact standard English term, never add unsaid content. Return JSON {\"edits\":[{\"line\":int,\"span\":str,\"english\":str}]}.", sb, max_out=12000, think="medium")
            eds += [e for e in (prop.get("edits") or []) if isinstance(e, dict)]
        except Exception as e: print("proposer seg failed", a, str(e)[:100], flush=True)
    items = []
    for k, e in enumerate(eds):
        try: i = int(e["line"]); items.append({"id": k, "line": i, "span": str(e["span"]), "english": str(e["english"]), "context": lines[i] if 0 <= i < len(lines) else ""})
        except Exception: pass
    verd = []
    for b in range(0, len(items), 20):
        try:
            sk = lecture.gemini_json("You are a skeptical " + expert + " reviewing a junior's proposed term fixes. For EACH proposal check it against the context line and the lecture: is the span really an Arabic-letter rendering of that English term, is the term what the lecturer would say here, does it avoid inventing words not spoken? Be strict; reject doubtful ones. Return JSON {\"verdicts\":[{\"id\":int,\"keep\":bool,\"reason\":str}]}. Proposals:\n" + json.dumps(items[b:b+20], ensure_ascii=False), "(lecture topic: " + str(tp.get("topic")) + ")", max_out=8000, think="medium")
            verd += sk.get("verdicts") or []
        except Exception as e: print("skeptic batch failed", b, str(e)[:100], flush=True)
    sk = {"verdicts": verd}
    keep = {int(v["id"]) for v in (sk.get("verdicts") or []) if isinstance(v, dict) and v.get("keep") is True and str(v.get("id", "")).lstrip("-").isdigit()}
    log = []
    for it in items:
        i, span, en = it["line"], it["span"].strip(), it["english"].strip()
        ok = it["id"] in keep and 0 <= i < len(lines) and span in lines[i]
        toks = span.split()
        if ok: ok = 1 <= len(toks) <= 3 and all(AR.match(t) for t in toks) and not any(t in restore.ARSTOP for t in toks) and bool(re.fullmatch(r"[A-Za-z][A-Za-z\-' ]{2,45}", en)) and len(en.split()) <= 4
        log.append({"line": i, "span": span, "english": en, "kept_by_skeptic": it["id"] in keep, "applied": bool(ok)})
        if ok: lines[i] = lines[i].replace(span, en, 1)
    open(f"{out}/full_D.txt", "w", encoding="utf-8").write("\n".join(lines)); json.dump(log, open(f"{out}/fulllog_D.json", "w"), ensure_ascii=False)
    print("D proposed", len(log), "skeptic kept", sum(x["kept_by_skeptic"] for x in log), "applied", sum(x["applied"] for x in log), flush=True)
os.environ.setdefault("ONLY_D", "1")
try: debate()
except Exception as e: print("debate arm failed", str(e)[:200], flush=True)
for tag, hint in ((() if os.environ.get("ONLY_D") == "1" else (("F", []), ("FV", vg)))):
    try: run(tag, hint)
    except Exception as e: print("fullctx arm failed", tag, str(e)[:200], flush=True)
