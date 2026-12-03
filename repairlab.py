#!/usr/bin/env python3
"""Lab-only: logged glossary-only repair (repair2) on the pinned T1 transcript. Needs Groq TEXT quota. Writes repair_log.json and repaired transcript to OUT."""
import sys, os, re, json, pathlib
import asr2, repair2, lecture
repair2.EVIDENCE = os.environ.get('EVIDENCE', '1') == '1'   # lab default: evidence gate on
sys.excepthook = lambda t, v, tb: (print("repairlab crashed:", repr(v)[:300], flush=True), sys.exit(0))
out = sys.argv[2]; os.makedirs(out, exist_ok=True)
if os.environ.get("GHM") == "first":      # GitHub Models probe: raw status, headers and body head per variant, then stop
    import urllib.request, urllib.error
    tok = os.environ.get("GITHUB_MODELS_TOKEN", "")
    def probe(label, url, hdrs, body=None, method=None):
        req = urllib.request.Request(url, json.dumps(body).encode() if body else None, hdrs, method=method)
        try:
            r = urllib.request.urlopen(req, timeout=60); b = r.read().decode(errors="replace")
            print("GHMPROBE", label, r.status, "len", len(b), repr(b[:300]), {k: v for k, v in r.headers.items() if k.lower() in ("content-type", "x-ratelimit-remaining", "x-ratelimit-limit", "retry-after", "x-github-request-id")}, "final_url", r.geturl(), flush=True)
        except urllib.error.HTTPError as e: print("GHMPROBE", label, e.code, repr(e.read().decode(errors="replace")[:300]), flush=True)
        except Exception as e: print("GHMPROBE", label, "EXC", repr(e)[:200], flush=True)
    msg = {"model": "openai/gpt-4.1-mini", "messages": [{"role": "user", "content": "Say hello in one word."}], "max_tokens": 20}
    base = {"Content-Type": "application/json", "Authorization": "Bearer " + tok}
    probe("v1-full-headers", "https://models.github.ai/inference/chat/completions", dict(base, **{"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}), msg)
    probe("v2-minimal-headers", "https://models.github.ai/inference/chat/completions", base, msg)
    probe("v3-azure-host", "https://models.inference.ai.azure.com/chat/completions", base, dict(msg, model="gpt-4.1-mini"))
    probe("v4-catalog", "https://models.github.ai/catalog/models", {"Authorization": "Bearer " + tok, "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}, None, "GET")
    sys.exit(0)
text = open("lab_t1_transcript.txt", encoding="utf-8").read()
state = pathlib.Path("tstate"); state.mkdir(exist_ok=True)
seed = lecture.t1_title_seed(state, os.environ.get("T1_TOPIC") or "male and female urethra anatomy")
gloss = list(dict.fromkeys(seed))   # clean topic-only glossary: no self-seeded ASR terms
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
