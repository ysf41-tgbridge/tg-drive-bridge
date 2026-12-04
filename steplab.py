#!/usr/bin/env python3
"""Lab-only step 2: three 300 s slices, VAD chunks (asr2), Groq whisper-large-v3 only, three arms (language=ar, language omitted, omitted + per-section glossary), with one defect retry (+-2 s boundaries) per defective chunk. Stops on a daily 429."""
import sys as _s
_s.excepthook = lambda t,v,tb: (print("steplab crashed:", repr(v)[:300], flush=True), _s.exit(0))
import os, sys, json, time, subprocess
import asr2
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
KEY = os.environ.get("GROQ_API_KEY", "")
WINS = [(180, 480), (665, 965), (1130, 1430)]
SECTION = {  # textbook terms per lecture section (no terms taken from the reference transcript)
 180: ["male urethra", "prostatic part", "membranous part", "ejaculatory duct", "vas deferens", "seminal vesicle", "prostatic utricle", "urethral crest", "internal urethral sphincter", "pre-prostatic part", "spongy urethra", "navicular fossa", "bulbourethral glands"],
 665: ["female urethra", "vaginal vestibule", "internal urethral opening", "external urethral opening", "internal pudendal artery", "inferior vesical artery", "sympathetic", "parasympathetic", "somatic", "pudendal nerve", "internal iliac lymph nodes", "hypogastric plexus"],
 1130: ["lymphatic drainage", "superficial inguinal lymph nodes", "deep inguinal lymph nodes", "obturator lymph nodes", "catheterization", "bulbourethral artery", "internal pudendal artery", "inferior vesical artery", "perineal membrane", "external urethral sphincter", "micturition", "urinary tract infection"]}
GLOBAL = ["male urethra","female urethra","prostatic part","membranous part","spongy urethra","navicular fossa","ejaculatory duct","vas deferens","seminal vesicle","internal pudendal artery","inferior vesical artery","internal iliac lymph nodes","external urethral sphincter","internal urethral sphincter","perineal membrane"]
STYLE = "ده شرح دكتور مصري بالعامية: بص يا ولاد، ده الـ"
class Stop(Exception): pass
def call(path, lang, prompt):
    for attempt in range(4):
        hf = f"{out}/hdr.txt"
        cmd = ["curl","-s","-D",hf,"--max-time","300","https://api.groq.com/openai/v1/audio/transcriptions","-H","Authorization: Bearer "+KEY,"-F","model=whisper-large-v3","-F","file=@"+path,"-F","response_format=verbose_json","-F","temperature=0","-F","timestamp_granularities[]=segment"]
        if lang: cmd += ["-F","language="+lang]
        if prompt: cmd += ["-F","prompt="+prompt]
        body = subprocess.run(cmd, capture_output=True, text=True).stdout
        hdr = open(hf).read() if os.path.exists(hf) else ""
        try: j = json.loads(body)
        except Exception: j = {"error": {"message": body[:200]}}
        if j.get("segments") is not None: return j
        msg = str((j.get("error") or {}).get("message", body[:200]))
        if " 429" in hdr.split("\n")[0] or "rate limit" in msg.lower():
            ra = 0.0
            for l in hdr.splitlines():
                if l.lower().startswith("retry-after"):
                    try: ra = float(l.split(":")[1])
                    except Exception: pass
            if "per day" in msg.lower() or "audio seconds per day" in msg.lower() or ra > 120:
                json.dump({"msg": msg}, open(f"{out}/step_429.json","w")); print("DAILY 429", msg[:200], flush=True); raise Stop(msg)
            print("minute 429 wait", ra, flush=True); time.sleep(min(max(ra,10),90)); continue
        print("error", msg[:150], flush=True); time.sleep(10)
    raise Stop("failed after retries")
def cut(c, lo, hi, tag):
    f = f"{out}/{tag}.flac"
    subprocess.run(["ffmpeg","-v","error","-y","-ss",str(lo),"-t",str(hi-lo),"-i",src,"-ac","1","-ar","16000","-c:a","flac",f], check=True); return f
def defective(segs, dur):
    if not segs: return True
    words = sum(len(s["text"].split()) for s in segs)
    return (words / max(dur, 1) < 0.8 or any(s.get("avg_logprob", 0) < -0.8 or s.get("compression_ratio", 0) > 2.4 or s.get("no_speech_prob", 0) > 0.6 for s in segs))
spans = asr2.speech_spans(src)
ARMS = [("A_ar_global", "ar", "global"), ("B_auto_global", None, "global"), ("C_auto_section", None, "section")]
summary = {}; stats = {"retries": 0}
for arm, lang, gl in ARMS:
    allsegs = []; rs = []
    try:
        for ws, we in WINS:
            sub = [(max(a,ws), min(b,we)) for a,b in spans if b>ws and a<we]
            terms = SECTION[ws] if gl == "section" else GLOBAL
            prompt = asr2.build_prompt(terms, style=STYLE).strip()
            for k, c in enumerate(asr2.plan_chunks(sub)):
                f = cut(c, c["start"], c["end"], f"c_{arm}_{ws}_{k}")
                j = call(f, lang, prompt); time.sleep(3.5)
                segs = [{"start": c["start"] + 0*s["start"] + s["start"], "end": c["start"] + s["end"], "text": asr2.echo_guard(s["text"], prompt, GLOBAL + terms), "avg_logprob": s.get("avg_logprob"), "no_speech_prob": s.get("no_speech_prob"), "compression_ratio": s.get("compression_ratio")} for s in j["segments"]]
                # Groq segment times are chunk-relative; asr2.merge_chunks expects chunk start + relative times, so keep them relative
                segs = [dict(s, start=s["start"] - c["start"], end=s["end"] - c["start"]) for s in segs]
                if defective(segs, c["end"] - c["start"]):
                    stats["retries"] += 1
                    lo, hi = max(0, c["start"] - 2), c["end"] + 2
                    f2 = cut(c, lo, hi, f"r_{arm}_{ws}_{k}"); j2 = call(f2, lang, prompt); time.sleep(3.5)
                    segs2 = [{"start": s["start"] + lo - c["start"], "end": s["end"] + lo - c["start"], "text": asr2.echo_guard(s["text"], prompt, GLOBAL + terms), "avg_logprob": s.get("avg_logprob"), "no_speech_prob": s.get("no_speech_prob"), "compression_ratio": s.get("compression_ratio")} for s in j2["segments"]]
                    if sum(len(s["text"].split()) for s in segs2) > sum(len(s["text"].split()) for s in segs) and not defective(segs2, hi - lo): segs = segs2
                rs.append({"start": c["start"], "segments": segs, "language": j.get("language")})
    except Stop as e:
        json.dump({"stopped_in_arm": arm, "reason": str(e)[:200]}, open(f"{out}/step_stop.json","w")); break
    merged = asr2.merge_chunks(rs)
    open(f"{out}/step_{arm}.txt","w").write("\n".join(f"[{int(s['start'])//60:02d}:{int(s['start'])%60:02d}] {s['text']}" for s in merged))
    summary[arm] = {"chunks": len(rs), "langs": sorted({str(r['language']) for r in rs}), "retries_so_far": stats["retries"]}
    print(arm, summary[arm], flush=True)
json.dump({"summary": summary, "wins": WINS}, open(f"{out}/step_summary.json","w"))
print("steplab done", summary, flush=True)
