#!/usr/bin/env python3
"""Lab-only audio probe (540 s, 4 arms). Groq whisper only. Raw per-chunk verbose_json saved. Stops on a daily 429 and dumps limit headers (never the key)."""
import sys as _s
_s.excepthook = lambda t,v,tb: (print("probe crashed:", repr(v)[:300], flush=True), _s.exit(0))
import os, sys, json, time, subprocess, hashlib
import asr2
out_prefix = ""
src, out = sys.argv[1], sys.argv[2]
KEY = os.environ.get("GROQ_API_KEY", ""); os.makedirs(out, exist_ok=True)
GLOSS = ["male urethra","female urethra","prostatic part","membranous part","spongy urethra","bulbous part","penile urethra","navicular fossa","ejaculatory duct","vas deferens","seminal vesicle","alkaline fluid","prostate gland","external urethral sphincter","internal urethral sphincter","bladder neck","perineal membrane","deep perineal pouch","corpus spongiosum","bulbourethral gland","pudendal nerve","urogenital diaphragm","verumontanum","prostatic utricle","urethral crest","external urethral meatus","vaginal vestibule","detrusor muscle","hypogastric plexus","inferior vesical artery"]
spans = asr2.speech_spans(src)
wins = asr2.pick_probe_windows(spans)
json.dump(wins, open(f"{out}/probe_windows.json","w"))
chunks = []
for ws, we in wins:
    sub = [(max(a,ws), min(b,we)) for a,b in spans if b>ws and a<we]
    for c in asr2.plan_chunks(sub): chunks.append(c)
for i,c in enumerate(chunks):
    c["file"] = f"{out}/p{i:03d}.flac"
    subprocess.run(["ffmpeg","-v","error","-y","-ss",str(c["start"]),"-t",str(c["end"]-c["start"]),"-i",src,"-ac","1","-ar","16000","-c:a","flac",c["file"]], check=True)
tot = sum(c["end"]-c["start"] for c in chunks); print("chunks", len(chunks), "audio_s", round(tot), flush=True)
class Stop(Exception): pass
def call(path, lang, prompt):
    for attempt in range(4):
        hf = f"{out}/hdr.txt"
        cmd = ["curl","-s","-D",hf,"--max-time","300","https://api.groq.com/openai/v1/audio/transcriptions","-H","Authorization: Bearer "+KEY,
               "-F","model=whisper-large-v3","-F","file=@"+path,"-F","response_format=verbose_json","-F","temperature=0",
               "-F","timestamp_granularities[]=segment"]
        if lang: cmd += ["-F","language="+lang]
        if prompt: cmd += ["-F","prompt="+prompt]
        t0 = time.time(); body = subprocess.run(cmd, capture_output=True, text=True).stdout
        hdr = open(hf).read() if os.path.exists(hf) else ""
        lim = {l.split(":")[0].lower(): l.split(":",1)[1].strip() for l in hdr.splitlines() if ":" in l and (l.lower().startswith(("x-ratelimit","retry-after")))}
        try: j = json.loads(body)
        except Exception: j = {"error": {"message": body[:200]}}
        if j.get("segments") is not None: return j, round(time.time()-t0,1), lim
        msg = str((j.get("error") or {}).get("message", body[:200]))
        if " 429" in hdr.split("\n")[0] or "rate limit" in msg.lower():
            ra = float(lim.get("retry-after", "0") or 0)
            if "per day" in msg.lower() or "audio seconds per day" in msg.lower() or ra > 120:
                json.dump({"msg": msg, "headers": lim}, open(f"{out}/probe_429.json","w")); print("DAILY 429", msg, lim, flush=True); raise Stop(msg)
            print("minute 429, wait", ra, msg[:120], flush=True); time.sleep(min(max(ra,10),90)); continue
        print("error", msg[:150], flush=True); time.sleep(10)
    raise Stop("failed after retries")
ARMS = [("E_auto_termsonly",None,"terms"),("F_auto_colloq",None,"colloq")]
STYLES = {"terms": "", "colloq": "ده شرح دكتور مصري بالعامية: بص يا ولاد، ده الـ"}
res = {}; summary = {}
ref = None
for arm, lang, usegl in ARMS:
    prompt = asr2.build_prompt(GLOSS[:30], style=STYLES[usegl]).strip() if usegl else ""
    rs = []; log = []
    try:
        for i,c in enumerate(chunks):
            j, dt, lim = call(c["file"], lang, prompt)
            segs = [{"start":s["start"],"end":s["end"],"text":s["text"],"avg_logprob":s.get("avg_logprob"),"no_speech_prob":s.get("no_speech_prob"),"compression_ratio":s.get("compression_ratio")} for s in j["segments"]]
            for s in segs: s["text"] = asr2.echo_guard(s["text"], prompt, GLOSS) if prompt else s["text"]
            rs.append({"start": c["start"], "segments": segs, "language": j.get("language"), "text_raw": j.get("text")}); log.append({"chunk":i,"sec":dt,"limits":lim})
            time.sleep(4)
    except Stop as e:
        json.dump({"stopped_in_arm": arm, "reason": str(e), "done_chunks": len(rs)}, open(f"{out}/probe_stop.json","w")); break
    finally:
        json.dump({"arm":arm,"lang":lang,"prompt":prompt,"results":rs,"timings":log}, open(f"{out}/probe_raw_{arm}.json","w"), ensure_ascii=False)
    merged = asr2.merge_chunks(rs)
    vad = [(max(a,ws),min(b,we)) for ws,we in wins for a,b in spans if b>ws and a<we]
    cov = asr2.coverage_report(merged, vad)
    text = " ".join(s["text"] for s in merged)
    summary[arm] = {"coverage": cov, "words": len(text.split()), "latin_terms": len(set(asr2.latin_terms(text))),
                    "langs": sorted({str(r["language"]) for r in rs}), "retry_flags": len(asr2.flag_bad_segments([s for s in merged if s.get("avg_logprob") is not None], vad))}
    open(f"{out}/probe_{arm}.txt","w").write("\n".join(f"[{int(s['start'])//60:02d}:{int(s['start'])%60:02d}] {s['text']}" for s in merged))
    json.dump({"windows":wins,"manifest":asr2.manifest(src,[{k:v for k,v in c.items() if k!="file"} for c in chunks],{"model":"whisper-large-v3","arms":[a[0] for a in ARMS]},[prompt]),"summary":summary}, open(f"{out}/probe_summary.json","w"), ensure_ascii=False, indent=1)
    print(arm, json.dumps(summary[arm], ensure_ascii=False), flush=True)
