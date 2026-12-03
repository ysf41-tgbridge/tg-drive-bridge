#!/usr/bin/env python3
"""Lab-only full-lecture transcript stage (arm F). Groq whisper only. Raw per-chunk verbose_json saved. Stops on a daily 429 and dumps limit headers (never the key)."""
import sys as _s
_s.excepthook = lambda t,v,tb: (print("probe crashed:", repr(v)[:300], flush=True), _s.exit(0))
import os, sys, json, time, subprocess, hashlib
import asr2
out_prefix = ""
src, out = sys.argv[1], sys.argv[2]
KEY = os.environ.get("GROQ_API_KEY", ""); os.makedirs(out, exist_ok=True)
GLOSS = ["male urethra","female urethra","prostatic part","membranous part","spongy urethra","bulbous part","penile urethra","navicular fossa","ejaculatory duct","vas deferens","seminal vesicle","alkaline fluid","prostate gland","external urethral sphincter","internal urethral sphincter","bladder neck","perineal membrane","deep perineal pouch","corpus spongiosum","bulbourethral gland","pudendal nerve","urogenital diaphragm","verumontanum","prostatic utricle","urethral crest","external urethral meatus","vaginal vestibule","detrusor muscle","hypogastric plexus","inferior vesical artery"]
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
spans = asr2.speech_spans(src)
chunks = asr2.plan_chunks(spans)
for i,c in enumerate(chunks):
    c["file"] = f"{out}/f{i:03d}.flac"
    subprocess.run(["ffmpeg","-v","error","-y","-ss",str(c["start"]),"-t",str(c["end"]-c["start"]),"-i",src,"-ac","1","-ar","16000","-c:a","flac",c["file"]], check=True)
print("chunks", len(chunks), "audio_s", round(sum(c["end"]-c["start"] for c in chunks)), flush=True)
STYLE = "ده شرح دكتور مصري بالعامية: بص يا ولاد، ده الـ"
prompt = asr2.build_prompt(GLOSS[:30], style=STYLE).strip()
rs = []; log = []
try:
    for i,c in enumerate(chunks):
        j, dt, lim = call(c["file"], None, prompt)
        segs = [{"start":s["start"],"end":s["end"],"text":asr2.echo_guard(s["text"], prompt, GLOSS),"avg_logprob":s.get("avg_logprob"),"no_speech_prob":s.get("no_speech_prob"),"compression_ratio":s.get("compression_ratio")} for s in j["segments"]]
        rs.append({"start":c["start"],"segments":segs,"language":j.get("language"),"text_raw":j.get("text")}); log.append({"chunk":i,"sec":dt,"limits":lim})
        time.sleep(4)
except Stop as e:
    json.dump({"stopped": str(e), "done_chunks": len(rs)}, open(f"{out}/full_stop.json","w"))
json.dump({"lang":None,"prompt":prompt,"results":rs,"timings":log}, open(f"{out}/full_raw.json","w"), ensure_ascii=False)
merged = asr2.merge_chunks(rs)
cov = asr2.coverage_report(merged, spans)
fmt = lambda ms: "\n".join(f"[{int(s['start'])//60:02d}:{int(s['start'])%60:02d}] {s['text']}" for s in ms)
open(f"{out}/full_transcript.txt","w").write(fmt(merged))
flags = asr2.flag_bad_segments([s for s in rs and [dict(x, start=r["start"]+x["start"], end=r["start"]+x["end"]) for r in rs for x in r["segments"]]], spans)
json.dump({"manifest":asr2.manifest(src,[{k:v for k,v in c.items() if k!="file"} for c in chunks],{"model":"whisper-large-v3","language":None,"style":"colloq","terms":30},[prompt]),
           "coverage":cov,"words":sum(len(s["text"].split()) for s in merged),"retry_flags":[list(map(str,f)) for f in flags],"chunks_done":len(rs),"chunks_planned":len(chunks)}, open(f"{out}/full_manifest.json","w"), ensure_ascii=False, indent=1)
print("coverage", json.dumps(cov), flush=True)
# logged glossary-only repair (Groq text; may be quota-limited: failure leaves the raw transcript untouched)
try:
    import repair2, lecture
    rep, rlog = repair2.repair(open(f"{out}/full_transcript.txt").read(), GLOSS, lambda p: lecture.groq_chat(p, as_json=True))
    open(f"{out}/full_transcript_repaired.txt","w").write(rep)
    json.dump(rlog, open(f"{out}/full_repair_log.json","w"), ensure_ascii=False, indent=1)
    print("repair edits", len(rlog), "applied", sum(1 for r in rlog if r["applied"]), flush=True)
except BaseException as e:
    json.dump({"repair_failed": repr(e)[:400]}, open(f"{out}/full_repair_log.json","w")); print("repair failed", repr(e)[:200], flush=True)
