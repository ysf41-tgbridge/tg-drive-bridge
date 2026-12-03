#!/usr/bin/env python3
"""60-second gemini-3.5-transcribe interactions-API probe (lab only). Writes raw results to OUT/asrtest_*.json. Never prints the key."""
import os, sys, json, base64, subprocess, urllib.request, urllib.error, time
src, out = sys.argv[1], sys.argv[2]
KEY = os.environ.get("GEMINI_API_KEY", "")
os.makedirs(out, exist_ok=True)
clip = os.path.join(out, "asr_clip.ogg")
subprocess.run(["ffmpeg","-v","error","-y","-ss","270","-t","60","-i",src,"-ac","1","-ar","16000","-c:a","libopus","-b:a","32k",clip], check=True)
b64 = base64.b64encode(open(clip,"rb").read()).decode()
VOC = ["urethra","prostatic","membranous","bulbourethral","corpus spongiosum","perineal membrane","pudendal nerve","sphincter"]
def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type":"application/json","x-goog-api-key":KEY})
    try:
        r = urllib.request.urlopen(req, timeout=300); return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e: return e.code, e.read().decode()[:1500]
    except Exception as e: return -1, str(e)[:300]
URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
def mk(tc, shape):
    audio = {"type":"audio","data":b64,"mime_type":"audio/ogg"} if shape == "inline" else None
    return {"model":"gemini-3.5-transcribe","input":[audio],"generation_config":{"transcription_config":tc}}
tests = {
 "A_words": {"mode":{"type":"verbatim","timestamp_granularities":["word"]}},
 "B_vocab": {"custom_vocabulary":VOC},
 "C_vocab_plus_words": {"custom_vocabulary":VOC,"mode":{"type":"verbatim","timestamp_granularities":["word"]}},
 "D_plain": {},
}
res = {}
for k, tc in tests.items():
    t0 = time.time(); code, body = post(URL, mk(tc, "inline"))
    res[k] = {"http": code, "seconds": round(time.time()-t0,1), "body": body}
    print(k, code, f"{time.time()-t0:.1f}s", flush=True)
    time.sleep(21)   # free tier ~3 RPM
json.dump(res, open(os.path.join(out,"asrtest_raw.json"),"w"), ensure_ascii=False, indent=1)
