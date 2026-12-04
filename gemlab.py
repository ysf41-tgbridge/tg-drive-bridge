#!/usr/bin/env python3
"""Lab-only: Gemini dedicated transcription model on the full lecture, 5-min chunks, word timestamps. Stops on any 429 and reports (never the key)."""
import sys, os, json, subprocess, re
import lecture
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
tot = lecture.duration(src); STEP = 300; lines = []; n = 0
t = 0.0
while t < tot:
    f = f"{out}/g{n:02d}.ogg"
    subprocess.run(["ffmpeg","-v","error","-y","-ss",str(t),"-t",str(STEP),"-i",src,"-ac","1","-ar","16000","-c:a","libopus","-b:a","24k",f], check=True)
    try:
        txt = lecture.gemini_ts(f)
    except lecture.QuotaPause as e:
        print("GEMINI DAILY QUOTA", e, flush=True); json.dump({"stopped_at_chunk": n, "msg": str(e)}, open(f"{out}/gem_quota.json","w")); break
    except Exception as e:
        print("GEMINI FAIL", str(e)[:200], flush=True); json.dump({"stopped_at_chunk": n, "msg": str(e)[:200]}, open(f"{out}/gem_fail.json","w")); break
    for l in txt.splitlines():
        m = re.match(r"\[(\d+):(\d+)\] (.*)", l); s = int(m.group(1))*60 + int(m.group(2)) + int(t)
        lines.append(f"[{s//60:02d}:{s%60:02d}] {m.group(3)}")
    print("chunk", n, "ok", len(lines), flush=True); t += STEP; n += 1
open(f"{out}/gemini_transcript.txt","w",encoding="utf-8").write("\n".join(lines))
print("done", n, "chunks", len(lines), "lines", flush=True)
