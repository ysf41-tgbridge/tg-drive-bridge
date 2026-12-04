#!/usr/bin/env python3
"""Lab-only: Gemini 3.5 Transcribe (dedicated ASR) on the full lecture, VAD-chunked at silences
(improvement over gemlab's fixed 5-min cuts: no mid-word/mid-sentence boundaries, zero overlap, no dropped audio).
Stops on daily quota and reports (never the key). No Telegram."""
import sys, os, json, subprocess, re
import lecture, asr2
sys.excepthook = lambda t, v, tb: (print("gemlab2 crashed:", repr(v)[:300], flush=True), sys.exit(0))
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
spans = asr2.speech_spans(src)
chunks = asr2.plan_chunks(spans, target=270.0, cap=295.0)
print("vad spans", len(spans), "chunks", [(round(c["start"],1), round(c["end"],1)) for c in chunks], flush=True)
lines = []; n = 0
for c in chunks:
    a, b = c["start"], c["end"]
    f = f"{out}/g{n:02d}.ogg"
    subprocess.run(["ffmpeg","-v","error","-y","-ss",str(a),"-t",str(b-a),"-i",src,"-ac","1","-ar","16000","-c:a","libopus","-b:a","24k",f], check=True)
    try:
        txt = lecture.gemini_ts(f)
    except lecture.QuotaPause as e:
        print("GEMINI DAILY QUOTA", e, flush=True); json.dump({"stopped_at_chunk": n, "msg": str(e)}, open(f"{out}/gem_quota.json","w")); break
    except Exception as e:
        print("GEMINI FAIL", str(e)[:200], flush=True); json.dump({"stopped_at_chunk": n, "msg": str(e)[:200]}, open(f"{out}/gem_fail.json","w")); break
    for l in txt.splitlines():
        m = re.match(r"\[(\d+):(\d+)\] (.*)", l)
        if not m: continue
        s = int(m.group(1))*60 + int(m.group(2)) + int(a)
        lines.append(f"[{s//60:02d}:{s%60:02d}] {m.group(3)}")
    print("chunk", n, "ok", len(lines), "lines total", flush=True); n += 1
open(f"{out}/gemini2_transcript.txt","w",encoding="utf-8").write("\n".join(lines))
print("done", n, "chunks", len(lines), "lines", flush=True)
