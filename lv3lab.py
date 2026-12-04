#!/usr/bin/env python3
"""Lab-only, free: stock Whisper large-v3 (Systran CTranslate2 weights) int8 on the GitHub runner CPU. Variants: lv3 (sequential), lv3b (batched pipeline bs=8), lv3bp (batched + glossary prompt). Env: CT_START, CT_DUR, CT_VARIANTS."""
import sys as _s
_s.excepthook = lambda t, v, tb: (print("lv3lab crashed:", repr(v)[:400], flush=True), _s.exit(0))
import os, sys, json, time, subprocess
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
START, DUR = float(os.environ.get("CT_START", 665)), float(os.environ.get("CT_DUR", 300))
VARS = [v for v in (os.environ.get("CT_VARIANTS") or "lv3b,lv3bp,lv3").split(",") if v]
T = {}; t0 = time.time()
def lap(k): T[k] = round(time.time() - t0, 1); print("T", k, T[k], flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faster-whisper"], check=True); lap("pip")
from faster_whisper import WhisperModel, BatchedInferencePipeline
import numpy as np
wav = f"{out}/slice3.wav"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(START), "-t", str(DUR), "-i", src, "-ac", "1", "-ar", "16000", wav], check=True)
aud = np.frombuffer(subprocess.run(["ffmpeg","-v","error","-i",wav,"-f","f32le","-ac","1","-ar","16000","-"],capture_output=True,check=True).stdout, dtype=np.float32)
print("cpus", os.cpu_count(), flush=True)
m = WhisperModel("large-v3", device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4); lap("load_download")
bp = BatchedInferencePipeline(model=m)
PROMPT = open("glossaries/urinary-restore-v2.txt", encoding="utf-8").read().replace("\n", ", ")[:900] if False else "male urethra, prostatic part, membranous part, ejaculatory duct, vas deferens, seminal vesicle, external urethral sphincter, corpus spongiosum, bulbourethral glands"
for v in VARS:
    kw = dict(beam_size=1, language="ar", vad_filter=True, vad_parameters={"min_silence_duration_ms": 300}, condition_on_previous_text=False, temperature=0)
    if v == "lv3bp": kw["initial_prompt"] = PROMPT
    ts = time.time()
    segs, info = (bp.transcribe(aud, batch_size=8, **kw) if v.startswith("lv3b") else m.transcribe(aud, **kw))
    lines = []
    for s in segs:
        a = START + s.start; lines.append(f"[{int(a)//60:02d}:{int(a)%60:02d}] {s.text.strip()}")
    open(f"{out}/lv3_{v}.txt", "w", encoding="utf-8").write("\n".join(lines))
    T["decode_" + v] = round(time.time() - ts, 1); print("variant", v, "lines", len(lines), "decode_s", T["decode_" + v], "audio_s", DUR, flush=True)
json.dump({"timings": T, "cpus": os.cpu_count(), "start": START, "dur": DUR}, open(f"{out}/lv3_timing.json", "w"))
print("lv3lab done", T, flush=True)
