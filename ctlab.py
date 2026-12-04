#!/usr/bin/env python3
"""Lab-only, free: self-hosted Egyptian code-switching Whisper fine-tune (mohammedaly22/whisper-large-v3-turbo-egyptian-code-switching) converted to CTranslate2 int8 and run with faster-whisper on the GitHub runner CPU. No API, no keys, no Telegram.
Env: CT_START (s, default 665), CT_DUR (s, default 300), CT_VARIANTS (comma list of ar,none,arp)."""
import sys as _s
_s.excepthook = lambda t, v, tb: (print("ctlab crashed:", repr(v)[:400], flush=True), _s.exit(0))
import os, sys, json, time, subprocess, shutil
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
START, DUR = float(os.environ.get("CT_START", 665)), float(os.environ.get("CT_DUR", 300))
VARS = [v for v in (os.environ.get("CT_VARIANTS") or "ar,none,arp").split(",") if v]
T = {}; t0 = time.time()
def lap(k): T[k] = round(time.time() - t0, 1); print("T", k, T[k], flush=True)
def sh(*a): print("$", " ".join(a)[:200], flush=True); subprocess.run(a, check=True)
print("cpus", os.cpu_count(), flush=True)
MODEL = "mohammedaly22/whisper-large-v3-turbo-egyptian-code-switching"; CT = "ct2model"
if not os.path.exists(CT + "/model.bin"):
    sh(sys.executable, "-m", "pip", "install", "-q", "torch", "--index-url", "https://download.pytorch.org/whl/cpu")
    sh(sys.executable, "-m", "pip", "install", "-q", "faster-whisper", "ctranslate2", "transformers", "sentencepiece", "huggingface_hub")
    lap("pip")
    sh("ct2-transformers-converter", "--model", MODEL, "--output_dir", CT, "--quantization", "int8", "--copy_files", "tokenizer.json", "--force")
    from huggingface_hub import hf_hub_download
    shutil.copy(hf_hub_download("openai/whisper-large-v3-turbo", "preprocessor_config.json"), CT + "/preprocessor_config.json")
    lap("convert")
else:
    sh(sys.executable, "-m", "pip", "install", "-q", "faster-whisper"); lap("pip_cached_model")
from faster_whisper import WhisperModel
wav = f"{out}/slice.wav"
sh("ffmpeg", "-v", "error", "-y", "-ss", str(START), "-t", str(DUR), "-i", src, "-ac", "1", "-ar", "16000", wav)
import numpy as np
aud = np.frombuffer(subprocess.run(["ffmpeg","-v","error","-i",wav,"-f","f32le","-ac","1","-ar","16000","-"],capture_output=True,check=True).stdout, dtype=np.float32)
m = WhisperModel(CT, device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4); lap("load")
PROMPT = "male urethra, female urethra, prostatic part, membranous part, ejaculatory duct, vas deferens, seminal vesicle, internal pudendal artery, inferior vesical artery, internal iliac lymph nodes, external urethral sphincter."
for v in VARS:
    kw = dict(beam_size=1, vad_filter=True, vad_parameters={"min_silence_duration_ms": 300}, condition_on_previous_text=False, temperature=0)
    if v in ("ar", "arp"): kw["language"] = "ar"
    if v == "arp": kw["initial_prompt"] = PROMPT
    ts = time.time(); segs, info = m.transcribe(aud, **kw); lines = []
    for s in segs:
        a = START + s.start; lines.append(f"[{int(a)//60:02d}:{int(a)%60:02d}] {s.text.strip()}")
    open(f"{out}/ct_{v}.txt", "w", encoding="utf-8").write("\n".join(lines))
    T["decode_" + v] = round(time.time() - ts, 1); print("variant", v, "lines", len(lines), "lang", info.language, "decode_s", T["decode_" + v], "audio_s", DUR, flush=True)
json.dump({"timings": T, "cpus": os.cpu_count(), "start": START, "dur": DUR}, open(f"{out}/ct_timing.json", "w"))
print("ctlab done", T, flush=True)
