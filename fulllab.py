#!/usr/bin/env python3
"""Lab-only, free, no keys: full-lecture self-hosted Whisper on the GitHub runner CPU (int8, faster-whisper).
Arms:
  fw_egarp  - mohammedaly22/whisper-large-v3-turbo-egyptian-code-switching (CT2 int8), language=ar, glossary prompt, VAD filter
  fw_lv3bp  - stock openai/whisper-large-v3 (CT2 int8), batched bs=8, language=ar, glossary prompt, VAD filter
Same VAD chunking / language handling as the Groq path (silence VAD, ar, initial_prompt with the lecture glossary, no condition_on_previous_text).
Writes fw_<arm>.txt as [MM:SS] lines plus fw_timing.json. No API keys, no Telegram."""
import sys as _s
_s.excepthook = lambda t, v, tb: (print("fulllab crashed:", repr(v)[:400], flush=True), _s.exit(0))
import os, sys, json, time, subprocess, shutil
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
ARMS = [v for v in (os.environ.get("FW_ARMS") or "egarp,lv3bp").split(",") if v]
T = {}; t0 = time.time()
def lap(k): T[k] = round(time.time() - t0, 1); print("T", k, T[k], flush=True)
def sh(*a): print("$", " ".join(a)[:200], flush=True); subprocess.run(a, check=True)
print("cpus", os.cpu_count(), flush=True)
sh(sys.executable, "-m", "pip", "install", "-q", "faster-whisper"); lap("pip")
import numpy as np
wav = f"{out}/full.wav"
sh("ffmpeg", "-v", "error", "-y", "-i", src, "-ac", "1", "-ar", "16000", wav)
dur = float(subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","csv=p=0",wav],capture_output=True,check=True,text=True).stdout.strip())
aud = np.frombuffer(subprocess.run(["ffmpeg","-v","error","-i",wav,"-f","f32le","-ac","1","-ar","16000","-"],capture_output=True,check=True).stdout, dtype=np.float32)
print("audio_s", dur, flush=True)
PROMPT = ("محاضرة طب باللهجة المصرية. المصطلحات الإنجليزية تُكتب بالحروف اللاتينية: "
          "male urethra, female urethra, prostatic part, membranous part, penile part, ejaculatory duct, vas deferens, "
          "seminal vesicle, internal pudendal artery, inferior vesical artery, external urethral sphincter, corpus spongiosum, "
          "corpus cavernosum, glans penis, navicular fossa, bulbourethral glands, internal urethral opening, external urethral opening")
from faster_whisper import WhisperModel, BatchedInferencePipeline
def run(model_id, arm, batched):
    ts = time.time()
    m = WhisperModel(model_id, device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4); lap("load_" + arm)
    kw = dict(beam_size=1, language="ar", vad_filter=True, vad_parameters={"min_silence_duration_ms": 300},
              condition_on_previous_text=False, temperature=0, initial_prompt=PROMPT)
    if batched:
        segs, info = BatchedInferencePipeline(model=m).transcribe(aud, batch_size=8, **kw)
    else:
        segs, info = m.transcribe(aud, **kw)
    lines = []
    for s in segs:
        a = int(s.start); lines.append(f"[{a//60:02d}:{a%60:02d}] {s.text.strip()}")
    open(f"{out}/fw_{arm}.txt", "w", encoding="utf-8").write("\n".join(lines))
    T["decode_" + arm] = round(time.time() - ts, 1)
    print("arm", arm, "lines", len(lines), "words", sum(len(l.split()) for l in lines), "decode_s", T["decode_" + arm], "audio_s", dur, flush=True)
    del m
for arm in ARMS:
    if arm == "egarp":
        CT = "ct2model"
        if not os.path.exists(CT + "/model.bin"):
            sh(sys.executable, "-m", "pip", "install", "-q", "ctranslate2", "transformers", "sentencepiece", "huggingface_hub")
            sh("ct2-transformers-converter", "--model", "mohammedaly22/whisper-large-v3-turbo-egyptian-code-switching",
               "--output_dir", CT, "--quantization", "int8", "--copy_files", "tokenizer.json", "--force")
            from huggingface_hub import hf_hub_download
            shutil.copy(hf_hub_download("openai/whisper-large-v3-turbo", "preprocessor_config.json"), CT + "/preprocessor_config.json")
            lap("convert_egarp")
        run(CT, "egarp", batched=False)
    elif arm == "lv3bp":
        run("large-v3", "lv3bp", batched=True)
json.dump({"timings": T, "cpus": os.cpu_count(), "audio_s": dur}, open(f"{out}/fw_timing.json", "w"))
print("fulllab done", T, flush=True)
