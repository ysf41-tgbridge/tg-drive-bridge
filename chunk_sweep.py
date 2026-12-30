#!/usr/bin/env python3
"""Three silence-aligned chunk sizes on one lecture, transcribed locally on a GPU, timed and saved.

Why: the boundary at silence is what protects the terms, and the length only moves the request count.
This measures that on one lecture without spending a single Groq request, so the quota cannot distort
the comparison. Cuts come from the same asr2.speech_spans + asr2.plan_chunks the bot uses.

Usage: python chunk_sweep.py AUDIO OUTDIR [sizes...]   (default 30 90 120)
"""
import json
import os
import pathlib
import subprocess
import sys
import time

import asr2

MODEL = os.environ.get("SWEEP_MODEL", "large-v3")


def cut(src, chunks, outdir, tag):
    paths = []
    outdir.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(chunks):
        p = outdir / f"{tag}_{i:03d}.flac"
        if not p.exists() or p.stat().st_size < 500:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(c["start"]), "-t", str(c["end"] - c["start"]),
                            "-i", str(src), "-ac", "1", "-ar", "16000", "-c:a", "flac", str(p)], check=True)
        paths.append(p)
    return paths


def main():
    src = pathlib.Path(sys.argv[1])
    out = pathlib.Path(sys.argv[2])
    sizes = [float(x) for x in sys.argv[3:]] or [30.0, 90.0, 120.0, 600.0]
    out.mkdir(parents=True, exist_ok=True)
    from faster_whisper import WhisperModel
    device = "cuda" if os.environ.get("SWEEP_CUDA", "1") == "1" else "cpu"
    t0 = time.time()
    model = WhisperModel(MODEL, device=device, compute_type="float16" if device == "cuda" else "int8")
    print(f"model {MODEL} on {device} loaded in {time.time() - t0:.1f}s", flush=True)
    spans = asr2.speech_spans(str(src))
    print(f"speech spans: {len(spans)}", flush=True)
    summary = []
    for size in sizes:
        chunks = asr2.plan_chunks(spans, target=size, cap=size * 1.2)
        files = cut(src, chunks, out / "cuts", f"c{int(size)}")
        t1 = time.time()
        parts = []
        for p in files:
            segs, _ = model.transcribe(str(p), language="ar", beam_size=5, vad_filter=False)
            parts.append(" ".join(s.text.strip() for s in segs))
        text = " ".join(parts)
        dt = time.time() - t1
        (out / f"transcript_{int(size)}.txt").write_text(text, encoding="utf-8")
        audio_s = sum(c["end"] - c["start"] for c in chunks)
        sizes_mb = [round(f.stat().st_size / 1e6, 1) for f in files]
        row = {"size": size, "chunks": len(chunks), "seconds": round(dt, 1),
               "x_realtime": round(audio_s / dt, 2) if dt else None, "words": len(text.split()),
               "chunk_mb_max": max(sizes_mb), "chunk_mb_avg": round(sum(sizes_mb) / len(sizes_mb), 1),
               "over_25mb": any(x > 25 for x in sizes_mb)}
        summary.append(row)
        print("RESULT " + json.dumps(row), flush=True)
    (out / "sweep.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
