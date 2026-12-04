#!/usr/bin/env python3
"""Lab-only: Gemini 3.5 Transcribe with an injected English-term glossary + code-switching/spelling instruction, silence-based 3-5 min chunks, rerun of chunks with dangling 'ال'. Glossary derives from the pinned audio-derived transcript only. Stops on daily quota (never rotates keys). No Telegram."""
import sys, os, json, subprocess, re, base64, time, random, urllib.request, urllib.error, collections
import lecture, asr2
sys.excepthook = lambda t, v, tb: (print("gemlab3 crashed:", repr(v)[:300], flush=True), sys.exit(0))
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
txt = open("lab_v3b.txt", encoding="utf-8").read()
cnt = collections.Counter(w.lower() for w in re.findall(r"[A-Za-z][A-Za-z\-]{3,}(?: [A-Za-z][A-Za-z\-]{3,}){0,2}", txt))
gl = [w for w, c in cnt.most_common(120) if c >= 2][:90]
PROMPT = ("Transcribe this Egyptian Arabic medical lecture verbatim. The speaker code-switches: English medical terms must be written in English (Latin letters), never transliterated into Arabic letters. "
          "Likely English terms: " + ", ".join(gl) + ". Write Arabic in standard orthography: keep hamza (أ إ آ) and taa marbuta (ة), write Egyptian dialect words as spoken (إزيكم، ده، دي، إيه، اللي), "
          "never leave a dangling definite article 'ال' detached from its word, do not drop or summarize anything, keep repetitions.")
def ts(path):
    k = os.environ.get("GEMINI_API_KEY", ""); b64 = base64.b64encode(open(path, "rb").read()).decode()
    body = {"model": lecture.GEMINI_ASR, "input": [{"type": "text", "text": PROMPT}, {"type": "audio", "data": b64, "mime_type": "audio/ogg"}],
            "generation_config": {"transcription_config": {"mode": {"type": "verbatim", "timestamp_granularities": ["word"]}}}}
    last = None
    for i in range(8):
        req = urllib.request.Request("https://generativelanguage.googleapis.com/v1beta/interactions", json.dumps(body).encode(), {"Content-Type": "application/json", "x-goog-api-key": k})
        try: j = json.loads(urllib.request.urlopen(req, timeout=600).read()); break
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:300]; last = f"http {e.code} {msg[:160]}"
            if e.code == 429:
                if re.search(r"per day|daily|PerDay", msg, re.I): raise lecture.QuotaPause(last)
                print("per-minute limit, sleeping 70s", flush=True); time.sleep(70); continue
            if e.code == 400: raise RuntimeError("400 " + msg)
        except Exception as e: last = str(e)[:100]
        time.sleep(10 * (i + 1) + random.random() * 5)
    else: raise RuntimeError("gemini ts failed: " + str(last))
    words = []
    for st in j.get("steps") or []:
        for c in st.get("content") or []:
            for a in c.get("annotations") or []:
                if a.get("type") == "word_info":
                    try: words.append((float(str(a["start_offset"]).rstrip("s")), a["text"]))
                    except Exception: pass
    if not words: raise RuntimeError("no word_info")
    return words
spans = asr2.speech_spans(src); chunks = asr2.plan_chunks(spans, target=200.0, cap=240.0)
print("glossary", len(gl), "chunks", len(chunks), flush=True)
lines = []; n = 0; info = []
for c in chunks:
    a, b = c["start"], c["end"]; f = f"{out}/h{n:02d}.ogg"
    subprocess.run(["ffmpeg","-v","error","-y","-ss",str(a),"-t",str(b-a),"-i",src,"-ac","1","-ar","16000","-c:a","libopus","-b:a","24k",f], check=True)
    try:
        words = ts(f); tries = 1
        while tries < 3 and sum(1 for _, w in words if w == "ال") >= 3:
            print("chunk", n, "dangling ال, rerun", flush=True); words = ts(f); tries += 1
    except lecture.QuotaPause as e:
        print("GEMINI QUOTA", str(e)[:100], flush=True); json.dump({"stopped_at_chunk": n, "msg": str(e)[:200]}, open(f"{out}/gem_quota.json", "w")); break
    except Exception as e:
        print("GEMINI FAIL", str(e)[:200], flush=True); json.dump({"stopped_at_chunk": n, "msg": str(e)[:200]}, open(f"{out}/gem_fail.json", "w")); break
    for i in range(0, len(words), 30):
        g = words[i:i+30]; s = int(g[0][0] + a)
        lines.append(f"[{s//60:02d}:{s%60:02d}] " + " ".join(w for _, w in g))
    time.sleep(45)
    info.append({"chunk": n, "words": len(words), "tries": tries}); print("chunk", n, "ok", len(words), "words", flush=True); n += 1
open(f"{out}/gemini3_transcript.txt", "w", encoding="utf-8").write("\n".join(lines))
json.dump(info, open(f"{out}/gem3_info.json", "w"))
print("done", n, "chunks of", len(chunks), flush=True)
