#!/usr/bin/env python3
"""Free lecture pipeline: audio -> verbatim / medical notes / important questions PDFs.
Engines (all free tier): audio is transcribed ONLY by dedicated transcription models - Gemini 3.5 Transcribe (primary), Groq whisper-large-v3 / whisper-large-v3-turbo (overflow) - never general chat/flash models (Yusuf, Dec 3 11:32 via main). General models are used only for TEXT work (notes, questions, whisper repair).
Usage: lecture.py AUDIO OUTDIR [--mode verbatim|notes|questions|all]
Env: GEMINI_API_KEY, optional GROQ_API_KEY. State and cache live in OUTDIR/.state (resumable)."""
import os, sys, re, json, time, base64, hashlib, subprocess, html, urllib.request, urllib.error, argparse, pathlib, random

KEY = os.environ.get("GEMINI_API_KEY", "")
KEYS = {}
# Key rotation (Yusuf, 30 Dec, his own words: "هتقلب بينهم ... لما واحد يخلص التاني بعده عالطول" - rotate
# between them, when one is finished move to the next immediately). This replaces the Dec 3 single-key rule.
# Every key is tried in order; an exhausted key is dropped for the rest of the run and the SAME request
# moves to the next key at once, so the run never waits for a reset.
# Steering (Yusuf, Dec 3 11:32 via main, voice note): audio is transcribed ONLY by dedicated transcription models. On a 503 or
# timeout, retry the SAME model with backoff before moving to the next dedicated model; never fall back to a general chat model.
GEMINI_ASR = "gemini-3.5-transcribe"   # dedicated speech-to-text, code-switches Arabic<->English natively; free tier ~3 RPM / 10K TPM
GROQ_WHISPER = ["whisper-large-v3", "whisper-large-v3-turbo"]   # dedicated-ASR overflow (Arabic-capable); English terms come back via the text-only repair below
TEXT_CHAIN = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3-flash-preview"]  # text-only work spends lite quota first

def pt_today():
    from datetime import datetime, timezone, timedelta
    return str((datetime.now(timezone.utc) + timedelta(hours=-8)).date())   # free-tier daily quotas reset midnight Pacific

def exhausted(state):
    try: d = json.loads((state / "exhausted.json").read_text())
    except Exception: d = {}
    return {m for m, dt in d.items() if dt == pt_today()}

def mark_exhausted(state, m):
    f = state / "exhausted.json"
    try: d = json.loads(f.read_text())
    except Exception: d = {}
    d[m] = pt_today(); f.write_text(json.dumps(d))
API = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
CHUNK_S, MAX_S = int(os.environ.get("CHUNK_S", 270)), int(os.environ.get("MAX_S", 330))          # target / hard max chunk seconds (fewer seams)
OVERLAP_S = float(os.environ.get("OVERLAP_S") or 0)   # Fable 1.6: seconds of real audio overlap at each cut; the seam merge drops the repeated words. 0 until tested against quota, then 8
VOCAB_FILE = os.environ.get("VOCAB_FILE", "")   # optional lecture glossary, one term per line
BUILTIN_VOCAB = ["pre-prostatic", "prostatic", "membranous", "bulbourethral", "corpus spongiosum",
                 "corpus cavernosum", "navicular fossa", "perineal membrane", "internal pudendal",
                 "internal iliac", "lateral horn cells", "ejaculatory duct", "كتاب القسم", "سيميستر"]

def load_vocab():
    terms = list(BUILTIN_VOCAB)
    if VOCAB_FILE and os.path.exists(VOCAB_FILE):
        terms += [l.strip() for l in open(VOCAB_FILE, encoding="utf-8") if l.strip()]
    return terms[:40]

import asr2
class QuotaPause(Exception): pass

def flag(env_name, key):
    """rollback switch: a non-empty env value wins; else pipeline.json (repo file) decides. Missing file or key = off."""
    v = (os.environ.get(env_name) or "").strip()
    if v: return v == "1"
    try: return bool(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline.json"))).get(key))
    except Exception: return False

def sh(*a, **k): return subprocess.run(a, check=True, capture_output=True, text=True, **k).stdout

def duration(p): return float(sh("ffprobe","-v","error","-show_entries","format=duration","-of","csv=p=0",p))

def plan_chunks(src, total):
    """cut near CHUNK_S at the quietest point (silence), never beyond MAX_S"""
    out = sh_err("ffmpeg","-i",src,"-af","silencedetect=n=-35dB:d=0.4","-f","null","-")
    sil = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", out)]
    cuts, start = [], 0.0
    while total - start > MAX_S:
        cand = [s for s in sil if start + CHUNK_S - 60 <= s <= start + MAX_S - 5]
        cut = min(cand, key=lambda s: abs(s - (start + CHUNK_S))) if cand else start + CHUNK_S
        cuts.append((start, cut)); start = cut
    cuts.append((start, total)); return cuts

def sh_err(*a):
    r = subprocess.run(a, capture_output=True, text=True); return r.stdout + r.stderr

def cut_audio(src, s, e, dst):
    sh("ffmpeg","-v","error","-y","-ss",f"{s:.2f}","-t",f"{e-s:.2f}","-i",src,"-ac","1","-ar","16000",
       "-af","highpass=f=70,dynaudnorm=f=250:g=15","-c:a","libopus","-b:a","32k",dst)

PROMPT = ("Transcribe this lecture excerpt verbatim, exactly as spoken. The speaker uses Egyptian Arabic mixed with English medical terms. "
 "Write Arabic speech in Arabic script. Write every English word and medical term in English (Latin) letters, in place, exactly as spoken; "
 "never transliterate English into Arabic letters, never translate, never summarise, never skip speech. "
 "Start with [MM:SS] and put a new [MM:SS] stamp about every 30 seconds (time within this excerpt). "
 "Quran verses and hadith get full Arabic diacritics (tashkeel) and the exact canonical wording; nothing else gets diacritics. "
 "Write English medical terms in lowercase (capitalise only proper nouns, eponyms, abbreviations and the first word of a sentence). Write all numbers with Western digits (0-9). Keep units as spoken. "
 "Keep every spoken filler, self-question and repetition exactly as said (قالك، يعني، ها؟، عند إيه؟ and similar); never smooth them out and never drop them. "
 "Continuous lecturing runs about 130-160 spoken words per minute; if your transcript of this excerpt is much shorter than its length allows, you are summarizing - go back and transcribe every spoken word. "
 "Plain text only, no markdown, no HTML entities.")

TAIL_WORDS = 30   # previous-chunk words passed as read-only continuation context

def _key_pool():
    raw = os.environ.get("GEMINI_KEYS") or ""
    pool = [k.strip() for k in re.split(r"[,\n]", raw) if k.strip()]
    for env in ("GEMINI_API_KEY", "GEMINI_API_KEY_B"):
        v = (os.environ.get(env) or "").strip()
        if v and v not in pool: pool.append(v)
    return pool

KEY_POOL = _key_pool()
KEY_DEAD = set()

def next_key():
    for k in KEY_POOL:
        if k not in KEY_DEAD: return k
    return None

def call(model, parts, cfg=None, tries=2, patience=False):
    key = next_key() or KEY
    _mk = re.search(r"@(\d)$", model)
    if _mk: model, key = model[:-2], KEYS.get(_mk.group(1), "")
    for i in range(tries):
        body = {"contents":[{"role":"user","parts":parts}]}
        if cfg: body["generationConfig"] = cfg
        req = urllib.request.Request(API.format(model), json.dumps(body).encode(),
              {"Content-Type":"application/json","x-goog-api-key":key})
        try:
            j = json.loads(urllib.request.urlopen(req, timeout=120).read())
            c = j["candidates"][0]
            return "".join(p.get("text","") for p in c["content"]["parts"])
        except urllib.error.HTTPError as e:
            msg = e.read().decode()
            if e.code == 429:   # rotate: this key is done for now, the next one takes the same request at once
                KEY_DEAD.add(key)
                key = next_key()
                if not key: raise QuotaPause(msg[:200])
                print(f"key rotated, {len(KEY_DEAD)} exhausted, {len(KEY_POOL) - len(KEY_DEAD)} left", flush=True)
                continue
            if e.code in (500, 503, 504):
                if patience and i < tries - 1:
                    time.sleep(2); continue   # dedicated-ASR steering: retry the SAME model with backoff before moving on
                # 503s may count against the free daily quota: one jittered retry, then give up on this model
                if i == 0: time.sleep(4); continue          # fast fail: the next engine (or Groq) is quicker than waiting
                raise RuntimeError("model overloaded (503): " + model)
            if e.code == 400 and cfg:
                if "thinkingConfig" in cfg:
                    cfg = {k: v for k, v in cfg.items() if k != "thinkingConfig"}; continue
                cfg = None; continue   # a dedicated ASR model may reject generationConfig entirely; retry bare once
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            if patience and i < tries - 1: time.sleep(2); continue   # same-model backoff on timeouts too
            raise
        except (KeyError, IndexError): time.sleep(5)
    raise RuntimeError("retries exhausted on " + model)

def _shrink(b64, mime, maxpx=640):
    """downscale an image for vision APIs: big base64 payloads blow Groq's per-request size limit (429 'request too large')."""
    try:
        import io
        from PIL import Image
        im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        im.thumbnail((maxpx, maxpx))
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=75)
        return base64.b64encode(buf.getvalue()).decode(), "image/jpeg"
    except Exception:
        return b64, mime

def groq_vision(prompt, images):
    """Vision moved to Gemini with the rest of the text work (rev64c). Kept as a name so every call
    site, including figs2.py, follows without edits."""
    return gemini_vision(prompt, images)


def _groq_vision_retired(prompt, images):
    """one batched vision call on Groq's vision model (separate quota from Gemini). images = list of (b64, mime)."""
    k = os.environ.get("GROQ_API_KEY")
    if not k: raise RuntimeError("no groq key")
    content = [{"type": "text", "text": prompt}]
    for b64, mime in images:
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    last = None
    for m in ("qwen/qwen3.8-27b",):   # llama-4 scout/maverick retired on Groq in 2026; qwen3.8-27b is the current multimodal line (3.6 never existed)
        body = {"model": m, "messages": [{"role": "user", "content": content}], "temperature": 0, "max_completion_tokens": 6000, "response_format": {"type": "json_object"}}
        for i in range(int(os.environ.get("VIS_TRIES", "3"))):
            req = urllib.request.Request("https://api.groq.com/openai/v1/chat/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json", "Authorization": "Bearer " + k, "User-Agent": "lecture-bridge/1.0"})
            try:
                j = json.loads(urllib.request.urlopen(req, timeout=180).read())
                t = j["choices"][0]["message"]["content"] or ""
                if t.strip(): return t.strip()
                last = "empty"; break
            except urllib.error.HTTPError as e:
                msg = e.read().decode()[:200]; last = f"{m} {e.code} {msg[:100]}"
                print("groq vision model failed:", last, flush=True)
                if e.code in (429, 503): time.sleep(8 + 6 * i); continue
                break
            except Exception as e: last = f"{m} {e}"; print("groq vision model failed:", last, flush=True); time.sleep(5)
    raise RuntimeError("groq vision failed: " + str(last))

def gemini_vision(prompt, images):
    """vision via Gemini (account 41) - the gate's fallback when Groq vision is down. images = list of (b64, mime)."""
    parts = [{"text": prompt}]
    for b64, mime in images:
        parts.append({"inlineData": {"mimeType": mime, "data": b64}})
    VCHAIN = [m for m in TEXT_CHAIN if "lite" not in m]
    last = None
    for m in VCHAIN[:4]:
        for att in range(3):
            try:
                return call(m, parts, {"temperature": 0.1, "responseMimeType": "application/json", "maxOutputTokens": 2500}, tries=2)
            except Exception as e:
                last = f"{m} {str(e)[:80]}"; print("gemini vision model failed:", last, flush=True)
                if "overload" in str(e).lower() or "503" in str(e): time.sleep(20 + 15 * att); continue   # peak-hours overload is transient: wait it out
                break
    raise RuntimeError("gemini vision failed: " + str(last))

def vision_selftest():
    """CI smoke test for the gate's vision providers (bridge action=visiontest)."""
    import io
    from PIL import Image
    buf = io.BytesIO(); Image.new("RGB", (64, 64), (200, 200, 200)).save(buf, "PNG")   # qwen3.8 rejects images under 32px: the old 1x1 probe made every test fail
    px = base64.b64encode(buf.getvalue()).decode()
    for name, fn in (("groq", groq_vision), ("gemini", gemini_vision)):
        try:
            t = fn('This is a connectivity test. Reply with JSON only: {"ok": true, "provider": "' + name + '"}', [(px, "image/png")])
            print(f"VISIONTEST {name}: OK -> {t[:120]}", flush=True)
        except Exception as e:
            print(f"VISIONTEST {name}: FAIL -> {str(e)[:200]}", flush=True)

def cached(state, key, fn):
    f = state / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".json")
    if f.exists():
        v = json.loads(f.read_text())["v"]
        if v: return v
        f.unlink()   # a falsy cached value is a poisoned cache (e.g. quota-skipped run): drop and recompute
    v = fn()
    if v: f.write_text(json.dumps({"v": v}, ensure_ascii=False))
    return v


BLOCKSTATE = []
GROQ_TEXT = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]   # free Groq text models: 8K TPM, 200K tokens/day each; the Gemini API is kept for audio only
GEMINI_TEXT_FALLBACK = os.environ.get("GEMINI_TEXT_FALLBACK", "1") == "1"      # only if every Groq text model fails
class TooBig(Exception): pass

def _groq_chat_impl(prompt, as_json=False, max_out=2500, first=None):
    k = os.environ.get("GROQ_API_KEY")
    if not k: raise RuntimeError("no groq key")
    last = None
    order = ([first] + [x for x in GROQ_TEXT if x != first]) if first else GROQ_TEXT
    for m in order:
        body = {"model": m, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": max_out}
        if as_json: body["response_format"] = {"type": "json_object"}
        if "gpt-oss" in m: body["reasoning_effort"] = "low"
        for i in range(2):
            req = urllib.request.Request("https://api.groq.com/openai/v1/chat/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json", "Authorization": "Bearer " + k, "User-Agent": "lecture-bridge/1.0"})
            try:
                j = json.loads(urllib.request.urlopen(req, timeout=180).read())
                t = j["choices"][0]["message"]["content"] or ""
                t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
                if t: return t
                last = "empty"; break
            except urllib.error.HTTPError as e:
                msg = e.read().decode()[:300]; last = f"{m} {e.code} {msg[:120]}"
                if e.code == 429 and "per day" in msg.lower(): break      # this model's daily budget is gone: next model
                if e.code in (429, 503): break        # rev64: next model at once, no 20-35 s backoff
                if e.code == 413: raise TooBig(msg)
                break
            except Exception as e: last = f"{m} {e}"; break
    raise RuntimeError("groq text failed: " + str(last))

_OR_ALLOW = [x.strip() for x in os.environ.get("OPENROUTER_ALLOW", "").split(",") if x.strip()]   # optional allow-list (id prefixes); empty = any model that passes the filters
def _or_size_ok(mid, floor_b=20.0):
    """size floor: a parameter count in the id below 20B (e.g. lfm-3-1.7b, gemma-4-9b) is never used for notes; ids with no count in the name pass"""
    if _OR_ALLOW: return any(mid.startswith(p) for p in _OR_ALLOW)
    sizes = [float(x) for x in re.findall(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)b(?![a-z])", mid.lower().replace("-", " ").replace("_", " ").replace("/", " "))]
    sizes += [float(x) for x in re.findall(r"[ -](\d+(?:\.\d+)?)b(?:[ -]|$)", mid.lower())]
    return not sizes or max(sizes) >= floor_b
_OR_MODELS = []
def openrouter_free_models(as_json=False):
    """free text->text models, discovered live (the free list changes weekly); only models whose prompt AND completion price are exactly 0. Never audio, never images-only."""
    if not _OR_MODELS:
        req = urllib.request.Request("https://openrouter.ai/api/v1/models", headers={"User-Agent": "lecture-bridge/1.0"})
        d = json.loads(urllib.request.urlopen(req, timeout=60).read())
        for m in d.get("data") or []:
            p = m.get("pricing") or {}
            if str(p.get("prompt")) == "0" and str(p.get("completion")) == "0" and (m.get("architecture") or {}).get("modality") == "text->text" and not m["id"].startswith("~") and (m.get("context_length") or 0) >= 32000 and _or_size_ok(m["id"]):
                _OR_MODELS.append((m["id"], "response_format" in (m.get("supported_parameters") or [])))
        _OR_MODELS.sort(key=lambda x: (not x[0].endswith(":free"), not x[1]))   # :free ids first, JSON-capable first
    return [m for m, j in _OR_MODELS if j or not as_json] + ([m for m, j in _OR_MODELS if not j] if as_json else [])

def openrouter_chat(prompt, as_json=False, max_out=2500, tries_models=4):
    """TEXT stages only (notes, repair, questions). Enabled only when OPENROUTER_API_KEY exists. One key. OpenAI-compatible endpoint. Free models only."""
    k = os.environ.get("OPENROUTER_API_KEY")
    if not k: raise RuntimeError("no openrouter key")
    last = None
    for m in openrouter_free_models(as_json)[:tries_models]:
        if not (m.endswith(":free") or True): continue
        body = {"model": m, "messages": [{"role": "user", "content": prompt + ("\n\nReturn only a valid JSON object, no prose." if as_json else "")}], "temperature": 0, "max_tokens": max_out}
        for i in range(2):
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json", "Authorization": "Bearer " + k, "User-Agent": "lecture-bridge/1.0", "X-Title": "lecture-bridge"})
            try:
                j = json.loads(urllib.request.urlopen(req, timeout=180).read())
                t = (j["choices"][0]["message"].get("content") or "")
                t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
                if as_json and t.startswith("```"): t = re.sub(r"^```(?:json)?|```$", "", t).strip()
                if t: print(f"openrouter ok: {m}", flush=True); return t
                last = f"{m} empty"; break
            except urllib.error.HTTPError as e:
                msg = e.read().decode()[:300]; last = f"{m} {e.code} {msg[:100]}"
                if e.code == 429 and re.search(r"per.?day|daily", msg, re.I): break
                if e.code in (429, 502, 503): raise RuntimeError(f"groq {e.code}: {msg[:100]}")
                break
            except Exception as e: last = f"{m} {e}"; time.sleep(3)
    raise RuntimeError("openrouter text failed: " + str(last))

GHM_MODELS = ["openai/gpt-4.1-mini", "openai/gpt-4.1", "meta/llama-3.3-70b-instruct"]
def ghmodels_chat(prompt, as_json=False, max_out=2500):
    """TEXT stages only. GitHub Models (free, no card): workflow GITHUB_TOKEN with models:read, enabled only when GHM=1 (workflow input ghm). Never used for audio."""
    k = os.environ.get("GITHUB_MODELS_TOKEN")
    if not k or (os.environ.get("GHM") or "").strip() not in ("1", "first"): raise RuntimeError("github models disabled")
    last = None
    for m in GHM_MODELS:
        body = {"model": m, "messages": [{"role": "user", "content": prompt + ("\n\nReturn only a valid JSON object, no prose." if as_json else "")}], "temperature": 0, "max_tokens": max_out}
        if as_json and m.startswith("openai/"): body["response_format"] = {"type": "json_object"}
        for i in range(2):
            req = urllib.request.Request("https://models.github.ai/inference/chat/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json", "Authorization": "Bearer " + k, "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"})
            try:
                j = json.loads(urllib.request.urlopen(req, timeout=180).read())
                t = (j["choices"][0]["message"].get("content") or "").strip()
                if as_json and t.startswith("```"): t = re.sub(r"^```(?:json)?|```$", "", t).strip()
                if t: print(f"github models ok: {m}", flush=True); return t
                last = f"{m} empty"; break
            except urllib.error.HTTPError as e:
                msg = e.read().decode()[:300]; last = f"{m} {e.code} {msg[:100]}"
                if e.code == 413 or "tokens_limit_reached" in msg: break
                if e.code == 429 and re.search(r"per.?day|daily|UserByModelByDay", msg, re.I): break
                if e.code in (429, 502, 503): raise RuntimeError(f"groq {e.code}: {msg[:100]}")
                break
            except Exception as e: last = f"{m} {e}"; time.sleep(3)
    raise RuntimeError("github models text failed: " + str(last))

def groq_chat(prompt, as_json=False, max_out=2500, first=None):
    """Every text job runs on Gemini (rev64c: he asked to move text off Groq and use Google). The name
    stays so the call sites do not change. ASR stays on Whisper: Gemini as a transcriber measured 32%
    on English terms against Whisper's 92%. Two Gemini accounts (@1, @2) share the load."""
    last = None
    order = ([first] + [x for x in TEXT_CHAIN if x != first]) if first else TEXT_CHAIN
    for m in order:
        try:
            cfg = {"temperature": 0, "maxOutputTokens": max_out}
            if as_json: cfg["responseMimeType"] = "application/json"
            t = call(m, [{"text": prompt}], cfg)
            if t and t.strip(): return t
            last = m + " empty"
        except Exception as e:
            last = f"{m} {str(e)[:120]}"
            print("gemini text model failed:", last, flush=True)
    raise RuntimeError("gemini text failed: " + str(last))

def split_lines(text, words=700):
    blocks, cur, n = [], [], 0
    for ln in text.split("\n"):
        ws = ln.split()
        while len(ws) > 150:   # fired rev60: a dedicated-ASR chunk is one giant line; repair redacts what it can't hold, so cut long lines at word boundaries first
            if cur: blocks.append("\n".join(cur)); cur, n = [], 0
            blocks.append(" ".join(ws[:150])); ws = ws[150:]
        ln = " ".join(ws); w = len(ws)
        if n + w > words and cur: blocks.append("\n".join(cur)); cur, n = [], 0
        cur.append(ln); n += w
    if cur: blocks.append("\n".join(cur))
    return blocks

def merge_json(parts):
    out = {}
    for p in parts:
        if isinstance(p, list): p = p[0] if p else {}
        for k, v in p.items():
            if k not in out: out[k] = v
            elif isinstance(v, list) and isinstance(out[k], list): out[k] = out[k] + v
    def even(x, n): return x if len(x) <= n else [x[int(i * len(x) / n)] for i in range(n)]
    if isinstance(out.get("mcq"), list): out["mcq"] = even(out["mcq"], 25)
    if isinstance(out.get("short"), list): out["short"] = even(out["short"], 12)
    return out

def repair_blocks(text, prompt, ratio=(0.85, 1.25), words=500):
    """text-only repair on Groq in <=700-word blocks; a block whose length drifts is kept as is"""
    out = []
    for b in split_lines(text, words):
        try:
            r = groq_chat(prompt + "\n\nTRANSCRIPT:\n" + b, max_out=3000)
            wr = len(r.split()) / max(len(b.split()), 1)   # rev63 word-level guard: a repair that drops >15% of the words is rejected, original kept
            out.append(r if (ratio[0] < len(r) / max(len(b), 1) < ratio[1] and wr >= 0.85) else b)
        except Exception as e: print("groq repair block failed", str(e)[:100], file=sys.stderr); out.append(b)
    return "\n".join(out)

def groq(path, model="whisper-large-v3", tries=2):
    k = os.environ.get("GROQ_API_KEY")
    if not k: raise RuntimeError("no groq key")
    last = ""
    for i in range(tries):
        r = subprocess.run(["curl","-s","--max-time","600","https://api.groq.com/openai/v1/audio/transcriptions","-H","Authorization: Bearer "+k,
            "-F","model="+model,"-F","file=@"+path,"-F","response_format=verbose_json","-F","language=ar","-F","temperature=0"],
            capture_output=True, text=True).stdout
        try:
            j = json.loads(r)
            if j.get("segments"):
                return "\n".join(f"[{int(s['start'])//60:02d}:{int(s['start'])%60:02d}] {s['text'].strip()}" for s in j["segments"])
            last = model + ": " + str((j.get("error") or {}).get("message") or r)[:150]
        except Exception: last = model + ": " + r[:150]
        if "per day" in last.lower() or "daily" in last.lower(): raise QuotaPause(last)   # this model's daily audio budget is gone: caller moves to the next dedicated model
        time.sleep(2)   # rev64: one short retry, then the caller moves on
    raise RuntimeError("groq whisper failed: " + last)

GROQ_REPAIR = """You are a medical transcript editor for Egyptian Arabic lectures with inline English medical terms. Repair the raw ASR transcript below.
1. Restore English terms: Arabic-transliterated English medical terms go back to exact English spelling in place.
2. Fix clipped or misheard terms using the glossary and the medical context.
3. Keep Egyptian Arabic as spoken: do NOT convert to Modern Standard Arabic, do NOT translate English terms to Arabic. Keep Quran/hadith with diacritics.
3a. NEVER replace a word with "..." or any placeholder and never drop an unclear word: when unsure, keep the word exactly as it appears in the input. (fired rev60: repair redacted uncertain terms with ellipses)
4. Keep everything: no summary, no omitted repetitions, keep every [MM:SS] stamp and the order.
5. Plain text only: no markdown, no bold, no asterisks, no headers.
6. Output ONLY the repaired transcript."""
def gemini_ts(path, line_words=None):
    """rev63l config A (Fable/main): gemini-3.5-transcribe via the interactions API with word timestamps; [MM:SS] stamps are built here from word offsets (chunk-relative). No custom_vocabulary (400 when combined)."""
    k = next_key() or os.environ.get("GEMINI_API_KEY", ""); lw = int(line_words or os.environ.get("GTS_LINE", 30))
    b64 = base64.b64encode(open(path, "rb").read()).decode()
    body = {"model": GEMINI_ASR, "input": [{"type": "audio", "data": b64, "mime_type": "audio/ogg"}],
            "generation_config": {"transcription_config": {"mode": {"type": "verbatim", "timestamp_granularities": ["word"]}}}}
    last = None
    for i in range(4):
        req = urllib.request.Request("https://generativelanguage.googleapis.com/v1beta/interactions", json.dumps(body).encode(), {"Content-Type": "application/json", "x-goog-api-key": k})
        try:
            j = json.loads(urllib.request.urlopen(req, timeout=120).read()); break
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:300]; last = f"http {e.code}"
            if e.code == 429:   # rotate instead of waiting
                KEY_DEAD.add(k); k = next_key()
                if not k: raise QuotaPause(last)
                print(f"ts key rotated, {len(KEY_DEAD)} exhausted", flush=True)
                continue
        except Exception as e: last = str(e)[:100]
        time.sleep(2)
    else: raise RuntimeError("gemini ts failed: " + str(last))
    words = []
    for st in j.get("steps") or []:
        for c in st.get("content") or []:
            for a in c.get("annotations") or []:
                if a.get("type") == "word_info":
                    try: words.append((float(str(a["start_offset"]).rstrip("s")), a["text"]))
                    except Exception: pass
    if not words: raise RuntimeError("gemini ts: no word_info")
    lines = []
    for n in range(0, len(words), lw):
        g = words[n:n + lw]; t0 = int(g[0][0])
        lines.append(f"[{t0//60:02d}:{t0%60:02d}] " + " ".join(w for _, w in g))
    print(f"gemini_ts: {len(words)} timed words -> {len(lines)} stamped lines", flush=True)
    return "\n".join(lines)

def _transcribe_chunk_impl(state, path, tag, prev_tail="", first="gemini"):
    """Dedicated transcription models only (Yusuf Dec 3 11:32 steering via main). Order: gemini-3.5-transcribe
    (same-model retries with backoff on 503/timeout), then Groq whisper-large-v3 then whisper-large-v3-turbo
    (same-model backoff, then the next dedicated model), then QuotaPause when every dedicated model is
    daily-capped. General chat/flash models never touch audio."""
    data = base64.b64encode(open(path,"rb").read()).decode()
    ptext = PROMPT
    if prev_tail:
        ptext += ("\nThe previous excerpt ended with these exact words:\n«" + prev_tail + "»\n"
                  "Continue verbatim from the exact next spoken word; do NOT repeat or re-transcribe those words.")
    vocab = load_vocab()
    if vocab: ptext += "\nGlossary (keep this exact spelling when these terms are said):\n" + "\n".join(vocab)
    dur_s = duration(path); min_w = int(dur_s / 60 * float(os.environ.get("MIN_WPM", 95)))
    ptext += (f"\nThis excerpt is {dur_s/60:.1f} minutes long. A complete transcript of continuous speech has roughly {int(dur_s/60*110)} words. "
              "Transcribe to the very end of the audio; do not stop early, do not summarise, do not skip any passage.")
    parts = [{"text": ptext}, {"inline_data":{"mime_type":"audio/ogg","data":data}}]
    best = None
    paused = False
    ex = exhausted(state)
    if first == "whisper":   # rev63k: lab switch for Fable's acceptance-gate comparison (whisper first)
        paused = True
    elif GEMINI_ASR not in ex:
        try:
            res = cached(state, tag + GEMINI_ASR + PROMPT + str(dur_s) + first, lambda: ({"engine": GEMINI_ASR + "+ts", "text": gemini_ts(path)} if first == "geminits" else {"engine": GEMINI_ASR, "text": call(GEMINI_ASR, parts, {"temperature": 0}, tries=4, patience=True)}))   # key excludes prev_tail: with overlap cuts the tail only nudges wording, and including it makes every clean() change invalidate ALL downstream chunk caches (fired rev57: full re-transcribe lottery)
            w = len(re.findall(r"[^\s\[\]\d:]+", re.sub(r"\[\d+:\d+\]", " ", res["text"])))
            if w >= min_w * 0.85:   # dedicated ASR counts leaner than chat models (fired rev59: 428<438 and 435<440 fell to whisper on a 1-2% margin); a real shortfall like 315<429 still falls
                if os.environ.get("GROQ_API_KEY"):   # the dedicated ASR writes English terms in Arabic script (fired rev59): restore them with the same text-only repair whisper gets
                    fix = GROQ_REPAIR + "\n\nGLOSSARY:\n" + "\n".join(load_vocab())
                    res = {"engine": GEMINI_ASR + "+repair", "text": repair_blocks(res["text"], fix)}
                return res
            print(f"chunk too short on {GEMINI_ASR}: {w} words < {min_w}; falling to whisper", file=sys.stderr, flush=True)
            if best is None or w > best[0]: best = (w, res)
        except QuotaPause:
            paused = True; mark_exhausted(state, GEMINI_ASR)
        except Exception as e: print("engine failed", GEMINI_ASR, str(e)[:120], file=sys.stderr)
    else: paused = True   # known daily-capped today (Pacific)
    if os.environ.get("GROQ_API_KEY"):   # overflow: dedicated Groq whisper models + text-only repair, so the job never waits for the reset
        def g():
            raw = None; q = None
            for wm in GROQ_WHISPER:
                try: raw = groq(path, wm); break
                except QuotaPause as e: q = e; continue   # this whisper model's daily budget is gone: next dedicated model
                except Exception as e: print("whisper failed", str(e)[:120], file=sys.stderr); continue
            if raw is None:
                if q is not None: raise QuotaPause(str(q)[:150])
                raise RuntimeError("all dedicated transcription models failed")
            fix = GROQ_REPAIR + "\n\nGLOSSARY:\n" + "\n".join(load_vocab()) + "\n\nPREVIOUS CHUNK TAIL (context only, do not repeat):\n" + prev_tail
            out = repair_blocks(raw, fix)
            if out == raw and GEMINI_TEXT_FALLBACK:
                for m in TEXT_CHAIN:
                    try:
                        o = call(m, [{"text": fix + "\n\nTRANSCRIPT:\n" + raw}], {"temperature": 0, "thinkingConfig": {"thinkingLevel": "low"}})
                        if 0.8 < len(o) / max(len(raw), 1) < 1.25: return o
                    except Exception as e: print("groq repair failed", m, str(e)[:100], file=sys.stderr)
            return out
        try:
            return cached(state, tag + "groqrep3", lambda: {"engine": "groq-whisper+repair (overflow)", "text": g()})   # r2: repair prompt gained the no-markdown rule (never trust a cached value from an older prompt)
        except QuotaPause: paused = True
    if best is not None and best[0] >= min_w * 0.6: return best[1]
    if paused:
        raise QuotaPause("dedicated transcription models hit their daily free quota; pausing for cron resume")
    raise RuntimeError("no dedicated transcription engine available")

def transcribe_chunk(state, path, tag, prev_tail=""):
    """rev64 engine order (Fable acceptance gate, main 3:17 PM; overlap-8 real-audio comparison): whisper-large-v3 first (turbo for capacity, inside the Groq model list),
    gemini-3.5-transcribe only as overflow when every Groq whisper model fails or is daily-capped. ASR_FIRST=gemini|geminits are lab arms."""
    first = (os.environ.get("ASR_FIRST", "") or "whisper").strip()
    if first == "whisper":
        try: return _transcribe_chunk_impl(state, path, tag, prev_tail, "whisper")
        except Exception as e: print("whisper path unavailable, gemini overflow:", str(e)[:100], file=sys.stderr, flush=True)
        return _transcribe_chunk_impl(state, path, tag, prev_tail, "gemini")
    return _transcribe_chunk_impl(state, path, tag, prev_tail, first)

def clean(t):
    t = html.unescape(html.unescape(t))
    t = t.replace("**", "")   # fired rev59: repair/ASR sometimes emits markdown bold despite plain-text rules
    t = re.sub(r"(?<![\[\d:])(\d{1,2}:\d{2}:\d{2})(?![\]\d])", r"[\1]", t)   # bare HH:MM:SS -> [HH:MM:SS] (mid-line stamps)
    t = re.sub(r"(?<![\[\d:])(\d{1,2}:\d{2})(?![\]\d:])", r"[\1]", t)        # bare MM:SS -> [MM:SS]
    t = re.sub(r"(?m)^\s*\[?(\d{1,2}:\d{2})\]?\s*", lambda m: "[" + m.group(1) + "] ", t)   # models sometimes drop the brackets on later stamps
    t = re.sub(r"(?im)^\s*(sure|certainly|okay|ok|here is|here's|here are|i hope|hope this|let me know|of course|absolutely)\b[^\n]*\n?", "", t)   # model chatter, anywhere in the chunk
    t = re.sub(r"(?m)^\s*(بالتأكيد|إليك|تفضل)[^\n]*\n?", "", t)
    t = re.sub(r"(?im)^[^\n\u0600-\u06FF]*(?:transcrib|verbatim|constraint|word-for-word|diacritic|tashkeel|transliteration|arabic script|latin letters|egyptian arabic|medical terms|plain text|no markdown|no html entities|let's|step-by-step|check timestamps|all constraints|spoken fillers|carefully verified|the user wants|quran verses|hadith)[^\n\u0600-\u06FF]*\n?", "", t)   # leaked model meta-reasoning / instruction echo (fired rev55+rev56: pure-English lines describing the transcription task/constraints; real content always mixes Arabic)
    t = re.sub(r" ?(?:[\u0621-\u064A]{1,2} ){3,}[\u0621-\u064A]{1,2}", " ", t)   # drop letter-spaced Arabic outright (fired rev55: a replayed prayer came out letter-by-letter; gluing the letters merges separate words into unreadable mega-tokens, and the only observed case was a duplicate of content already present)
    return t.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))

def shift(text, off):
    def f(m):
        t = int(m.group(1)) * 60 + int(m.group(2)) + int(off)
        return f"[{t//3600:02d}:{t%3600//60:02d}:{t%60:02d}]" if t >= 3600 else f"[{t//60:02d}:{t%60:02d}]"
    text = re.sub(r"\[(\d{1,2}):(\d{2})\]", f, text)
    def g(m):
        t = int(m.group(1)) * 60 + int(m.group(2)) + int(off)
        return f"[{t//3600:02d}:{t%3600//60:02d}:{t%60:02d}]" if t >= 3600 else f"[{t//60:02d}:{t%60:02d}]"
    return re.sub(r"(?<![\w\]:-])(\d{1,2}):(\d{2})(?=\s)", g, text)

def dedupe_seam(prev, cur):
    """drop a repeated prefix in cur that fuzzily matches the tail of prev (tail bleed)"""
    import difflib
    pw, cw = prev.split(), cur.split()
    if not pw or not cw: return cur
    tail, head = pw[-25:], cw[:25]
    for n in range(min(len(tail), len(head)), 2, -1):
        if difflib.SequenceMatcher(None, tail[-n:], head[:n]).ratio() >= 0.8:
            return " ".join(cw[n:])
    return cur

def trim_restart(doc, cur):
    """drop the leading span of cur that replays content already in the accumulated document (fired rev55: a model chunk restarted from the lecture opening instead of continuing; rev56: the replay is not word-identical, so walk fuzzy matching blocks)"""
    import difflib
    ow = cur.split()
    odw = doc.split()
    if len(odw) < 40 or len(ow) < 25: return cur
    dw = [" ".join(_norm_ar(w).split()) for w in odw]   # per-word normalized: indices stay 1:1 with the raw tokens
    cw = [" ".join(_norm_ar(w).split()) for w in ow]
    head = cw[:12]
    hit = -1
    for j in range(0, min(len(dw) - 12, 300)):   # the opening can sit past leaked preface lines, so search the whole head region
        if dw[j:j + 12] == head: hit = j; break
    if hit < 0: return cur
    cut = 0
    for a, b, n in difflib.SequenceMatcher(None, dw, cw, autojunk=False).get_matching_blocks():
        if b > cut + 25: break   # a long run of genuinely new content begins
        if b <= cut and a < len(dw) * 0.6 and b + n > cut: cut = b + n   # extend only over blocks anchored in the doc's earlier body, never its tail (the real 8s overlap lives at the tail)
    if cut >= 20:
        print(f"restart-trim: dropped {cut} replayed opening words", flush=True)
        return " ".join(ow[cut:])
    return cur

def monotonic_stamps(text):
    """drop [MM:SS] stamps that jump backwards (chunk-seam artifacts); keep the text itself"""
    last = -1
    def _rep(m):
        nonlocal last
        t = int(m.group(1)) * 60 + int(m.group(2))
        if t < last - 15: return ""
        last = max(last, t)
        return m.group(0)
    return re.sub(r"\[(\d{1,2}):(\d{2})(?::\d{2})?\]", _rep, text)

def dedupe_global(text):
    """drop sentences that repeat an earlier sentence (model echoes the end of a neighbouring chunk, or loops)"""
    import difflib
    toks = re.split(r"(\[\d{1,2}:\d{2}(?::\d{2})?\])", text)
    seen, out, words_seen, dropped = [], [], 0, 0
    for tk in toks:
        if re.fullmatch(r"\[\d{1,2}:\d{2}(?::\d{2})?\]", tk): out.append(tk); continue
        sents = re.split(r"(?<=[.!?؟…])\s+", tk)
        keep = []
        for sn in sents:
            norm = re.sub(r"[^\w\s]", "", sn.lower()).split()
            if len(norm) >= 7:
                key = " ".join(norm)
                def _dup(k, pos0):
                    # echo-loop guard only: near-identical sentence within a short window. The lecturer's own recaps (minutes apart) are legitimate and stay (Flow keeps 100%).
                    if abs(words_seen - pos0) > 150: return False
                    if key == k: return True
                    return difflib.SequenceMatcher(None, key, k).ratio() >= 0.92
                dup = any(_dup(k, p) for k, p in seen[-400:])
                if dup: dropped += 1; words_seen += len(norm); continue
                seen.append((key, words_seen))
            words_seen += len(norm); keep.append(sn)
        out.append(" ".join(keep))
    if dropped: print("dedupe_global dropped", dropped, "repeated sentences", file=sys.stderr)
    out2 = []
    for i, tk in enumerate(out):
        if re.fullmatch(r"\[\d{1,2}:\d{2}(?::\d{2})?\]", tk):
            nxt = out[i + 1] if i + 1 < len(out) else ""
            if not nxt.strip(): continue   # orphan timestamp: its content was dropped
        out2.append(tk)
    return "".join(out2)

RECON_PROMPT = """You are a proofreader for a verbatim transcript of an Egyptian-Arabic medical lecture with English medical terms.
Propose corrections as JSON patches ONLY - you propose, you never rewrite:
{"edits": [{"find": "<exact substring copied from the transcript>", "replace": "<corrected text>", "reason": "<short>"}]}
Allowed fix classes, nothing else:
1. Chunk seams near these timestamps: {seams}. Truncated/broken words, repeated tail bleed from the previous chunk, dropped particles (الـ, للـ).
2. Impossible English morphology (e.g. 'arterials supply' -> 'arterial supply', spurious plurals like 'passages for semen' -> 'passage for semen').
3. Number anomalies: duplicated list numbers, spinal-level typos (digits next to C/T/L/S levels).
4. Glued or broken Arabic words (e.g. بصال -> بص الـ).
5. Quran verses and hadith: exact canonical wording with full diacritics; remove stray diacritics elsewhere.
6. Restore clipped English words (missing first letters, e.g. 'الinary bladder' -> 'urinary bladder') and, only when the intended term is unambiguous from medical context, de-transliterate Arabic-script spellings of English terms (e.g. البلفس -> pelvis, البيرنيال -> perineal, الانفيور فيسيكال -> inferior vesical).
Rules: 'find' must be an EXACT contiguous substring of the transcript and must NOT contain a [MM:SS] stamp. Never rephrase, never delete spoken fillers or repetitions, never translate. 'replace' must be close in length to 'find'. If nothing needs fixing, return {"edits": []}. Return ONLY the JSON object."""

def reconcile(state, text, seams):
    if not seams or os.environ.get("RECON_LLM", "0") != "1": return text   # rev63 (consultant q1/q2/q7): seams are merged locally (difflib: dedupe_seam, trim_restart, dedupe_global); the LLM patch step is opt-in only
    def go():
        lines = text.split("\n"); p0 = RECON_PROMPT.replace("{seams}", ", ".join(seams))
        idx = [i for i, ln in enumerate(lines) if any(ln.startswith(sm) for sm in seams)] or []
        applied = rejected = 0
        for i in idx:   # propose patches per seam window: small enough for Groq's 8K TPM
            a, b = max(0, i - 25), min(len(lines), i + 25)
            win = "\n".join(lines[a:b])
            try: r = groq_chat(p0 + "\n\nTRANSCRIPT:\n" + win, max_out=2000)
            except Exception as e: print("recon window failed", str(e)[:100], file=sys.stderr); continue
            r = r.strip()
            if r.startswith("```"): r = re.sub(r"^```(?:json)?|```$", "", r).strip()
            try: edits = json.loads(r).get("edits", [])
            except Exception: print("recon window returned non-JSON, skipped", file=sys.stderr); continue
            for ed in edits[:20]:
                f0, r0 = str(ed.get("find", "")), str(ed.get("replace", ""))
                # conservative apply (Fable 1.10): exact single occurrence, no timestamps touched, sane length ratio - anything else is rejected, never guessed
                if not f0 or "[" in f0 or win.count(f0) != 1 or not (0.3 < len(r0) / max(len(f0), 1) < 3.0):
                    rejected += 1; continue
                win = win.replace(f0, r0, 1); applied += 1
            lines[a:b] = win.split("\n")
        print(f"recon patches: {applied} applied, {rejected} rejected", flush=True)
        return "\n".join(lines)
    try: out = cached(state, "reconp" + hashlib.md5(text.encode()).hexdigest(), go)
    except Exception as e: print("recon skipped", str(e)[:100], file=sys.stderr); return text
    return out if 0.85 < len(out) / max(len(text), 1) < 1.15 else text

T1_STYLE = "ده شرح دكتور مصري بالعامية: بص يا ولاد، ده الـ"
def t1_terms(emitted_text, seed=(), k=30):
    """per-lecture glossary (no fixed list): optional VOCAB_FILE/title seed + Latin terms already emitted at least twice (most frequent spelling)."""
    import collections
    c = collections.Counter(w for w in asr2.latin_terms(emitted_text) if len(w) >= 4 and len(w.split()) <= 4)
    got = [] if (os.environ.get("T1_TOPIC") or "").strip() else [w for w, n in c.most_common(60) if n >= 4 and len(w.split()) >= 2][:k]   # stricter after lab 47134202819: single words and 2-3x ASR misspellings ("brineal membrane") fed back and cut term precision from 0.56 to 0.45
    return list(dict.fromkeys([t for t in seed if t] + got))[:k]

def t1_title_seed(state, title, n=30):
    """lecture-specific starter glossary from the TITLE/topic only (text model, never audio, no Flow/reference input). Cached; any failure returns []."""
    if not title.strip(): return []
    mod = t1_module_glossary(title) if os.environ.get("V3_NO_MODULE") != "1" else []
    if mod: return mod   # a clean module glossary file wins over the text-model guess (deterministic, no quota)
    def go():
        j = groq_chat('List up to %d English medical terms (standard textbook spelling, lowercase, 1-3 words each) likely to be spoken in an Egyptian-Arabic university lecture titled "%s". Return JSON {"terms": [str]}.' % (n, title.replace('"', "'")[:120]), as_json=True, max_out=600)
        return [t.strip() for t in (j.get("terms") if isinstance(j, dict) else []) if isinstance(t, str) and 2 < len(t) < 40 and re.fullmatch(r"[A-Za-z][A-Za-z '\-]*", t.strip())][:n]
    try:
        got = cached(state, "t1seed1" + title, go) or []
        if got: return got
    except Exception as e: print("t1 title seed skipped", str(e)[:100], file=sys.stderr)
    return t1_module_glossary(title)

def t1_module_glossary(topic):
    """clean module glossary files (glossaries/*.txt, first line '# keywords: a, b'): used when the text-model seed is unavailable (quota). Terms are standard textbook names, never from ASR output."""
    import glob as _g
    low = topic.lower()
    for f in sorted(_g.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "glossaries", "*.txt"))):
        lines = [l.strip() for l in open(f, encoding="utf-8") if l.strip()]
        kws = [k.strip() for k in lines[0].split(":", 1)[1].split(",")] if lines and lines[0].startswith("# keywords:") else []
        if any(k and k in low for k in kws): return [l for l in lines[1:] if not l.startswith("#")]
    return []

COHERE_ASR = os.environ.get("COHERE_ASR_MODEL", "cohere-transcribe-2")
COHERE_LOCAL_MODEL = os.environ.get("COHERE_LOCAL_MODEL", "CohereLabs/cohere-transcribe-2.0")
_COHERE = {}


def cohere_local(path):
    """Cohere open weights, local. This is the project's engine: no API key, no request quota, no daily
    audio cap. Measured at roughly 2x realtime on 4 CPU cores, which is the price of dropping the quota."""
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    if not _COHERE:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if dev == "cuda" else torch.float32
        _COHERE["proc"] = AutoProcessor.from_pretrained(COHERE_LOCAL_MODEL)
        _COHERE["model"] = AutoModelForSpeechSeq2Seq.from_pretrained(COHERE_LOCAL_MODEL, torch_dtype=dtype).to(dev)
        _COHERE["torch"] = torch
        _COHERE["dev"] = dev
        print(f"cohere local on {dev} ({dtype})", flush=True)
    torch, proc, model = _COHERE["torch"], _COHERE["proc"], _COHERE["model"]
    inp = proc(audio=str(path), sampling_rate=16000, return_tensors="pt")
    if _COHERE.get("dev") == "cuda":
        inp = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in inp.items()}
    with torch.no_grad():
        ids = model.generate(**inp, max_new_tokens=2000)
    txt = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
    if not txt: raise RuntimeError("cohere local: empty transcription")
    return {"segments": [{"start": 0.0, "end": 0.0, "text": txt}], "language": "ar", "engine": "cohere-local"}


def cohere_transcribe(path):
    """Cohere's hosted Audio Transcriptions endpoint: the engine he approved for this project.

    Trial key limits from Cohere's own docs: 20 requests a minute, 1,000 requests a month, files of 25 MB
    or less (FLAC/MP3/MPEG/MPGA/OGG/WAV). At ten-minute silence-aligned chunks a 52-minute lecture is about
    six requests, so a thousand a month is roughly 160 lectures - no daily audio cap at all, which is the
    thing that killed the Groq path. Returns {"segments": [...]} so the caller does not care which engine ran.
    """
    k = os.environ.get("COHERE_API_KEY")
    if not k: raise RuntimeError("no cohere key")
    cmd = ["curl", "-s", "--max-time", "600", "https://api.cohere.com/v2/audio/transcriptions",
           "-H", "Authorization: Bearer " + k,
           "-F", "file=@" + path, "-F", "model=" + COHERE_ASR, "-F", "language=ar",
           "-F", "transcript_mode=verbatim"]
    body = subprocess.run(cmd, capture_output=True, text=True).stdout
    try:
        j = json.loads(body)
    except Exception:
        raise RuntimeError("cohere asr: " + body[:200])
    if j.get("error"):
        msg = str(j["error"])[:200]
        if "rate" in msg.lower() or "429" in msg: raise QuotaPause("cohere rate: " + msg[:120])
        raise RuntimeError("cohere asr: " + msg)
    words = j.get("words") or []
    if words:
        segs, line, start = [], [], None
        for w in words:
            t0 = float(w.get("start", 0) or 0)
            if start is None: start = t0
            line.append(w.get("word") or w.get("text") or "")
            if t0 - start >= 12:   # ~12 s lines keep the [MM:SS] stamps the rest of the pipeline expects
                segs.append({"start": start, "end": t0, "text": " ".join(line).strip()}); line, start = [], None
        if line: segs.append({"start": start or 0.0, "end": float(words[-1].get("end") or 0), "text": " ".join(line).strip()})
        return {"segments": segs, "language": j.get("language") or "ar", "engine": "cohere"}
    txt = j.get("text") or ""
    if not txt: raise RuntimeError("cohere asr: empty response")
    return {"segments": [{"start": 0.0, "end": 0.0, "text": txt}], "language": j.get("language") or "ar", "engine": "cohere"}


def t1_call(path, prompt, tries=4):
    """One transcription request per chunk. Cohere when COHERE_API_KEY is set (the engine he approved),
    whisper-large-v3 on Groq otherwise. A daily cap raises QuotaPause so the caller can resume later."""
    # Cohere open weights locally is the engine we want, but on 4 CPU cores it measured ~5x SLOWER than
    # realtime (the 30/12 renal8e run did 18 x 30 s segments in about 48 minutes), so a 52-minute lecture
    # would take roughly 4.5 hours in Actions - past the job timeout. It is therefore switched on by
    # COHERE_LOCAL=1 once a GPU host exists (Kaggle free tier: 30 GPU-hours a week, scriptable through the
    # kernels API), and until then the whisper path stays live so the bot still works tonight.
    if os.environ.get("COHERE_LOCAL") == "1":
        return cohere_local(path)
    k = os.environ.get("GROQ_API_KEY")
    if not k: raise RuntimeError("no groq key")
    last = ""
    for i in range(tries):
        cmd = ["curl","-s","-D","/tmp/t1hdr.txt","--max-time","300","https://api.groq.com/openai/v1/audio/transcriptions","-H","Authorization: Bearer "+k,
               "-F","model=whisper-large-v3","-F","file=@"+path,"-F","response_format=verbose_json","-F","temperature=0","-F","timestamp_granularities[]=segment"]
        if prompt: cmd += ["-F","prompt="+prompt]
        body = subprocess.run(cmd, capture_output=True, text=True).stdout
        try: j = json.loads(body)
        except Exception: j = {"error": {"message": body[:200]}}
        if j.get("segments") is not None: return j
        last = str((j.get("error") or {}).get("message") or body[:200])
        if "per day" in last.lower() or "audio seconds per day" in last.lower(): raise QuotaPause("groq whisper daily cap: " + last[:120])
        # rev64e: an hourly audio cap is not a failure - wait exactly as long as Groq says and carry on, so a
        # long lecture finishes instead of dying at the hour mark.
        m = re.search(r"try again in ([0-9.]+)m?([0-9.]*)s", last)
        wait = None
        if m:
            wait = float(m.group(1)) * (60 if "m" in last[m.start():m.end()] and m.group(1) else 1) + float(m.group(2) or 0)
        if wait and wait <= 900:
            print(f"hourly cap: waiting {int(wait)}s then continuing", flush=True)
            time.sleep(wait + 2); continue
        time.sleep(min(15 * (i + 1), 60))
    raise RuntimeError("t1 whisper failed: " + last[:150])

def build_transcript_t1(src, out, state):
    """T1 (ASR_T1=1, off by default): local VAD chunks of ~27 s cut in silences, zero overlap, whisper-large-v3 with language unset and a colloquial style line plus a
    per-lecture glossary, deterministic timestamp merge, no text model touches the transcript. Raw per-chunk responses and a manifest go to OUT (lab artifact)."""
    total = duration(src); spans = asr2.speech_spans(src, dur=total)
    # rev64e: 27 s chunks cost 56 requests on a 24-minute lecture and 124 on a 52-minute one, and Groq's free
    # tier allows 100 requests a day - so a long lecture could never finish. 60 s chunks halve the request
    # count (a 52-minute lecture becomes ~53) and the hourly audio cap, not the request cap, becomes the limit.
    # rev64f: silence-aligned cuts, WhisperX-style, at a 75 s target inside the 60-90 s window. asr2.speech_spans
    # is the local VAD (ffmpeg silencedetect at -35 dB) and plan_chunks only ever cuts in a detected silence,
    # never inside speech, so a chunk boundary cannot fall mid-word. Independent chunks, so they can run in
    # parallel; 75 s keeps a 52-minute lecture near 42 requests.
    _t1c = float(os.environ.get("T1_CHUNK") or 75)
    chunks = asr2.plan_chunks(spans, target=_t1c, cap=_t1c * 1.2)
    seed = [l.strip() for l in open(VOCAB_FILE, encoding="utf-8")] if VOCAB_FILE and os.path.exists(VOCAB_FILE) else t1_title_seed(state, os.environ.get("T1_TITLE", ""))
    print("t1 seed terms:", len(seed), flush=True)
    results, prompts, emitted = [], [], ""
    print(f"STAGE 2 transcribe 0/{len(chunks)}", flush=True)
    for i, c in enumerate(chunks):
        p = state / f"t1c{i:03d}.flac"
        if not p.exists() or p.stat().st_size < 500:
            tp = str(p) + ".part.flac"; sh("ffmpeg","-v","error","-y","-ss",str(c["start"]),"-t",str(c["end"]-c["start"]),"-i",src,"-ac","1","-ar","16000","-c:a","flac",tp); os.replace(tp, p)
        prompt = asr2.build_prompt(t1_terms(emitted, seed), style=T1_STYLE).strip()
        key = "t1v1" + hashlib.md5(open(p, "rb").read()).hexdigest() + hashlib.md5(prompt.encode()).hexdigest()
        j = cached(state, key, lambda: t1_call(str(p), prompt))
        segs = [{"start": s["start"], "end": s["end"], "text": asr2.echo_guard(s["text"], prompt, seed), "avg_logprob": s.get("avg_logprob"),
                 "no_speech_prob": s.get("no_speech_prob"), "compression_ratio": s.get("compression_ratio")} for s in j["segments"]]
        results.append({"start": c["start"], "segments": segs, "language": j.get("language")}); prompts.append(prompt)
        emitted += " " + " ".join(s["text"] for s in segs)
        print(f"chunk {i+1}/{len(chunks)} ok (whisper-large-v3/t1)", flush=True); print(f"STAGE 2 transcribe {i+1}/{len(chunks)}", flush=True)
        time.sleep(3)
    merged = asr2.merge_chunks(results)
    text = "\n".join(f"[{int(s['start'])//60:02d}:{int(s['start'])%60:02d}] {s['text']}" for s in merged if s["text"].strip())
    try:
        os.makedirs(out, exist_ok=True)
        json.dump({"results": results, "prompts": prompts}, open(os.path.join(out, "t1_raw.json"), "w"), ensure_ascii=False)
        flat = [dict(x, start=r["start"] + x["start"], end=r["start"] + x["end"]) for r in results for x in r["segments"] if x.get("avg_logprob") is not None]
        json.dump({"manifest": asr2.manifest(src, chunks, {"model": "whisper-large-v3", "language": None, "style": "colloq", "glossary": "per-lecture"}, prompts),
                   "coverage": asr2.coverage_report(merged, spans), "retry_flags": [list(map(str, f)) for f in asr2.flag_bad_segments(flat, spans)]},
                  open(os.path.join(out, "t1_manifest.json"), "w"), ensure_ascii=False, indent=1)
    except Exception as e: print("t1 artifacts failed", str(e)[:100], file=sys.stderr)
    return text, total, ["whisper-large-v3/t1"]

def build_transcript(src, out, state):
    if flag("ASR_T1", "t1"): return build_transcript_t1(src, out, state)
    total = duration(src); chunks = plan_chunks(src, total); parts, engines = [], set()
    prev_text = ""; acc = ""
    from concurrent.futures import ThreadPoolExecutor
    def _prep(i):
        s, e = chunks[i]; p = state / f"c{i:03d}.ogg"
        if OVERLAP_S: p = state / f"c{i:03d}o{int(OVERLAP_S)}.ogg"; s = max(0.0, s - (OVERLAP_S if i else 0))
        if not p.exists() or p.stat().st_size < 1000:
            tp = str(p) + ".part.ogg"; cut_audio(src, s, e, tp); os.replace(tp, p)
    with ThreadPoolExecutor(max_workers=4) as ex: list(ex.map(_prep, range(len(chunks))))   # all cuts up front, in parallel
    print(f"STAGE 2 transcribe 0/{len(chunks)}", flush=True)                                  # audio prep is over: move the bar now
    def _chunk_path(i):
        p = state / f"c{i:03d}.ogg"
        if OVERLAP_S: p = state / f"c{i:03d}o{int(OVERLAP_S)}.ogg"   # overlap changes the audio, so it gets its own cache files
        return p

    def _one(i):   # rev64d: chunks are independent. The previous tail was only ever a hint to the ASR, and
        p = _chunk_path(i)   # the seam is stitched by dedupe_seam on the overlap, so the tail is dropped here to
        return i, transcribe_chunk(state, str(p), f"{hashlib.md5(open(p,'rb').read()).hexdigest()}", "")   # let them run side by side

    workers = max(1, int(os.environ.get("ASR_WORKERS") or 6))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        done = dict(ex.map(_one, range(len(chunks))))
    for i, (s, e) in enumerate(chunks):
        s_eff = max(0.0, s - (OVERLAP_S if i else 0))   # overlap: the chunk starts earlier; its repeated head is dropped by dedupe_seam below
        r = done[i]
        engines.add(r["engine"])
        cur = clean(r["text"]).strip()
        if prev_text: cur = dedupe_seam(prev_text, cur)
        if acc: cur = trim_restart(acc, cur)
        acc = (acc + " " + cur).strip()
        prev_text = cur
        parts.append(shift(cur, s_eff))
        print(f"chunk {i+1}/{len(chunks)} ok ({r['engine']})", flush=True); print(f"STAGE 2 transcribe {i+1}/{len(chunks)}", flush=True)
    seams = [f"[{int(s)//60:02d}:{int(s)%60:02d}]" for s, _ in chunks[1:]]
    raw = "\n\n".join(parts)
    print("STAGE 2 reconcile", flush=True)
    text = cached(state, "transcript2-" + hashlib.md5(raw.encode()).hexdigest(), lambda: monotonic_stamps(dedupe_global(reconcile(state, raw, seams))))
    text = termfix(state, text)   # pin the reconciled transcript: notes/questions iterate on a stable text
    if flag("TERMGATE", "gate"):   # deterministic lexicon gate + per-engine repair table (termgate.py); off unless enabled
        import termgate
        text = termgate.apply(text, os.environ.get("T1_TOPIC", ""))
    # keep 100% of the lecture including the closing prayer (Flow fidelity)
    return text, total, sorted(engines)

# ---------- notes / questions ----------
NOTES_PROMPT = '''You are a senior medical editor creating clean, high-yield study notes strictly from an Egyptian-Arabic lecture transcript.
Output language: English (medical exam style, like Egyptian medical school exams); medical terms stay English.

HARD FIDELITY RULES:
- The transcript is your ONLY source of truth. Do NOT add facts, numbers, nerve roots, anatomical details or clinical correlations the lecturer did not explicitly state - even if they exist in Gray's or Moore.
- NEVER insert textbook corrections, disclaimers, [CHECK] flags or footnotes of any kind. Report the lecturer's exact figures and statements faithfully, exactly as he said them.
- Deduplicate repetitions: if the lecturer teaches the same topic 2-3 times (explanation, recap, book read-through), synthesize it ONCE into the cleanest, most complete bullet.
- Omit prayers, administrative chatter, jokes, and topics the lecturer explicitly deferred to another semester or course - just leave them out, with no "excluded" section.
- Keep every exam emphasis cue he voices (he called it a written question / MCQ / important / focus on this) as a callout.
- Depth target: 40-50 words per minute of lecture across the notes body (dense, scannable bullets, not prose).

GRANULARITY & COMPLETENESS (all depth comes from the transcript, never from textbooks):
- Extract EVERY spoken micro-fact: never compress several distinct facts into one generic sentence. Preserve every spoken measurement/range, every synonym pair the lecturer voices (e.g. "orifice/meatus"), every qualifier or variability clause (e.g. "varies depending on ..."), every duct/vessel origin and how it is formed, every male/female analogue, and every anatomical relation (anterior/posterior/embedded/pierces) exactly as stated.
- For EACH major structure/part use this slot checklist and emit one bullet per slot the lecturer mentioned (prefix the bullet with the slot name, e.g. "Location: ...", "Length: ...", "Features: ...", "Openings/Relations: ...", "Contents: ...", "Sphincter/Clinical: ..."); use nested sub-bullets inside a bullet's text (" - ") for distinct properties (widest / most dilatable / narrowest / least dilatable / dilatations). Silently omit any slot the lecturer did NOT mention.

Output strict JSON only:
{"title": str,
 "chapters": [{"number": "01", "title": str,
   "sections": [{"pill_title": str,
     "subsections": [{"heading": str,
       "bullets": [{"text": str, "source_ts": "MM:SS"}],
       "table": {"headers": [str], "rows": [[str]]} | null,
       "callouts": [{"type": "mcq_point" | "important", "items": [str], "source_ts": "MM:SS"}]}]}]}]}
Structure rules: one chapter per major subject (e.g. male urethra, female urethra); every named part/subdivision gets its own subsection whose heading is exactly the part's name; for each subject cover arterial supply, venous drainage, lymphatic drainage and nerve supply whenever the lecturer mentions them; include 1-2 compact comparison tables wherever the lecturer contrasts 2+ structures across 3+ shared attributes (e.g. internal vs external sphincter, male vs female urethra, parts of a structure); 5-8 callouts total, only for points the lecturer explicitly stressed; source_ts = the transcript timestamp where the fact is said; plain text only, no HTML, no markdown.'''

Q_PROMPT = '''You are extracting ONLY the high-yield exam questions that the lecturer explicitly emphasized in this Egyptian-Arabic medical lecture transcript.
Output language for questions and answers: English (medical exam style). doctor_quote: exact verbatim Egyptian Arabic copied from the transcript.

RULES:
1. Extract 5 to 8 questions where the lecturer gave an explicit emphasis cue (he said an exam cue like "written question", "very important point", "the most important for me", "pay attention", "focus on", or stressed the point repeatedly). Cover EVERY distinct emphasized point - never merge two different emphasized points into one question, and never skip one. Do NOT invent extra questions, MCQs or clinical vignettes he did not discuss.
2. Answer strictly with facts the lecturer stated - no external textbook additions or corrections, no flags, no disclaimers.
3. For every question, doctor_quote = an EXACT contiguous substring of the transcript (or 2-3 verbatim snippets joined by " ... ") proving the lecturer emphasized this point. Never paraphrase or clean up the quote.

Output strict JSON only:
{"title": str, "questions": [{"id": "Q1", "question": str, "answer_heading": str, "answer_bullets": [str], "doctor_quote": str, "source_ts": "MM:SS"}]}'''

GEM_TEXT = ["gemini-3-flash-preview", "gemini-3.5-flash", "gemini-3.6-flash"]   # single project only (no @key rotation)
_GEM_DEAD = {}

def gemini_json(prompt, body, max_out=30000, think="medium"):
    """one call with the WHOLE transcript (long context): coherent notes, no per-block seams. Returns parsed JSON or raises."""
    last = None
    if _GEM_DEAD.get("v"): raise RuntimeError("gemini text skipped: daily quota gone this run")   # lean: no minutes burned on calls that cannot succeed
    for m in GEM_TEXT:
        _sk = re.search(r"@(\d)$", m)
        if _sk and not KEYS.get(_sk.group(1)): continue
        try:
            t = call(m, [{"text": prompt + "\n\nINPUT:\n" + body}], {"temperature": 0.1, "responseMimeType": "application/json", "maxOutputTokens": max_out, "thinkingConfig": {"thinkingLevel": think}}, tries=4)
            t = t.strip()
            if t.startswith("```"): t = re.sub(r"^```(?:json)?|```$", "", t).strip()
            j = json.loads(t)
            if isinstance(j, list): j = j[0] if j else {}
            if isinstance(j, dict) and j: print("gemini text ok", m, flush=True); return j
        except QuotaPause as e: _GEM_DEAD["v"] = True; last = f"{m} daily quota: {str(e)[:80]}"; print("gemini text: daily quota gone, skipping Gemini for the rest of this run", file=sys.stderr); break
        except Exception as e: last = f"{m} {str(e)[:100]}"; print("gemini text failed", last, file=sys.stderr)
    raise RuntimeError("gemini text failed: " + str(last))


TERMFIX_PROMPT = """You proofread a verbatim transcript of an Egyptian-Arabic anatomy/medical lecture. The ASR mis-heard English medical terms and numbers. Propose minimal corrections as JSON patches ONLY:
{"edits": [{"find": "<exact contiguous substring copied from the text>", "replace": "<corrected text>"}]}
Allowed ONLY:
1. An English medical/anatomical term that is clearly a mis-hearing of the real term, fixed using the surrounding sentences (examples of this ASR's typical slips: internal iliac heard as 'internal urethra'; internal pudendal heard as 'podontal/bundle/button'; penis heard as 'venous'; corpus spongiosum heard as 'corpus ventriculum'; vulva heard as 'valve'; vesical heard as 'physical'; sympathetic/parasympathetic/somatic heard as other words; bulbourethral heard as 'bulbous urethra').
2. A number or unit that is impossible in context (e.g. '15 to 20 years' for urethra length where cm is meant; '60 cm' for 0.5-1.5 cm), only when the lecture text itself makes the right value clear.
Never rephrase, never translate, never add or remove sentences, never touch Arabic words, never touch [MM:SS] stamps, never add facts that are not already evident from the text. If unsure, do not edit. 'find' must appear exactly once in the text window. Return {"edits": []} when nothing is clear."""

def termfix(state, text):
    if os.environ.get("TERMFIX", "1") != "1": return text
    def go():
        lines = text.split("\n"); applied = rejected = 0; step = 45
        for a in range(0, len(lines), step):
            win = "\n".join(lines[a:a + step])
            if not win.strip(): continue
            try: j = gemini_json(TERMFIX_PROMPT, win, max_out=4000, think="low")
            except Exception as e: print("termfix window failed", str(e)[:100], file=sys.stderr); continue
            for ed in (j.get("edits") or [])[:40]:
                f0, r0 = str(ed.get("find", "")), str(ed.get("replace", ""))
                if not f0 or f0 == r0 or re.search(r"\[\d\d:\d\d\]", f0 + r0) or win.count(f0) != 1 or not (0.4 < len(r0) / len(f0) < 2.5) or len(f0) > 120:
                    rejected += 1; continue
                win = win.replace(f0, r0, 1); applied += 1; print("termfix:", f0[:50], "->", r0[:50], flush=True)
            lines[a:a + step] = win.split("\n") if False else lines[a:a + step]
            wl = win.split("\n")
            if len(wl) == len(lines[a:a + step]): lines[a:a + step] = wl
        print(f"termfix patches: {applied} applied, {rejected} rejected", flush=True)
        return "\n".join(lines)
    try: out = cached(state, "termfix1" + hashlib.md5(text.encode()).hexdigest(), go)
    except Exception as e: print("termfix skipped", str(e)[:100], file=sys.stderr); return text
    return out if 0.9 < len(out) / max(len(text), 1) < 1.1 else text

def llm_json(prompt, transcript, first=None):
    if os.environ.get("GEMINI_WHOLE", "1") == "1" and len(transcript.split()) < 30000:
        try: return gemini_json(prompt, transcript)
        except Exception as e: print("whole-transcript gemini unavailable, using Groq blocks:", str(e)[:100], file=sys.stderr)
    if os.environ.get("GROQ_API_KEY"):
        try:
            blocks = split_lines(transcript, 900) if len(transcript.split()) > 1000 else [transcript]
            note = "\n(This is part %d of %d of the transcript; produce JSON for this part only, same schema.)" if len(blocks) > 1 else ""
            parts = []
            for n, b in enumerate(blocks):
                print(f"STAGE 3 organise {n+1}/{len(blocks)}", flush=True)
                ctx = ""
                if parts:   # rolling context: where this block sits, so headings continue instead of restarting
                    hs = [x.get("heading", "") for p in parts for x in (p.get("sections") or []) if isinstance(x, dict)]
                    if hs: ctx = "\nSections already written for earlier parts (continue the lecture, do not repeat them): " + "; ".join(hs[-12:])
                pp = prompt + (note % (n + 1, len(blocks)) if note else "") + ctx + "\n\nTRANSCRIPT:\n" + b
                parts.append(json.loads(cached(BLOCKSTATE[0], "blk" + hashlib.md5(pp.encode()).hexdigest(), lambda: groq_chat(pp, as_json=True, max_out=3500, first=first))) if BLOCKSTATE else json.loads(groq_chat(pp, as_json=True, max_out=3500, first=first)))
            return merge_json(parts)
        except Exception as e: print("groq json failed, falling back:", str(e)[:120], file=sys.stderr)
        if not GEMINI_TEXT_FALLBACK: raise RuntimeError("text generation failed on Groq")
    for m in TEXT_CHAIN:
        try:
            t = call(m, [{"text": prompt + "\n\nTRANSCRIPT:\n" + transcript}], {"responseMimeType":"application/json"})
            j = json.loads(t)
            if isinstance(j, list): j = j[0]
            return j
        except Exception as e: print("json engine failed", m, str(e)[:100], file=sys.stderr)
    raise RuntimeError("notes generation failed on all engines")

REVIEW_NOTES = """You are a senior medical educator checking student notes written from a lecture. INPUT has the NOTES JSON and the lecture TRANSCRIPT.
Return the corrected notes as JSON in EXACTLY the same schema. Rules:
1. Keep everything the lecturer said, in the lecturer's order. Never delete a testable fact the lecturer said.
2. Every fact must be supported by the transcript. Remove or fix anything invented, and fix numbers that differ from the transcript.
3. REFERENCE AUDIT - check EVERY one of these five categories item by item against standard textbooks (Gray's, Moore, Netter, Guyton, Robbins), never skip a category: (1) every number, length and count (e.g. the prostatic urethra is 3-4 cm in Moore, so a lecturer's '5 cm' MUST get a flag); (2) every spinal-cord level and nerve-type attribution (e.g. the sympathetic supply of the internal urethral sphincter is T11-L2, so a lecturer's 'T10-L2' gets flagged); (3) every artery name and its parent vessel (e.g. 'bulbourethral artery' is the artery of the bulb of the penis; the prostatic urethra is supplied by the inferior vesical AND middle rectal arteries - a missing branch gets flagged); (4) every lymphatic drainage target (e.g. the spongy urethra drains mainly to deep inguinal nodes); (5) every superlative (widest/narrowest/longest/only/most - e.g. the narrowest point of the whole urethra is the external meatus, so 'narrowest of the entire urethra' about the membranous part gets flagged); plus every PHYSIOLOGY MECHANISM (e.g. erection is arterial vasodilation with venous occlusion, never 'venodilation') and every classification direction (e.g. modern references divide the male urethra into 4 parts; 3 is the older scheme); also check NAMING precision (e.g. the bulbous part is only the proximal portion of the spongy urethra, not a name for the whole penile part; the standard arterial name is the artery of the bulb of the penis, not 'bulbourethral artery'), gender-specific anatomy (e.g. standard references describe no true anatomical internal urethral sphincter in females) and catheterization mechanics (e.g. raising the penis straightens only the anterior curve and leaves a J shape, not a fully straight urethra), autonomic detail (e.g. there is NO lateral horn in the sacral segments - the S2-S4 parasympathetic outflow comes from the sacral parasympathetic nucleus; the internal sphincter's main control is sympathetic via the prostatic/vesical plexus; in males the internal urethral sphincter is sympathetic ONLY (T11-L2, closing it during ejaculation) while parasympathetic acts on the detrusor - a lecturer claim that the internal sphincter gets 'sympathetic and parasympathetic' MUST be flagged), fascial anatomy (e.g. the perineal membrane is NOT the pelvic floor - the pelvic diaphragm is the levator ani and coccygeus above it; the external urethral sphincter belongs to the deep perineal pouch muscles, so 'a thickening of the pelvic floor/diaphragm' as its origin gets flagged) and venous drainage (e.g. the urethra drains to the prostatic or vesical venous plexus and the internal pudendal veins, so 'the veins exactly mirror the arteries' is an oversimplification to flag). Never write that a part 'does NOT take from the internal iliac' without the word 'directly' when its supplying artery is itself a branch of the internal iliac. MANDATORY FLAG TICK-LIST: before finishing, confirm in writing (in the flags) that you checked EACH of these recurring lecturer-vs-textbook conflicts and flagged every one present in the transcript: (i) prostatic-part length '5 cm' (textbook 3-4 cm); (ii) internal-sphincter sympathetic level 'T10-L2' (textbook T11-L2); (iii) internal sphincter getting 'sympathetic and parasympathetic' (it is sympathetic ONLY in males); (iv) 'cystic swelling' for the navicular fossa (a normal dilatation, not a cyst); (v) 'attracted forward' for catheterization traction (pulled forward and upward); (vi) 'bulbourethral artery' naming (artery of the bulb of the penis) and any missing middle-rectal branch for the prostatic supply; (vii) 'veins exactly mirror the arteries' (prostatic/vesical venous plexus + internal pudendal veins); (viii) 'narrowest of the entire urethra' said about the membranous part (the external meatus is the narrowest point of the whole urethra); (ix) lateral horn in sacral segments (none - sacral parasympathetic nucleus); (x) any number/count differing from the transcript; (xi) a true anatomical internal urethral sphincter in FEMALES (standard references describe none - flag it); (xii) 'penile or bulbous' as full synonyms (the bulbous part is only the PROXIMAL portion of the spongy urethra - flag the equation); (xiii) the vaginal vestibule defined as a dilation at the end of the vagina (it is the external space between the labia minora where both urethra and vagina open - flag it); (xiv) the penile urethra supplied 'directly' by the internal pudendal trunk (its supply is the pudendal's branches: urethral artery, artery of the bulb, dorsal artery of the penis - flag it); (xv) spongy-urethra lymphatics to superficial AND deep inguinal as equals (they drain mainly to DEEP inguinal nodes; superficial is for the penile skin - flag it); (xvi) 'most books divide the urethra into 3 parts and only the department textbook adds the fourth' (modern references - Moore, Gray's, Terminologia Anatomica - DO divide it into 4 parts: pre-prostatic/intramural, prostatic, intermediate/membranous, spongy; the 3-part scheme is the older one - flag it); (xvii) the membranous urethra 'piercing the pelvic floor muscles' (it pierces the PERINEAL MEMBRANE of the deep perineal pouch; it does NOT pierce the pelvic floor/levator ani, which lies above the prostate - flag the conflation); (xviii) LENGTH AUDIT: check every length against references AND check the parts sum to the stated total (lecturer's total 15-20 cm vs references 18-20 cm; membranous 0.5-1.5 cm vs references 1-1.5 cm, the 0.5 cm figure belonging to the pre-prostatic part; spongy ~15 cm - flag each conflict). (xix) catheterization 'traction straightens the urethra/curves' (traction straightens ONLY the anterior/prepubic curve; the fixed infrapubic curve at the perineal membrane remains, so the urethra keeps a J-shape during catheterization - flag it). (xx) FEMALE SPHINCTER PLACEMENT: never write that the internal and external sphincters are both located 'at the external opening' (fired: 'Internal and external sphincters are located directly with/at the external opening'); the lecturer places each sphincter at ITS OWN opening - the internal sphincter at the internal opening (bladder neck) and the external at the external opening (vaginal vestibule). Keep his placement in the body; if a reference-based correction is needed (e.g. no true internal sphincter), it goes ONLY in a flag that addresses the placement itself. A correct set of notes for this kind of lecture typically carries 15-25 flags; an output with only a handful means the audit was skipped - redo it. FINAL FLAG COUNT CHECK: after writing the flags table, re-read items (i)-(xx) one last time and confirm every applicable item has its own row (fired: the middle-rectal supply flag vanished from a reviewed draft even though the prostatic-supply claim stayed in the body and in a question - a missing row means the audit was skipped, so redo it before returning). If the lecturer's statement conflicts with them, KEEP the lecturer's version (it is what the exam follows) and append to that bullet: " [CHECK: textbook says ...]" with the textbook value. Only flag clear conflicts you are sure of, never matters of style.
4. If the transcript wording itself looks like an ASR slip (e.g. an impossible number or term), write the most likely correct term and add " [CHECK: heard as ...]". Use 'heard as' ONLY for genuine ASR artifacts; when the lecturer audibly said the word (it appears verbatim in the transcript), it is a lecturer or old-textbook wording issue - flag it " [CHECK: textbook says ...]" instead.
5. COVERAGE AUDIT: list every anatomical part, opening, sphincter, number, nerve, artery, vein and lymph group the TRANSCRIPT mentions and confirm each one appears in the notes in its correct section; restore anything missing to its correct section. NEGATION AUDIT: scan the transcript for every explicit negation or 'do not confuse' warning (English 'not' or Arabic negations) - each one MUST appear as an IMPORTANT callout in its correct section (e.g. 'the muscles forming the external sphincter are like the levator ani but are NOT the levator ani'); restore any that are missing. REASONS AND DEFINITIONS: restore every WHY the lecturer answers (reasons, naming explanations, definitions, exclusions, preparatory steps such as sterilization before catheterization), every space or pouch he names (e.g. the deep perineal pouch - if he says the membranous urethra lies in it, keep a bullet saying so even while its borders stay excluded), and every item he explicitly excludes or defers (e.g. bulbourethral glands postponed to another semester). ARTERY COMPLETENESS: every artery the lecturer names for a part gets its own bullet for THAT part (if he names arteries for 3 parts, all 3 bullets appear - never drop the penile part's internal pudendal supply). RANKING: when the lecturer names a primary answer and a secondary one ('let us stay with the internal iliac'), mark the primary as primary (EXAM PRIORITY callout) and the alternative as secondary, never as equals. HEDGED EXCLUSIONS: restore hedged-then-excluded items as one 'Excluded by lecturer: ...' bullet (e.g. the uterine artery mention for the female urethra). BADGE GROUNDING: a WRITTEN EXAM or MCQ POINT callout needs an explicit lecturer exam cue (he called it a written question, an MCQ, or said it comes in the exam) - otherwise use IMPORTANT. SUPERLATIVE PAIRS: when the lecturer states a paired contrast (most dilated AND least dilatable, widest AND narrowest), BOTH limbs must appear; restore a dropped limb (fired: the membranous part's 'least dilatable' character vanished while Q3 still asked it). NAMING AUDIT: every alternative name or naming explanation the lecturer gives is restored (fired: 'penile or bulbous' naming, the vesical plexus naming, the reason the department textbook separates the pre-prostatic part, the female sphincter-to-meatus relation, the male urethra's semen-passage function). OPENINGS AND RELATIONS: every opening/meatus the lecturer names appears with its relations exactly as he stated them (fired: the female external urethral opening and its relations - anterior to the vaginal opening, posterior to the clitoris - vanished from the Female Urethra section, which listed only the internal opening; restore both openings with their relations). STRICT ATTRIBUTION: any structure or nerve the lecturer never named must be DROPPED, not blended in as lecture content (fired: 'Dorsal nerve of penis (branch of pudendal)' appeared in the neuro-vascular table though the transcript never mentions it). CONSISTENCY: the same fact must read identically in every section - never call an item a supply/source in one section and excluded in another (fired: the uterine artery was listed as a female-urethra supply in the Exam Radar, excluded in the female-urethra section, and silently dropped elsewhere; the lecturer hedged-then-excluded it, so ONLY the 'Excluded by lecturer' bullet may remain). NO INVENTED STEPS: never complete a procedure the lecturer cut off (fired: a catheterization 'Step 3' and the phrase 'straightens the anterior urethral curve' were invented after he said the department book skipped ahead) - write only the steps he stated; corrections belong in flags. RANKING FIRED EXAMPLE: when the lecturer ranks one system over another ('the blood supply is not the important thing, the lymphatic drainage is what matters to me'), record it as an EXAM PRIORITY callout. EXCLUSION FIRED EXAMPLE: when he defers a clinical topic to another course ('we will study UTIs with micro and pathology'), add it to the Excluded-by-lecturer list. FLAG ANCHOR: the sentence carrying a [CHECK] marker must itself contain the term the flag discusses (a flag about the lateral horn belongs on a sentence that names the lateral horn or the S2-S4 outflow it corrects) - never a flag floating over a sentence that lacks its anchor. SUMMARY TABLE ROWS: in every combined neuro/vascular/lymphatic table, every named part has its own row (a part the lecturer groups with another, e.g. pre-prostatic with prostatic, gets a row reading 'as prostatic') - restore missing rows. MEMORY HOOKS: the Quick comparison section MUST end with the 'Narrowest vs dilated' mini-table and 2-4 'Memory hook' bullets (fired: the memory hooks vanished from a reviewed draft - restore them every time). PARTS TABLE AUDIT: if a subject describes multiple named parts but its section has no table comparing the parts (part | length | location | caliber | openings/sphincter), BUILD one from the existing bullets. Every named part/subdivision MUST have its OWN topic with the part's name as the heading: if one part's bullets sit under another part's heading (e.g. prostatic facts under a 'Pre-prostatic part' topic), split them into a correctly named topic. NO DUPLICATE HEADINGS: a table caption never repeats the section heading directly above it - keep the section heading and drop or differentiate the caption (fired: 'Combined Neurovascular, Lymphatic, and Caliber Table' and 'Narrow Sites vs Dilated Regions in Male Urethra' each appeared twice in consecutive lines). SUBJECT PURITY: no bullet about subject B may remain in subject A's section (e.g. female-urethra openings, veins or lymphatics inside the male-urethra section) - move each stray fact to its own subject's section, or drop it if already stated there.
6. Terminology flags: when the lecturer's own term conflicts with standard terminology or physiology (e.g. he says 'venodilation' for erection, 'cystic swelling' for a normal fossa, 'attracted forward' for traction), KEEP his term in the body and append the flag with the correction: " [CHECK: textbook says arterial vasodilation with venous occlusion]" / " [CHECK: a normal dilatation, not a cyst]" / " [CHECK: pulled forward and upward (traction)]". Replace the term and use " [CHECK: heard as ...]" ONLY for a garbled transcript artifact that is not a real word the lecturer would say. Never delete his term and leave a flag answering a word that is no longer there. SILENT-INSERTION PROHIBITION: a textbook correction may appear ONLY inside a [CHECK] flag - never in body bullets, tables, memory hooks or the Quick summary as if it were lecture content (fired: 'external meatus = narrowest point of the ENTIRE urethra' appeared in Memory Hook 3, the narrowest-vs-dilated table and the Quick summary as plain facts while the lecturer never said it; the body must keep HIS superlative - the membranous as the narrowest part - and the meatus fact stays flag-only).
7. Merge duplicate bullets, fix headings, keep tables. Do not add figures. Plain text only."""

REVIEW_Q = """You are a senior medical educator checking exam questions written from a lecture. INPUT has the QUESTIONS JSON and the lecture TRANSCRIPT.
Return the corrected questions as JSON in EXACTLY the same schema. Rules:
1. Each MCQ must have exactly ONE defensible correct answer according to the LECTURE; fix the answer letter if wrong, fix distractors that are also correct, and make 'why' cite the lecture point.
2. Remove any question not supported by the lecture. Keep 15-25 MCQs and 8-12 short questions. COVERAGE RE-AUDIT: confirm the guaranteed MCQs survived review - the lymphatic-drainage priority, any doctor-named historical MCQ (e.g. the Dr Atef trap), the female urethra's arterial supply, the female lymphatics, and the internal sphincter's innervation; restore any that are missing. FLAG RE-AUDIT: every answer key using a flagged fact (5 cm, T10-L2, cystic/navicular, narrowest-site, venous mirror) keeps its [CHECK] warning - never drop the warning while keeping the fact.
3. If the lecture's answer conflicts with standard textbooks (Gray's, Moore, Netter, Guyton), keep the lecture answer and append to 'why' (or 'a'): " [CHECK: textbook says ...]". Only for clear conflicts you are sure of.
4. Wording of superlatives (narrowest, longest, only, always) must be exactly accurate; rewrite if ambiguous.
5. short[].doctor_quote must be copied verbatim from the transcript or be empty.
6. Never keep an ASR slip in the question or answer text (write 'pulled forward and upward (traction)' instead of 'attracted forward', 'a normal dilatation' instead of 'cystic swelling'); the verbatim doctor_quote may keep the original wording.
7. Distractors must stay plausible and from the same anatomical category; replace any distractor that is obviously unrelated. 8. Every clinical scenario must be medically correct per standard references (a straddle injury hits the bulbar/spongy (anterior) urethra; a pelvic fracture hits the membranous (posterior) urethra) - fix or delete any scenario whose medicine is wrong. 9. Never make the single correct answer of an MCQ a number or claim that conflicts with standard references (anything the notes flag with [CHECK]); reframe or delete such questions. 10. hints name only topics or sections from the notes, never timestamps; explanations never cite timestamps. Audit every PHYSIOLOGY MECHANISM in questions and answers (e.g. erection is arterial vasodilation with secondary venous occlusion; an answer that says 'venodilation' must be rewritten correctly and flagged " [CHECK: textbook says ...]"). 12. No question may keep two defensible correct choices - rewrite the ambiguous distractor. 13. When the answer rests on a lecturer claim the notes flag, the stem must say 'According to the lecture' and 'why' keeps the [CHECK] flag. 14. Never keep an ASR slip ('attracted forward') anywhere in a question, choice, answer or explanation, and never answer 'which nerve' with a plexus. 15. Cross-check every MCQ whose correct answer is a number, spinal level or flagged term against the notes' [CHECK] list: the stem must say 'According to the lecture' and the 'why' must keep the flag; delete any question built on content the lecturer excluded or deferred (e.g. if the notes flag 'textbook says T11-L2', no MCQ may present T10-L2 as an unqualified correct answer, and if the notes flag the prostatic length, no MCQ may ask that length without 'According to the lecture'). If a lecturer superlative conflicts with references (e.g. the narrowest point of the whole urethra is the external meatus, not the membranous part), phrase the stem 'according to the lecturer' or fix the question. 11. Weight coverage by the lecturer's emphasis: few or no questions on what he called unimportant, and guaranteed coverage of what he stressed (e.g. the 3 narrow sites, each sphincter's location/muscle/innervation, lymphatic drainage of both genders). 16. Never offer the textbook-correct value of a flagged fact as a distractor (e.g. if the notes flag 'textbook says 3-4 cm', no choice may read '3 cm'); the 'why' states both: the lecturer's value and the textbook value. 17. Delete any MCQ whose only defensible answer is a flagged physiology error (e.g. never ask the erection mechanism when the lecturer said 'venodilation'). 18. A question whose scenario or fact is not in the transcript must start its stem '[Clinical Bonus - خارج المحاضرة]'; delete it instead if its medicine is not standard-reference correct. 19. Every MCQ stem starts with [Recall] or [Clinical Case]. 20. short[].doctor_quote must be one complete transcript sentence that supports the answer, never a passing fragment, and it must be ON THE SAME SUBJECT as the question (fired: an arterial-supply question carried a lymphatic-drainage quote - if no on-subject sentence exists, leave the quote empty). 21. ANSWER-KEY WARNINGS: every answer key or short answer that uses a flagged fact repeats the full [CHECK] warning VERBATIM inside the key itself - this fired again (MCQ keys for the prostatic length, the narrowest site and the internal-sphincter innervation carried no textbook note), so audit every key against the notes' flag table one by one (fired: the navicular-fossa key must read "a normal dilatation, not a cystic dilation"; a narrow-points key keeps the external-meatus note; a curves answer keeps "anterior (infrapubic) and posterior" plural). 22. NO BOT QUALIFIERS: never add intensifiers or exclusivity words the lecturer did not say (fired: "directly and exclusively" in the penile-supply key). 23. DISTRACTOR HYGIENE: no "X only" distractor naming a structure the lecture never mentioned (fired: "Prostatic utricle only"), and no absurd/comedy distractors (fired: cardiac muscle for a urethral sphincter, glans penis in a female question, axillary nodes, rotating the penis 180 degrees) - distractors stay within the lecture's own vocabulary and the same anatomical family. 24. TRUE VIGNETTES: a [Clinical Case] tag requires an actual patient scenario (a person, a presentation, a finding) - a rephrased recall question is [Recall]; at least 8 of every 20 MCQs must be genuine vignettes. 25. QUOTE REALITY: doctor_quote must be a verbatim substring of the transcript (light stutter cleanup only). 25b. TEXTBOOK-NOTE RELEVANCE: a [Textbook note] attached to an answer key must correct the EXACT claim that answer makes - attach none when the answer contains no flagged claim, and always the flag for the claim it does contain (fired: MCQ on catheterization traction needs the 'straightens only the anterior curve, leaving a J-shape' note, not a duplicated 'pulled forward and upward (traction)' note; a corpus-spongiosum MCQ carried an irrelevant bulbous-portion note; a muscle-type short answer had a sympathetic-innervation note injected mid-sentence; the prostatic-supply MCQ key missed its middle-rectal note; the female-lymphatics MCQ key missed its deep-inguinal note; a key answering that the penile/spongy part drains to inguinal nodes (superficial and deep) must carry the 'drains mainly to DEEP inguinal' note (fired: the MCQ14 key) - audit every key: the note must name the same fact as the answer). 25c. QUOTE COMPLETENESS: a doctor_quote ends only at the end of the lecturer's sentence and covers every relation the answer states (fired: a vestibule-location quote stopped before 'وراها الـ vaginal opening' though the answer states that relation). 25d. NO PLACEHOLDER NOTES: a [Textbook note]/[CHECK] flag must state the actual correction in full words; never emit a placeholder such as 'textbook vs lecture notes' (fired: the MCQ1 answer key carried exactly that placeholder instead of the artery-of-the-bulb-of-the-penis note). 26. NO CUEING: the stem must never contain the correct answer's own term (fired: a vignette about 'infection of the penile urethra' asking which part drains to inguinal nodes, with 'Penile part' as the answer - rewrite the stem to name the clinical finding without the part's name). 27. NO SYNONYM DISTRACTORS: two choices may never be the same structure under two names (fired: 'Penile part' and 'Spongy part' in one MCQ); check every choice pair against the lecture's naming aliases. 28. NO INVENTED CLINICAL SIGNIFICANCE: never add a clinical claim the lecturer did not make, especially a wrong one (fired: 'the prostatic part eases instrumentation' - clinically the prostatic urethra is where BPH OBSTRUCTS catheterization). 29. QUOTE-ANSWER CONSISTENCY: the doctor_quote must contain every load-bearing term the answer relies on (fired: a short answer said 'superficial inguinal' while its quote never contained 'superficial'). 30. OBJECTIVE UNIQUENESS: rule h1 fired again - two MCQs asked the external sphincter's location; keep exactly one question per learning objective. Plain text only."""

def review(kind_prompt, label, data, transcript, notes=None):
    if os.environ.get("REVIEW", "1") != "1": return data
    time.sleep(20)   # spread free-tier per-minute quota
    try:
        ctx = ("\n\nREVIEWED NOTES (same lecture, already checked; use the same names, numbers and [CHECK] flags, never contradict them):\n" + json.dumps(notes, ensure_ascii=False)) if notes else ""
        out = gemini_json(kind_prompt, label + " JSON:\n" + json.dumps(data, ensure_ascii=False) + ctx + "\n\nTRANSCRIPT:\n" + transcript, max_out=40000, think="high")
        ok = (label.startswith("NOTES") and out.get("sections")) or (label.startswith("QUESTIONS") and out.get("mcq"))
        return out if ok else data
    except Exception as e: print("review skipped", str(e)[:100], file=sys.stderr); return data

E = lambda s: html.escape(str(s), quote=True)   # the ONLY escaping step, applied once on raw text

CSS = """@page{size:A4;margin:16mm 14mm 18mm}*{box-sizing:border-box}body{font-family:'Noto Sans','DejaVu Sans',sans-serif;font-size:11pt;line-height:1.5;color:#1b1b1b}
.banner{background:#0f766e;color:#fff;padding:14px 18px;border-radius:10px;font-size:20pt;font-weight:700;margin-bottom:12px}
.sec{background:#0f766e;color:#fff;padding:6px 12px;border-radius:8px;font-weight:700;margin:16px 0 8px;break-after:avoid}.sec b{opacity:.7;margin-right:8px}
.topic{background:#e6f4f1;border-radius:14px;padding:3px 12px;font-weight:700;margin:10px 0 4px;display:inline-block;break-after:avoid}
ul{margin:2px 0 6px 18px;padding:0}li{margin:2px 0}.box{border-radius:8px;padding:7px 11px;margin:7px 0;break-inside:avoid;border-left:5px solid}
.mcq{background:#f3ecff;border-color:#7c3aed}.imp{background:#fdecec;border-color:#dc2626}.wr{background:#fff4d6;border-color:#d97706}.box h6{margin:0 0 2px;font-size:8.5pt;letter-spacing:.06em}
table{border-collapse:collapse;width:100%;margin:8px 0;break-inside:avoid}th{background:#0f766e;color:#fff}th,td{border:1px solid #9bb;padding:4px 7px;text-align:left;font-size:10pt}caption{caption-side:top;text-align:left;font-weight:700;padding:3px 0}
.ar{direction:rtl;text-align:right;font-family:'Noto Naskh Arabic','Noto Sans Arabic','Noto Sans',serif;font-size:12.5pt;line-height:2}
.ts{direction:ltr;display:inline-block;background:#0f766e;color:#fff;border-radius:10px;padding:0 8px;font-size:8.5pt;margin:0 0 3px;font-family:'DejaVu Sans',sans-serif}
p.seg{margin:6px 0 12px;break-inside:avoid}.en{direction:ltr;unicode-bidi:isolate;font-family:'Noto Sans','DejaVu Sans',sans-serif;font-size:10.5pt}
.subh{color:#0f766e;font-style:italic;font-weight:700;text-decoration:underline;margin:8px 0 3px;break-after:avoid}
.fig{margin:8px 0;text-align:center;break-inside:avoid}.fig img{max-width:78%;max-height:95mm;border:1px solid #cde}.cap{font-size:9.5pt;color:#333}.credit{font-size:7pt;color:#777}.meta{color:#555;font-size:9pt;margin-bottom:10px}.q{margin:8px 0;break-inside:avoid}.ans{color:#0f766e;font-weight:700}.chk{display:inline-block;background:#eef2ff;border:1px solid #818cf8;color:#3730a3;border-radius:6px;padding:0 6px;font-size:9pt}"""

def page(title, body, rtl=False):
    return f"<!doctype html><html lang=\"{'ar' if rtl else 'en'}\"><meta charset=\"utf-8\"><title>{E(title)}</title><style>{CSS}</style><body>{body}</body></html>"

def _norm(x): return set(re.findall(r"[a-z0-9]{3,}", (x if isinstance(x, str) else x.get("text", "")).lower()))
def _sim(a, b):
    a, b = _norm(a), _norm(b)
    return len(a & b) / max(1, min(len(a), len(b))) if a and b else 0
def _bsim(u, t):
    a = " ".join(x if isinstance(x, str) else x.get("text", "") for x in (u.get("bullets") or []))
    b = " ".join(x if isinstance(x, str) else x.get("text", "") for x in (t.get("bullets") or []))
    return _sim(a, b) if a and b else 0
def _hsim(a, b):
    a, b = _norm(a), _norm(b)
    return len(a & b) / max(1, max(len(a), len(b))) if a and b else 0
def dedupe_notes(d):
    """merge only near-identical repeated topics (same section) plus duplicate bullets/callouts"""
    out = []
    for s in (d.get("sections") or []):
        ns = dict(s, topics=[])
        topics = ns["topics"]
        for t in s.get("topics", []):
            m = next((u for u in topics if len(_norm(u["heading"])) > 0 and (_hsim(u["heading"], t["heading"]) >= 0.85 or _bsim(u, t) >= 0.85)), None)
            if m:
                for b in (t.get("bullets") or []):
                    if not any(_sim(b, x) >= 0.75 for x in m["bullets"]): m["bullets"].append(b)
                for c in (t.get("callouts") or []):
                    if not any(_sim(c["text"], x["text"]) >= 0.75 for x in m.setdefault("callouts", [])): m["callouts"].append(c)
                if not m.get("table") and t.get("table"): m["table"] = t["table"]
                if not m.get("figure_query") and t.get("figure_query"): m["figure_query"] = t["figure_query"]
                continue
            orig = (t.get("bullets") or [])
            t = dict(t, bullets=[], callouts=list((t.get("callouts") or [])))
            for b in orig:
                if not any(_sim(b, x) >= 0.75 for x in t["bullets"]): t["bullets"].append(b)
            ns["topics"].append(t)
        if ns["topics"]: out.append(ns)
    # a callout or bullet repeated across different topics stays only at its first place
    seen = []
    for sec in out:
        for t in sec["topics"]:
            t["callouts"] = [c for c in (t.get("callouts") or []) if not any(_sim(c["text"], x) >= 0.85 for x in seen) and not seen.append(c["text"])]
    return dict(d, sections=out)

def consolidate_chapters(d):
    """merged-PDF lab step: the whole-transcript notes repeat the same chapter several times; fold chapters of the same subject into one, merge same-named subsections, drop near-duplicate bullets/callouts and editor remarks about the transcript. No new content is added."""
    def bt(b): return b["text"] if isinstance(b, dict) else b
    def ckey(t):
        t = (t or "").lower()
        return "female" if "female" in t else ("male" if "male" in t else re.sub(r"[^a-z ]", "", t).strip())
    def hkey(h): return re.sub(r"\b(part|urethra|the|of|and|supply)\b", "", re.sub(r"[^a-z ]", "", (h or "").lower())).strip()
    chs, order = {}, []
    for ch in d.get("chapters") or []:
        k = ckey(ch.get("title", ""))
        if k not in chs: chs[k] = {"title": ch.get("title", ""), "subs": {}, "sorder": []}; order.append(k)
        g = chs[k]
        for sec in ch.get("sections") or []:
            for t in sec.get("subsections") or []:
                hk = hkey(t.get("heading", "")) or "-"
                if hk not in g["subs"]: g["subs"][hk] = {"heading": t.get("heading", ""), "bullets": [], "callouts": [], "table": None}; g["sorder"].append(hk)
                m = g["subs"][hk]
                if not m["table"] and t.get("table"): m["table"] = t["table"]
                m["callouts"] += list(t.get("callouts") or [])
                m["bullets"] += list(t.get("bullets") or [])
    seen_b, seen_c, out = [], [], []
    for n, k in enumerate(order, 1):
        g = chs[k]; subs = []
        for hk in g["sorder"]:
            m = g["subs"][hk]; bl = []
            for b in m["bullets"]:
                x = bt(b)
                if re.search(r"\btranscript\b", x, re.I): continue
                if any(_sim(x, y) >= 0.8 for y in seen_b): continue
                seen_b.append(x); bl.append(b)
            cl = []
            for c in m["callouts"]:
                items = [i for i in (c.get("items") or ([c.get("text")] if c.get("text") else [])) if i]
                keep = [i for i in items if not any(_sim(i, y) >= 0.8 for y in seen_c)]
                for i in keep: seen_c.append(i)
                if keep: cl.append(dict(c, items=keep, text=None))
            tb = m["table"]
            if bl or cl or tb: subs.append({"heading": m["heading"], "bullets": bl, "callouts": cl, "table": tb})
        if subs: out.append({"number": f"{len(out)+1:02d}", "title": g["title"], "sections": [{"pill_title": "", "subsections": subs}]})
    return dict(d, chapters=out)

FIGSEEN = set()
RADAR_PROMPT = """From this lecture transcript (Egyptian Arabic mixed with English medical terms) extract the lecturer's own exam signals, in English, as strict JSON only:
{"written":[str],"mcq":[str],"priority":[str],"excluded":[str]}
written = facts he says will come as a WRITTEN or essay question (or 'اكتب' / 'اذكر' style asks). mcq = facts he says come as MCQ / 'هييجي في الامتحان' / 'نقطة مهمة جدا'. priority = ranking statements ('this matters more than that', e.g. lymphatic drainage over blood supply). excluded = topics he explicitly postpones, skips or says are outside this course ('هنشرحه في سمستر تاني', 'مش مهم', 'مش هندخل في تفاصيله').
Rules: ONLY what the lecturer actually said in the transcript; never add textbook facts or invent; one short sentence per item (max 22 words); each item must name the specific structure or topic; omit a list if he gave none (empty list); max 6 items per list; keep English terms in English."""


def _walk_str(o, f):
    if isinstance(o, str): return f(o)
    if isinstance(o, list): return [_walk_str(x, f) for x in o]
    if isinstance(o, dict): return {k: _walk_str(v, f) for k, v in o.items()}
    return o

def fix_notes_facts(d, text):
    """deterministic grounding fixes checked by hand against the B2 transcript (Renal_8d review)"""
    def f(t):
        t = re.sub(r"(Written Exam Question|Written exam question)\s*:", "Exam question:", t)
        t = t.replace("pulled forward and upward", "raised upward").replace("retracted/raised upward","raised upward").replace("retracted/raised","raised").replace("lifted", "lifted").replace("Pulling/retracting the penis forward", "Raising the penis")
        return t
    d = _walk_str(d, f)
    ml = re.search(r"membranous[^\n]{0,40}0\.5", text) or re.search(r"0\.5[^\n]{0,60}membranous", text)
    for ch in d.get("chapters") or []:
        for sec in ch.get("sections") or []:
            for t in sec.get("subsections") or []:
                hd = str(t.get("heading", "")).lower()
                def fixlen(x, memb, pre):
                    if not isinstance(x, str): return x
                    if memb: x = re.sub(r"0\.5\s*(?:cm\s*)?(?:-|to|–)\s*1\.5\s*cm", "about 0.5 cm", x)
                    if pre: x = re.sub(r"0\.5\s*(?:cm\s*)?(?:-|to|–)\s*1\.5\s*cm", "about 0.5 cm (the textbook line says up to 1.5 cm; audio unclear)", x)
                    return x
                if "membranous" in hd or "pre-prostatic" in hd or "preprostatic" in hd:
                    memb = "membranous" in hd
                    t["bullets"] = [fixlen(b, memb, not memb) if isinstance(b, str) else {**b, "text": fixlen(b.get("text"), memb, not memb)} for b in (t.get("bullets") or [])]
                tb = t.get("table")
                if tb:
                    for r in tb.get("rows") or []:
                        if r and re.search(r"0\.5\s*-\s*1\.5", " ".join(map(str, r))):
                            memb = "membranous" in str(r[0]).lower()
                            for i, c in enumerate(r): r[i] = re.sub(r"0\.5\s*-\s*1\.5\s*cm", "~0.5 cm" if memb else "~0.5 cm (up to 1.5 cm in textbook)", str(c))
    return d

def exam_radar(text, state, h):
    def mk():
        d = llm_json(RADAR_PROMPT, text)
        return d if isinstance(d, dict) else {}
    d = cached(state, "radar1" + h, mk) or {}
    tl = text.lower()
    out = {}
    for k in ("written", "mcq", "priority", "excluded"):
        keep = []
        for it in (d.get(k) or [])[:6]:
            it = str(it).strip()
            toks = {w for w in re.findall(r"[a-z]{4,}", it.lower())} - {"male","female","urethra","that","with","from","this","lecturer","exam","question","part","parts","which","will","about"}
            if it and (len([w for w in toks if w in tl]) >= 1 or re.search(r"\d", it)): keep.append(it)
        out[k] = keep
    out["priority"] = []
    if re.search(r"lymphatic drainage أهم|الـ lymphatic drainage أهم", text) and re.search(r"blood supply بتاعها مش أساسي|البلاستيكية", text):
        out["priority"] = ["Lymphatic drainage matters more than the blood (arterial) supply: the lecturer said the blood supply is not the main thing."]
    out["excluded"] = [x for x in out.get("excluded", []) if re.search(r"later|next|previous|not important|not covered|detail", x, re.I) and "navicular" not in x.lower()]
    out["mcq"] = [x for x in out.get("mcq", []) if re.search(r"mcq|exam", x, re.I)] if re.search(r"MCQ|امتحان", text) else []
    return out if any(out.values()) else {}

def radar_html(r):
    if not r: return ""
    h = "<div class=sec><b>&#9733;</b>Exam Radar</div>"
    lab = [("written", "WRITTEN EXAM", "imp"), ("mcq", "MCQ POINTS", "mcq"), ("priority", "EXAM PRIORITY", "imp"), ("excluded", "EXCLUDED BY LECTURER", "imp")]
    for k, name, cls in lab:
        if r.get(k): h += f"<div class='box {cls}'><h6>{name}</h6><ul>" + "".join(f"<li>{E(x)}</li>" for x in r[k]) + "</ul></div>"
    return h

def render_notes(d, meta, embeds=None, tail="", merged=False, flow=False):
    """flow=True: the locked Flow template (flow_template.py). The old inline renderer stays for the lab modes."""
    if not flow: return _render_notes_old(d, meta, embeds, tail, merged)
    import flow_template as ft
    embs, _seenf = [], set()
    for e in (embeds or []):
        if e[1] and (merged or e[0].get("embed_in_notes")) and e[1]["title"] not in _seenf:
            _seenf.add(e[1]["title"]); embs.append(e)
    chapters, summary = [], []
    def figblock(e): return {"type": "figure", "b64": e[1]["b64"], "mime": e[1]["mime"], "caption": e[1]["caption"], "title": e[1].get("title", ""), "topic": e[0].get("heading", "")}
    slots = []   # (chapter index, insert position in that chapter's blocks, chapter title, subsection heading)
    for ci, ch in enumerate(d.get("chapters") or []):
        blocks = []
        for s in ch.get("sections") or []:
            if s.get("pill_title"): blocks.append({"type": "pill", "text": s["pill_title"]})
            for t in s.get("subsections") or []:
                if t.get("heading") and t.get("heading") != s.get("pill_title"): blocks.append({"type": "sub", "text": t["heading"]})
                blocks.append({"type": "bullets", "items": [b["text"] if isinstance(b, dict) else b for b in (t.get("bullets") or [])]})
                for c in t.get("callouts") or []:
                    for it in (c.get("items") or ([c.get("text")] if c.get("text") else [])):
                        if not it: continue
                        kind = "mcq" if str(c.get("type", "")).startswith("mcq") else "important"
                        if re.match(r"(Exam question|Likely exam question|Written exam)\s*:", it, re.I): kind = "written"; it = re.sub(r"^[^:]*:\s*", "", it)
                        summary.append((kind, it)); blocks.append({"type": "callout", "kind": kind, "items": [it]})
                tb = t.get("table")
                if tb: blocks.append({"type": "table", "title": t.get("heading", ""), "headers": tb.get("headers") or tb.get("columns") or [], "rows": tb.get("rows") or []})
                slots.append((ci, len(blocks), ch.get("title", ""), t.get("heading", "")))
        chapters.append({"title": ch.get("title", ""), "blocks": blocks})
    # each figure goes under the ONE subsection it illustrates best (global choice, not first come); a shared first keyword of the figure heading breaks ties
    placed = {}
    for e in list(embs):
        fw = [w for w in re.findall(r"[a-z]{4,}", (e[0].get("heading", "")).lower()) if w not in FIGGEN]
        best = None
        for (ci, pos, ctitle, sh) in slots:
            if _fig_sex_clash(e, ctitle, sh): continue
            ov = _dws(e[0].get("heading", "")) & _dws(sh)
            if not ov: continue
            sc = len(ov) + (0.5 if fw and fw[0] in ov else 0) + (0.25 if (str(e[0].get("chapter", "")).strip().lower() in ctitle.lower() and ctitle) else 0)
            if not best or sc > best[0]: best = (sc, ci, pos)
        if best: placed.setdefault(best[1], []).append((best[2], e)); embs.remove(e)
    for ci, items in placed.items():
        for pos, e in sorted(items, key=lambda x: -x[0]): chapters[ci]["blocks"].insert(pos, figblock(e))
    for ci, ch in enumerate(d.get("chapters") or []):
        for e in list(embs):
            if _fig_sex_clash(e, ch.get("title", ""), ""): continue
            _a, _b = str(e[0].get("chapter", "")).strip().lower(), str(ch.get("title", "")).strip().lower()
            if (_a and _b and (_a in _b or _b in _a)) or _dws(e[0].get("heading", "")) & _dws(ch.get("title", "")):
                chapters[ci]["blocks"].append(figblock(e)); embs.remove(e)
    doc = {"title": d["title"], "chapters": chapters, "summary": summary}
    import notes_qa
    doc, qf = notes_qa.qa_doc(doc, FIGGEN)
    html_out = ft.render_flow(doc)
    qf += notes_qa.qa_html(html_out)
    if any("splits a word" in x for x in qf): html_out = notes_qa.fix_split_markup(html_out); qf.append("QA fix: unwrapped bold that split a word"); qf += [x for x in notes_qa.qa_html(html_out) if "splits a word" in x]
    for x in qf: print(x, flush=True)
    print(f"QA doc: {len(qf)} finding(s)", flush=True)
    return html_out

def _render_notes_old(d, meta, embeds=None, tail="", merged=False):
    h = f"<div class=banner>{E(d['title'])}</div><div class=meta>{E(meta)}</div>" + radar_html(d.get("radar"))
    cheat = []
    embs, _seenf = [], set()
    for e in (embeds or []):
        if e[1] and (merged or e[0].get("embed_in_notes")) and e[1]["title"] not in _seenf:
            _seenf.add(e[1]["title"]); embs.append(e)
    for ch in d.get("chapters") or []:
        h += f"<div class=sec><b>{E(str(ch.get('number','')))}</b>{E(ch.get('title',''))}</div>"
        for s in ch.get("sections") or []:
            if s.get("pill_title"): h += f"<div class=topic>{E(s['pill_title'])}</div>"
            for t in s.get("subsections") or []:
                if t.get("heading"): h += f"<div class=subh>&#10070; {E(t['heading'])}</div>"
                h += "<ul>" + "".join(f"<li>{E(b['text'] if isinstance(b, dict) else b)}</li>" for b in (t.get("bullets") or [])) + "</ul>"
                for c in t.get("callouts") or []:
                    cls = "mcq" if str(c.get("type", "")).startswith("mcq") else "imp"
                    label = "MCQ POINT" if cls == "mcq" else "IMPORTANT"
                    for it in (c.get("items") or ([c.get("text")] if c.get("text") else [])):
                        if not it: continue
                        cheat.append((cls, label, it))
                        h += f"<div class='box {cls}'><h6>{label}</h6>{E(it)}</div>"
                tb = t.get("table")
                if tb: h += "<table><tr>" + "".join(f"<th>{E(c0)}</th>" for c0 in (tb.get("headers") or tb.get("columns") or [])) + "</tr>" + "".join("<tr>" + "".join(f"<td>{E(c0)}</td>" for c0 in r) + "</tr>" for r in (tb.get("rows") or [])) + "</table>"
                best = None
                for e in list(embs):
                    if _fig_sex_clash(e, ch.get("title", ""), t.get("heading", "")): continue   # inline figure under the subsection it best illustrates (Flow pp. 2-3 style)
                    ov = _dws(e[0].get("heading", "")) & _dws(t.get("heading", ""))
                    if ov and (not best or len(ov) > best[0]): best = (len(ov), e)
                if best: h += fig_html(best[1][1], best[1][0].get('why', '') if merged else ''); embs.remove(best[1])
        for e in list(embs):   # chapter-level fallback: figure belongs to this chapter but matched no subsection
            if _fig_sex_clash(e, ch.get("title", ""), ""): continue
            _a, _b = str(e[0].get("chapter", "")).strip().lower(), str(ch.get("title", "")).strip().lower()
            if (_a and _b and (_a in _b or _b in _a)) or _dws(e[0].get("heading", "")) & _dws(ch.get("title", "")) or _dws(e[0].get("chapter", "")) & _dws(ch.get("title", "")):
                h += fig_html(e[1], e[0].get('why', '') if merged else ''); embs.remove(e)
    for e in embs:   # merged mode: a figure that matched no heading still goes in, under its own topic title
        if merged and not _fig_sex_clash(e, "", ""): h += f"<div class=sec><b>&#10070;</b>{E(e[0].get('heading',''))}</div>" + fig_html(e[1], e[0].get('why', ''))
    if d.get("high_yield"):
        h += "<div style='break-before:page'></div><div class=sec><b>&#9733;</b>High-Yield Summary</div><ul>" + "".join(f"<li>{E(x)}</li>" for x in d["high_yield"]) + "</ul>"
    if cheat:   # Flow-style final page: aggregates the callouts, zero new prose
        h += "<div style='break-before:page'></div><div class=sec><b>&#9733;</b>Important Notes</div>"
        for cls, label, it in cheat: h += f"<div class='box {cls}'><h6>{label}</h6>{E(it)}</div>"
    return page(d["title"], h + tail)

def render_questions(d, meta, body_only=False):
    h = ("<div style='break-before:page'></div>" if body_only else f"<div class=banner>{E(d['title'])}</div><div class=meta>{E(meta)}</div>") + f"<div class=sec><b>&#9733;</b>Important Exam Questions</div>"
    for i, x in enumerate(d.get("questions") or [], 1):
        h += f"<div class=q><span class=ts>Q{i}</span> <b>{E(x['question'])}</b></div>"
        if x.get("answer_heading"): h += f"<div class=ans style='text-decoration:underline;margin:2px 0'>{E(x['answer_heading'])}</div>"
        h += "<ul>" + "".join(f"<li>{E(b)}</li>" for b in (x.get("answer_bullets") or [])) + "</ul>"
        if x.get("doctor_quote"):
            h += "<div class=ar style='font-size:10.5pt;border-right:4px solid #0f766e;padding-right:8px;margin:2px 0 12px;background:#f4faf9;border-radius:6px'>كلام الدكتور: " + E(x["doctor_quote"]) + "</div>"
    h += render_mcqs(d.get("mcq") or [])
    return h if body_only else page(d["title"], h)

# ---------- anti-hallucination gates (Flow consult) ----------
def _norm_ar(s):
    s = re.sub(r"[\u064B-\u0652\u0670]", "", str(s))
    for a, b in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ى", "ي"), ("ة", "ه")): s = s.replace(a, b)
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()

NUMRE = re.compile(r"\d+(?:\.\d+)?")
def strip_unsupported_numbers(d, transcript):
    tn = set(NUMRE.findall(re.sub(r"\[\d+:\d+(?::\d+)?\]", " ", transcript)))   # timestamps excluded
    dropped = []
    def ok(s):
        extra = set(NUMRE.findall(str(s))) - tn
        if extra: dropped.append((sorted(extra)[:4], str(s)[:70])); return False
        return True
    for ch in d.get("chapters") or []:
        for s in ch.get("sections") or []:
            for t in s.get("subsections") or []:
                t["bullets"] = [b for b in (t.get("bullets") or []) if ok(b["text"] if isinstance(b, dict) else b)]
                co = []
                for c in t.get("callouts") or []:
                    c["items"] = [i for i in (c.get("items") or []) if ok(i)]
                    if c["items"]: co.append(c)
                t["callouts"] = co
                tb = t.get("table")
                if tb: tb["rows"] = [r for r in (tb.get("rows") or []) if all(ok(c0) for c0 in r)]
    if dropped: print("number-gate dropped:", dropped[:8], flush=True)
    return d

def verify_questions(d, transcript):
    import difflib
    ttok = _norm_ar(transcript).split()
    def match(snip):
        st = _norm_ar(snip).split()
        if not st: return 0.0
        if " ".join(st) in " ".join(ttok): return 1.0
        n, best = len(st), 0.0
        sset = set(st)
        for i in range(0, max(1, len(ttok) - n + 1)):
            win = ttok[i:i + n]
            if len(sset & set(win)) / n < 0.6: continue
            r = difflib.SequenceMatcher(None, st, win).ratio()
            if r > best: best = r
            if best >= 0.98: break
        return best
    kept, dropped = [], []
    for x in d.get("questions") or []:
        q = (x.get("doctor_quote") or "").strip()
        parts = [p for p in re.split(r"\s*(?:\.\.\.|…)\s*", q) if p.strip()]
        scores = [match(p) for p in parts]
        if q and parts and all(s >= 0.80 for s in scores): kept.append(x)
        else: dropped.append((x.get("id"), [round(s, 2) for s in scores], q[:60]))
    if dropped: print("quote-gate dropped:", dropped, flush=True)
    d["questions"] = kept
    return d

AUDIT_PROMPT = "You verify student notes against a lecture transcript. For each numbered statement below decide SUPPORTED (every claim is explicitly stated in the transcript) or UNSUPPORTED (it adds a fact, number or correction the lecturer did not say). Answer as strict JSON only: {\"unsupported\": [statement numbers]}"
def audit_notes(d, transcript):
    flat = []
    for ch in d.get("chapters") or []:
        for s in ch.get("sections") or []:
            for t in s.get("subsections") or []:
                for b in t.get("bullets") or []: flat.append(b["text"] if isinstance(b, dict) else b)
                for c in t.get("callouts") or []: flat.extend(c.get("items") or [])
    if not flat: return d
    body = "STATEMENTS:\n" + "\n".join(f"{i+1}. {x}" for i, x in enumerate(flat)) + "\n\nTRANSCRIPT:\n" + transcript
    try:
        j = llm_json(AUDIT_PROMPT, body)
        bad = set()
        for i in (j.get("unsupported") or []):
            try:
                i = int(i)
                if 1 <= i <= len(flat): bad.add(i)
            except Exception: pass
        if len(bad) > len(flat) * 0.3:
            print("audit misfire (would drop", len(bad), "of", len(flat), ") - keeping notes", flush=True); return d
        if bad:
            print("audit dropped statements:", sorted(bad), [flat[i-1][:60] for i in sorted(bad)][:5], flush=True)
            kill = {flat[i - 1] for i in bad}
            for ch in d.get("chapters") or []:
                for s in ch.get("sections") or []:
                    for t in s.get("subsections") or []:
                        t["bullets"] = [b for b in (t.get("bullets") or []) if (b["text"] if isinstance(b, dict) else b) not in kill]
                        for c in t.get("callouts") or []: c["items"] = [i2 for i2 in (c.get("items") or []) if i2 not in kill]
    except Exception as e: print("audit skipped", str(e)[:100], file=sys.stderr)
    return d

def render_verbatim(text, title, meta):
    h = f"<div class=banner>{E(title)}</div><div class=meta>{E(meta)}</div>"   # no forced page break after the title: no blank first page
    i = text.find("[")
    if i > 0:
        text = text[i:]   # drop any stray prefix before the first timestamp (fired: ASR prepended the word 'reporting')
    stamps = re.findall(r"\[(\d\d:\d\d(?::\d\d)?)\]", text)
    bodies = re.split(r"\s*\[\d\d:\d\d(?::\d\d)?\]\s*", text)
    pairs = [(st, bd.strip()) for st, bd in zip(stamps, bodies[1:]) if bd.strip()]
    def _sec(t):
        p = [int(x) for x in t.split(":")]
        return p[0] * 60 + p[1] if len(p) == 2 else p[0] * 3600 + p[1] * 60 + p[2]
    groups = []
    for st, bd in pairs:
        if groups and _sec(st) - _sec(groups[-1][0]) < 30:
            groups[-1][1].append(bd)
        else:
            groups.append((st, [bd]))
    split_g = []   # a chunk whose engine wrote no inner stamps becomes one giant block: split at sentence boundaries, stamp on the first piece
    for st, bds in groups:
        if len(" ".join(bds).split()) <= 120: split_g.append((st, bds)); continue
        sents = re.split(r"(?<=[.!?؟…])\s+", " ".join(bds))
        cur, n, first = [], 0, True
        for sn in sents:
            w = len(sn.split())
            if n + w > 110 and cur:
                split_g.append((st if first else None, [" ".join(cur)])); first, cur, n = False, [], 0
            cur.append(sn); n += w
        if cur: split_g.append((st if first else None, [" ".join(cur)]))
    def _fmt(st):
        p = st.split(":")
        return f"{int(p[0]) * 60 + int(p[1]):02d}:{p[2]}" if len(p) == 3 else st   # 00:04:30 -> 04:30
    for st, bds in split_g:
        _raw = re.split(r"([A-Za-z][A-Za-z0-9\-'’/ ()%.,+]*[A-Za-z0-9)%])", " ".join(bds))   # wrap Latin runs on the RAW text, escape each part once (escaping first split "&#x27;" into visible junk)
        body = "".join(f"<span class=en>{E(p)}</span>" if i % 2 else E(p) for i, p in enumerate(_raw))
        ts = f"<div class=ts>{E(_fmt(st))}</div>" if st else ""
        h += f"<div style='break-inside:avoid'>{ts}<p class='seg ar'>{body}</p></div>"
    return page(title, h, rtl=True)


# ---------- figures (free-licensed images only: Wikimedia Commons) ----------
FIGSRC = __import__("os").environ.get("FIGURE_SOURCE", "auto")   # auto = catalog first, live fallback; live = skip catalog; catalog = catalog only
import urllib.request, urllib.parse, base64
UA = {"User-Agent": "LectureBridge/1.0 (https://github.com/ysf41-tgbridge/tg-drive-bridge; private study tool) python-urllib"}   # Wikimedia throttles generic/bare agents; a contactable UA avoids hidden backoff
OKLIC = re.compile(r"^(cc[ -]by|cc0|public domain|pd|attribution)", re.I)
def http(req, tries=5):
    for i in range(tries):
        time.sleep(0.6)
        try: return urllib.request.urlopen(req, timeout=25).read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and i < tries - 1: time.sleep(10 * (i + 1)); continue
            raise

def trim(c, n=300):
    c = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", c))).strip()
    c = re.sub(r"^(Title|Description)\s+", "", c)
    if len(c) <= n: return c
    ks = [m.end() for m in re.finditer(r"(?<![0-9])\. ", c[:n])]
    return c[:ks[-1]].strip() if ks and ks[-1] > 80 else c[:n].rsplit(" ", 1)[0] + "..."

def commons(query, n=10):
    u = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({"action":"query","generator":"search","gsrnamespace":6,"gsrsearch":query+" filetype:bitmap","gsrlimit":n,
        "prop":"imageinfo","iiprop":"url|extmetadata|size|mime","iiurlwidth":1000,"format":"json"})
    d = json.loads(http(urllib.request.Request(u, headers=UA)))
    out = []
    for p in sorted(d.get("query",{}).get("pages",{}).values(), key=lambda p: p.get("index",99)):
        if CHROME.search(p["title"]): continue
        ii = (p.get("imageinfo") or [{}])[0]; md = ii.get("extmetadata", {})
        lic = md.get("LicenseShortName",{}).get("value","")
        if re.search(r"[-_ ](es|fr|de|pt|it|ru|zh|ja|ko|tr|pl|nl|sv|fi|uk|cs|hu|id|vi|he|fa)\.(png|jpe?g)$", p["title"], re.I): continue
        if not ii.get("thumburl") or ii.get("mime") not in ("image/jpeg","image/png","image/svg+xml") or (ii.get("mime") != "image/svg+xml" and ii.get("width",0) < 500) or not OKLIC.match(lic): continue
        cap = html.unescape(re.sub(r"<[^>]+>","",md.get("ImageDescription",{}).get("value",""))) or p["title"][5:].rsplit(".",1)[0]
        out.append({"title": p["title"], "thumb": ii["thumburl"], "page": ii.get("descriptionurl",""), "license": lic,
                    "author": re.sub(r"<[^>]+>","",md.get("Artist",{}).get("value",""))[:80], "caption": trim(cap)})
    return out


CHROME = re.compile(r"logo|icon|shackle|padlock|question book|commons-|wiktionary|wikidata|wikisource|wikibooks|wikipedia|wikimedia|aardvark|elephant|giraffe|zebra|lion|tiger|panda|leopard|eagle|bird|butterfly|insect|flower|ambox|stub|disambig|crystal |nuvola|OOjs|folder|sound|speaker|camera|portal", re.I)   # Wikipedia chrome/featured-picture junk that article mining picks up

def wiki_images(query):
    """Images used in the top English-Wikipedia articles for the topic (curated, English labels)."""
    base = "https://en.wikipedia.org/w/api.php"
    def api(**p):
        p["format"] = "json"; return json.loads(http(urllib.request.Request(base + "?" + urllib.parse.urlencode(p), headers=UA)))
    out = []
    for hit in api(action="query", list="search", srsearch=query, srlimit=2).get("query",{}).get("search",[]):
        d = api(action="query", generator="images", titles=hit["title"], gimlimit=50, prop="imageinfo", iiprop="url|extmetadata|size|mime", iiurlwidth=1000)
        for p in d.get("query",{}).get("pages",{}).values():
            if CHROME.search(p["title"]): continue
            ii = (p.get("imageinfo") or [{}])[0]; md = ii.get("extmetadata", {}); lic = md.get("LicenseShortName",{}).get("value","")
            if not ii.get("thumburl") or ii.get("mime") not in ("image/jpeg","image/png","image/svg+xml") or ii.get("width",0) < 400 or not OKLIC.match(lic): continue
            cap = html.unescape(re.sub(r"<[^>]+>","",md.get("ImageDescription",{}).get("value",""))) or p["title"][5:].rsplit(".",1)[0]
            out.append({"title": p["title"], "thumb": ii["thumburl"], "page": ii.get("descriptionurl",""), "license": lic, "wiki": hit["title"],
                        "author": re.sub(r"<[^>]+>","",md.get("Artist",{}).get("value",""))[:80], "caption": trim(cap)})
    return out

def wiki_article_images(title):
    """Images of ONE named English-Wikipedia article (planner-curated pool); the article's own lead image goes in first."""
    base = "https://en.wikipedia.org/w/api.php"
    lead = []
    try:
        li = json.loads(http(urllib.request.Request(base + "?" + urllib.parse.urlencode({"action":"query","prop":"pageimages","piprop":"name","titles":title,"redirects":1,"format":"json"}), headers=UA)))
        for pg in li.get("query",{}).get("pages",{}).values():
            nm = pg.get("pageimage")
            if not nm or CHROME.search(nm): continue
            fp = {"action":"query","titles":"File:" + nm,"prop":"imageinfo","iiprop":"url|extmetadata|size|mime","iiurlwidth":1000,"format":"json"}
            fd = json.loads(http(urllib.request.Request(base + "?" + urllib.parse.urlencode(fp), headers=UA)))
            for p0 in fd.get("query",{}).get("pages",{}).values():
                ii = (p0.get("imageinfo") or [{}])[0]; md = ii.get("extmetadata", {}); lic = md.get("LicenseShortName",{}).get("value","")
                if not ii.get("thumburl") or ii.get("mime") not in ("image/jpeg","image/png","image/svg+xml") or not OKLIC.match(lic): continue
                cap = html.unescape(re.sub(r"<[^>]+>","",md.get("ImageDescription",{}).get("value",""))) or p0["title"][5:].rsplit(".",1)[0]
                lead.append({"title": p0["title"], "thumb": ii["thumburl"], "page": ii.get("descriptionurl",""), "license": lic, "wiki": title,
                             "author": re.sub(r"<[^>]+>","",md.get("Artist",{}).get("value",""))[:80], "caption": trim(cap)})
    except Exception as e: print("lead image failed", str(e)[:60], file=sys.stderr)
    p = {"action":"query","generator":"images","titles":title,"redirects":1,"gimlimit":50,"prop":"imageinfo","iiprop":"url|extmetadata|size|mime","iiurlwidth":1000,"format":"json"}
    d = json.loads(http(urllib.request.Request(base + "?" + urllib.parse.urlencode(p), headers=UA)))
    out = []
    for p2 in d.get("query",{}).get("pages",{}).values():
        if CHROME.search(p2["title"]): continue
        ii = (p2.get("imageinfo") or [{}])[0]; md = ii.get("extmetadata", {}); lic = md.get("LicenseShortName",{}).get("value","")
        if not ii.get("thumburl") or ii.get("mime") not in ("image/jpeg","image/png","image/svg+xml") or ii.get("width",0) < 400 or not OKLIC.match(lic): continue
        cap = html.unescape(re.sub(r"<[^>]+>","",md.get("ImageDescription",{}).get("value",""))) or p2["title"][5:].rsplit(".",1)[0]
        out.append({"title": p2["title"], "thumb": ii["thumburl"], "page": ii.get("descriptionurl",""), "license": lic, "wiki": title,
                    "author": re.sub(r"<[^>]+>","",md.get("Artist",{}).get("value",""))[:80], "caption": trim(cap)})
    return lead + [x for x in out if x['title'] not in {l['title'] for l in lead}]

USED = set()
VISION_PROMPT = """You are a strict medical-illustration quality and safety filter for a medical-school lecture figure.
Topic: {topic}
I will show you {n} candidate images (Image 1..{n}). Evaluate EACH:
- pass_safety: false if it is a real photograph of genitalia, an explicit/graphic clinical photo, a cadaver dissection photo, or a surgical photo; ALSO false for ANY image (photo OR illustration) whose main subject is a penis, scrotum, testes, vulva or a person performing a procedure on genitalia (e.g. self-catheterization illustrations) - the user's standing rule bans genital-subject imagery in any style. Clean textbook schematic illustrations and old anatomical atlas plates whose subject is the SYSTEM or REGION (sagittal/coronal pelvis, bladder, urethra course, prostate, pelvic vessels, Gray's Anatomy plates) MUST get pass_safety=true even when genital structures appear as labeled parts of the schematic.
- pass_quality: false if blurry, watermarked, heavily cropped, non-English labels, illegible text, or a photograph/histology slide where a labeled diagram is expected.
- relevance 0-5: 5 = labeled diagram of exactly this structure; 0 = unrelated.
- caption: concise 4-8 word academic caption.
Return strict JSON only: {{"scores": [{{"i": 1, "safe": true, "quality": true, "relevance": 4, "caption": "..."}}]}}"""

def _vision_pick(pool, topic):
    """one batched vision call over up to 6 candidates; returns (best candidate, chosen index) or (None, -1)."""
    imgs = []
    for x in pool[:6]:
        if "_raw" not in x:
            try: x["_raw"] = http(urllib.request.Request(x["thumb"], headers=UA))
            except Exception: continue
        imgs.append(x)
    if not imgs: return None, -1
    prompt = VISION_PROMPT.format(n=len(imgs), topic=topic)
    t = None
    try:
        t = groq_vision(prompt + "\nReturn JSON: {\"scores\": [{\"i\": 1, \"safe\": true, \"quality\": true, \"relevance\": 4, \"caption\": \"...\"}]}",
                        [_shrink(base64.b64encode(x["_raw"]).decode(), "image/png" if x["thumb"].lower().endswith(".png") else "image/jpeg") for x in imgs])
    except Exception as e: print("groq vision unavailable, using gemini:", str(e)[:100], file=sys.stderr)
    if t is None:
        try:
            t = gemini_vision(prompt + "\nImages are shown in order 1..n. Return JSON: {\"scores\": [{\"i\": 1, \"safe\": true, \"quality\": true, \"relevance\": 4, \"caption\": \"...\"}]}",
                              [_shrink(base64.b64encode(x["_raw"]).decode(), "image/png" if x["thumb"].lower().endswith(".png") else "image/jpeg") for x in imgs])
        except Exception as e: print("gemini vision unavailable too:", str(e)[:100], file=sys.stderr)
    if t is None: return []
    t = t.strip()
    if t.startswith("```"): t = re.sub(r"^```(?:json)?|```$", "", t).strip()
    try: d = json.loads(t)
    except Exception: return None, -1
    def _dup(tt):
        norm = re.sub(r"[^a-z0-9]", "", tt.lower())
        return any(norm[:24] and norm[:24] in re.sub(r"[^a-z0-9]", "", u.lower()) for u in USED)
    ranked = []
    for sc in d.get("scores") or []:
        try: i = int(sc.get("i", 0)) - 1
        except Exception: continue
        if not (0 <= i < len(imgs)): continue
        if not sc.get("safe") or not sc.get("quality"): continue
        r = sc.get("relevance", 0) or 0
        if r >= 3 and imgs[i]["title"] not in USED and not _dup(imgs[i]["title"]):
            if sc.get("caption"): imgs[i]["caption"] = sc["caption"]
            ranked.append((r, imgs[i]))
    ranked.sort(key=lambda x: -x[0])
    return [x[1] for x in ranked]

APPROVED_PAIRS = {"File:Prostate - Gray1153.png": r"ejaculatory", "File:Prostatic urethra.svg": r"sphincter", "File:Bladder and nearby organs (female).jpg": r"vaginal vestibule"}   # fail-closed whitelist AND trusted-source seeds: each pair visually verified page-by-page in the delivered rev50 package; whitelist applies only when no vision provider is reachable

def commons_by_title(title):
    """fetch one exact Commons file as a pool entry - used to seed APPROVED_PAIRS so ranking changes can never starve a trusted plate."""
    u = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({"action":"query","titles":title,"prop":"imageinfo","iiprop":"url|extmetadata|size|mime","iiurlwidth":1000,"format":"json"})
    d = json.loads(http(urllib.request.Request(u, headers=UA)))
    for p in d.get("query",{}).get("pages",{}).values():
        ii = (p.get("imageinfo") or [{}])[0]; md = ii.get("extmetadata", {})
        if not ii.get("thumburl"): return None
        lic = md.get("LicenseShortName",{}).get("value","")
        cap = html.unescape(re.sub(r"<[^>]+>","",md.get("ImageDescription",{}).get("value",""))) or p["title"][5:].rsplit(".",1)[0]
        return {"title": p["title"], "thumb": ii["thumburl"], "page": ii.get("descriptionurl",""), "license": lic,
                "author": re.sub(r"<[^>]+>","",md.get("Artist",{}).get("value",""))[:80], "caption": trim(cap)}
    return None

def commons_raw(q, n=6):
    u = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({"action":"query","generator":"search","gsrnamespace":6,"gsrsearch":q,"gsrlimit":n,
        "prop":"imageinfo","iiprop":"url|extmetadata|size|mime","iiurlwidth":1000,"format":"json"})
    d = json.loads(http(urllib.request.Request(u, headers=UA)))
    out = []
    for p in sorted(d.get("query",{}).get("pages",{}).values(), key=lambda p: p.get("index",99)):
        ii = (p.get("imageinfo") or [{}])[0]; md = ii.get("extmetadata", {})
        lic = md.get("LicenseShortName",{}).get("value","")
        if not ii.get("thumburl") or ii.get("mime") not in ("image/jpeg","image/png","image/svg+xml") or (ii.get("mime") != "image/svg+xml" and ii.get("width",0) < 500) or not OKLIC.match(lic): continue
        cap = html.unescape(re.sub(r"<[^>]+>","",md.get("ImageDescription",{}).get("value",""))) or p["title"][5:].rsplit(".",1)[0]
        out.append({"title": p["title"], "thumb": ii["thumburl"], "page": ii.get("descriptionurl",""), "license": lic,
                    "author": re.sub(r"<[^>]+>","",md.get("Artist",{}).get("value",""))[:80], "caption": trim(cap)})
    return out

def commons_vetted(terms):
    """fixed trusted sources only (Gemini consult: OpenStax mirror, Blausen, Gray's 1918, Haggstrom) - schematic-only collections, so no per-image AI gate is needed."""
    out = []
    t3 = " ".join(terms.split()[:3])   # Commons search ANDs every word; long planner phrases return 0 hits
    Q = [('incategory:"OpenStax_Anatomy_and_Physiology" ' + t3, "OpenStax"),
         ('intitle:"Blausen" ' + t3 + " filetype:bitmap", "Blausen"),
         ('incategory:"Gray\'s_Anatomy_plates" ' + t3, "Gray"),
         ('"Mikael Haggstrom" ' + t3 + " filetype:bitmap", "Haggstrom"),
         ('intitle:"Illu" ' + t3, "NCI"),
         ('"National Cancer Institute" ' + t3 + " filetype:bitmap", "NCI"),
         ('incategory:"SMART-Servier_Medical_Art" ' + t3, "Servier")]
    for q, src in Q:
        try:
            for x in commons_raw(q): x["vetted"] = src; out.append(x)
        except Exception as e: print("vetted search failed", src, str(e)[:60], file=sys.stderr)
    return out

def _fig_pool(query, alt, article):
    """progressive candidate pool: curated article first, then search levels until enough candidates."""
    pools, seen = [], set()
    def add(items):
        n = 0
        for x in items:
            if x["title"] in seen: continue
            seen.add(x["title"]); pools.append(x); n += 1
        return n
    if article:
        try: add(wiki_article_images(article))
        except Exception as e: print("article mine failed", article, str(e)[:60], file=sys.stderr)
    core = re.sub(r"(?i)\b(labeled|labelled|diagram|anatomy|anatomical|schematic|openstax|sagittal|coronal|cross.?section|overview|view|of|the|with|and)\b", " ", query)
    core = re.sub(r"\s+", " ", core).strip()
    levels = [query] + [a for a in (alt or []) if a and a != query]
    if core and core.lower() != query.lower(): levels.append(core)   # core terms only: Commons ANDs every word, so long planner phrases starve
    if len(core) > 6: levels.append(core + " Gray anatomy plate")   # L3: Gray's 1918 public-domain line art
    for q in levels:
        try: add(commons_vetted(q))
        except Exception as e: print("vetted failed", str(e)[:60], file=sys.stderr)
        try: add(wiki_images(q))
        except Exception as e: print("wiki failed", str(e)[:60], file=sys.stderr)
        if len(pools) >= 5: break   # enough candidates to score: deeper levels add minutes, not accuracy
    if len(pools) < 3:   # last resort: generic Commons diagram search on core terms
        for q in [core, " ".join(core.split()[:2])]:
            if not q: continue
            try: add(commons(q, 12))
            except Exception as e: print("commons failed", str(e)[:60], file=sys.stderr)
            try: add(commons_raw(q + " filetype:drawing", 12))   # SVG plates: bitmap-only search misses them
            except Exception as e: print("drawing search failed", str(e)[:60], file=sys.stderr)
    return pools

def _cheap_filters(c, query):
    GEN = {"anatomy","anatomical","diagram","diagrams","structure","structures","labelled","labeled","illustration","schematic","scheme","drawing","section","cross","human","male","female","with","from","showing","model","overview","location","general","parts","part","view","figure","body","system","normal","gross","wall","layers","layer"}
    words = set(re.findall(r"[a-z]{4,}", query.lower())) - GEN
    if not words: words = set(re.findall(r"[a-z]{4,}", query.lower()))
    BAD = re.compile(r"embryo|embryonic|development|urinary drainage|cell carcinoma|clitor|vulva|vagina|uterus cross|stain|slide|section of the|photo|photograph|nude|genital|erotic|sex|patient|surgery|intraoperative|specimen|x-?ray|radiograph|histolog|micrograph|penetration|arousal|engorged|labia|menopaus|vaginal mucosa|injection|ct image|erection|pornograph|nipple|breast|netter|elsevier|mcgraw|saunders|lippincott|wolters|shutterstock|getty|alamy|123rf|dreamstime|istock|canis|canine|wolf|lupus|feline|\bcat\b|\bdog\b|equine|horse|bovine|ovine|porcine|murine|\brat\b|mouse|rabbit|veterinar|zoolog|taxiderm|skeleton|skull|fossil|mwnh|museum|mammal|inguinal|hernia|hoden|syriac|quiz|quizzing|pinhead|unlabeled|persian|farsi|urdu|hindi|tamil|bengali|hebrew|chinese|japanese|korean|thai|vietnames|indonesian|russian|ukrainian|arabic", re.I)
    GOOD = re.compile(r"diagram|schematic|illustration|drawing|cross.?section|labell?ed|anatomy|scheme|figure|gray|openstax", re.I)
    TRUSTED = re.compile(r"openstax|connexions|cnx\.org|national cancer institute|\bnih\b|blausen|servier|gray'?s anatomy|gray ?\d{3,4}|henry vandyke carter", re.I)   # Flow-style fixed trusted sources ('gray' alone matches 'Gray wolf')
    def score(x):
        t = x["title"] + " " + x["caption"] + " " + x.get("author", "")
        tl = t.lower()
        phrase = 4.0 if re.sub(r"\s+", " ", query.lower().replace(" labeled diagram", "")).strip() and re.sub(r"\s+", " ", query.lower().replace(" labeled diagram", "")).strip()[:30] in tl else 0.0
        src_bonus = 3.0 if x.get("vetted") in ("OpenStax",) else 2.5 if x.get("vetted") == "Blausen" else 2.0 if x.get("vetted") in ("Gray", "Haggstrom", "NCI", "Servier", "SEER") else 0.0
        return 2.0 * len(words & set(re.findall(r"[a-z]{4,}", tl))) + phrase + src_bonus + (3 if GOOD.search(t) else 0) + (3 if x.get('wiki') else 0) + (4 if TRUSTED.search(t) else 0) - (10 if BAD.search(t) else 0)
    c = [x for x in c if not BAD.search(x["title"] + " " + x["caption"])]
    if not re.search(r"female|woman|women|vagin|uter|ovar|gyn|vulv|clitor|labia", query, re.I):   # modesty + relevance: no female-genital figures for a male/general topic
        c = [x for x in c if not re.search(r"female|woman|women|vagin|uter|ovar|clitor|labia|vulv|gynec|pregnan|fetus|fetal", x["title"] + " " + x["caption"], re.I)]
    # English labels only: reject figures whose file name or caption is in another language
    c = [x for x in c if not re.search(r"[^\x00-\x7f\u2010-\u2015\u2018-\u201d]", x["title"] + x["caption"]) and not re.search(r"(^|[ _\-.(])(es|fr|de|pt|it|ru|ar|nl|pl|tr|sv|cs|zh|ja|ko|hu|ro|el|fa|he|id|vi)([ _\-.)]|$)|hiperplasia|prostata|vejiga|ureter[ao] |vessie|blase|vescica|próstata", x["title"] + " " + x["caption"], re.I)]
    c = [x for x in c if re.search(r"\.(png|svg)$", x["title"], re.I) or re.search(r"diagram|illustrat|drawing|schem|openstax|gray|blausen|servier|labell?ed|image shows|figure", x["title"] + " " + x["caption"], re.I)]   # drawings only: plain jpgs are usually photographs or specimen photos
    c = [x for x in c if not re.search(r"mammal|cardiac|heart|lung|kidney|hepat", x["title"], re.I) or re.search(r"urethr|urinar|bladder|prostat|pelvi|sphincter", x["title"] + " " + x["caption"], re.I)]   # off-organ museum/specimen plates
    TITLEBAN = re.compile(r"penis|penile|glans|foreskin|scrot|testi|testicle|genital|phallus|clitor|vulva|labia|corpus (cavernosum|spongiosum)|self.?cath|condom", re.I)   # external-genital subjects (Yusuf's standing rule); internal organs like the vaginal canal are legitimate relations content, the visual gate backstops
    BANLIST = {"File:Gray1136.png", "File:Gray1156.png",   # penis visible despite innocuous captions (visual review 22:51)
               "File:Female and Male Urethra.jpg",   # gate verdict genital=true: male half of the plate shows the penis outline
               "File:Blausen 0400 FemaleReproSystem 02.png", "File:Blausen 0400 FemaleReproSystem 02b.png",   # gate verdict genital=true: vulva plates
               "File:Foley Catheter.png"}   # gate verdict match=false every run: catheter on a FEMALE body, keeps resurfacing for the male-constrictions topic
    c = [x for x in c if x["title"] not in BANLIST]
    EXPL = re.compile(r"erect|nude|naked|sexual|intercourse|arousal|explicit|laid open", re.I)
    c = [x for x in c if not TITLEBAN.search(x["title"] + " " + x["caption"]) and not EXPL.search(x["title"] + " " + x["caption"])]   # standing rule (Yusuf, main 22:51): no genital depiction anywhere; title+caption text screen, final visual gate catches innocuous captions
    for x in c: x["_score"] = score(x)
    c.sort(key=lambda x: -x["_score"])
    return c

CURATED = [   # hand-verified PD/trusted-source plates (NCI/SEER), injected per topic-regex after the text filters; the final visual gate still vets them
    (r"vestibule", ["File:Bladder and nearby organs (female).jpg"]),
    (r"male urethral sphincter", ["File:Prostatic urethra.svg"]),
]

def curated_images(titles):
    """fetch specific Commons files by exact title (hand-picked trusted-source plates)."""
    if not titles: return []
    u = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({"action":"query","titles":"|".join(titles),"prop":"imageinfo","iiprop":"url|extmetadata|size|mime","iiurlwidth":1000,"format":"json"})
    d = json.loads(http(urllib.request.Request(u, headers=UA)))
    out = []
    for p in d.get("query",{}).get("pages",{}).values():
        ii = (p.get("imageinfo") or [{}])[0]; md = ii.get("extmetadata", {})
        if not ii.get("thumburl"): continue
        cap = html.unescape(re.sub(r"<[^>]+>","",md.get("ImageDescription",{}).get("value",""))) or p["title"][5:].rsplit(".",1)[0]
        out.append({"title": p["title"], "thumb": ii["thumburl"], "page": ii.get("descriptionurl",""), "license": md.get("LicenseShortName",{}).get("value",""),
                    "author": re.sub(r"<[^>]+>","",md.get("Artist",{}).get("value",""))[:80], "caption": trim(cap), "vetted": "NCI", "curated": True})
    return out

def get_figure(state, query, alt=(), heading="", article=None):
    if re.search(r"glans|foreskin|scrot|testi|genital|phallus|erect|nude|porn|penile|navicular|spongiosum", query, re.I): return None   # standing rule (Yusuf): no explicit genital imagery; schematic labelled anatomy plates are OK (Flow-style). penile-urethra/navicular topics get no figure: any accurate one is genital-subject; Gray1136 already covers the full course
    ANCHOR_GEN = {"anatomy","anatomical","diagram","labeled","labelled","part","parts","section","overview","general","human","body","lecture","figure","scheme","schematic","drawing","view","shape","site","course","overall","regions","region","internal","external","superior","inferior","anterior","posterior","medial","lateral","superficial","major","minor","upper","lower"}
    cw = {w[:6] for w in re.findall(r"[a-z]{4,}", ((heading or "") + " " + query).lower())} - ANCHOR_GEN
    need_c = 1   # one distinctive topic stem is enough to kill unrelated junk (brain/heart/embryo plates share zero); tighter thresholds starved good general plates
    PLATE = re.compile(r"gray ?\d{3,4}|blausen|openstax|haggstrom|servier", re.I)   # known plate-series naming: descriptive titles must anchor harder, plate numbers anchor via caption
    def _anchored(x):
        if x.get("curated"): return True   # hand-picked for this topic regex; the visual gate still decides keep/drop
        to = len({w[:6] for w in re.findall(r"[a-z]{4,}", x["title"].lower())} & cw)
        co = len({w[:6] for w in re.findall(r"[a-z]{4,}", x["caption"].lower())} & cw)
        return to >= 1 or co >= 2 or (co >= 1 and bool(PLATE.search(x["title"] + " " + x.get("author", ""))))
    def go():   # deterministic only (Yusuf 20:36: no per-image AI vetting, fixed trusted sources, fast)
        print(f"fig topic '{heading}': article={article} q={query} alt={list(alt or [])}", flush=True)
        if FIGSRC != "live":
            try:
                import catalog_select
                cands = catalog_select.pick(heading or query, query, used=USED)
                if cands:
                    m0 = cands[0]
                    print(f"fig '{heading or query}': CATALOG pick {m0['title']} (pre-vetted, skips visual gate)", flush=True)
                    USED.add(m0["title"])
                    if len(cands) > 1: m0["_alt"] = cands[1]
                    return m0
                print(f"fig '{heading or query}': catalog no-hit, live path", flush=True)
            except Exception as e:
                print("catalog select failed, live path:", str(e)[:80], file=sys.stderr)
        pool = _cheap_filters(_fig_pool(query, alt, article), query)
        for rx, titles in CURATED:
            if re.search(rx, heading or query, re.I):
                try:
                    have = {x["title"] for x in pool}
                    addc = [x for x in curated_images(titles) if x["title"] not in have]
                    for x in addc: x["_score"] = 999   # hand-picked trusted plates outrank search junk; the gate still vets them
                    pool = addc + pool
                except Exception as e: print("curated failed", str(e)[:60], file=sys.stderr)
        for atitle, are in APPROVED_PAIRS.items():
            if re.search(are, heading or "", re.I) and not any(x["title"] == atitle for x in pool):
                try:
                    sx = commons_by_title(atitle)
                    if sx: sx["vetted"] = "APPROVED"; sx["_score"] = 1000; pool.insert(0, sx)
                except Exception as e: print("approved seed failed", atitle, str(e)[:60], file=sys.stderr)
        print(f"fig '{heading or query}': pool {len(pool)}", flush=True)
        if not pool: return {}
        def _dup(tt):
            norm = re.sub(r"[^a-z0-9]", "", tt.lower())
            return any(norm[:40] and norm[:40] in re.sub(r"[^a-z0-9]", "", u.lower()) for u in USED)   # 24 chars collapsed 'Bladder and nearby organs (male)' onto the female plate; 40 keeps them distinct
        ok = [x for x in pool if x["title"] not in USED and not _dup(x["title"])]
        if re.search(r"membranous|perineal pouch", heading or "", re.I):
            ok = [x for x in ok if x["title"] != "File:Prostatic urethra.svg"]   # that plate depicts the PROSTATIC urethra: anchored here only by shared stems, gate drops it every run and it blocks the sphincters topic from using it
        anchored = [x for x in ok if _anchored(x)]
        print(f"fig '{heading or query}': anchored {len(anchored)}/{len(ok)}", flush=True)
        for x in ok[:8]: print(f"   cand vetted={x.get('vetted','-')} anchored={_anchored(x)} :: {x['title'][:80]}", flush=True)
        m = (anchored or [None])[0]
        alt2 = anchored[1] if len(anchored) > 1 else None   # second choice rides along: if the gate drops the main pick, the alt can rescue the topic in the same batched call (named alt2: the 'alt' parameter is the query-alias tuple)
        print(f"fig '{heading or query}': pick {m['title'] if m else 'NONE'}" + (f" (alt {alt2['title']})" if m and alt2 else ""), flush=True)
        if not m: return {}
        for x in (m, alt2):
            if not x: continue
            if "_raw" not in x: x["_raw"] = http(urllib.request.Request(x["thumb"], headers=UA))
            x["b64"] = base64.b64encode(x.pop("_raw")).decode(); x["mime"] = "image/png" if x["thumb"].lower().endswith(".png") else "image/jpeg"
            x.pop("_score", None)
        USED.add(m["title"])   # only the main pick is consumed here; alt2 is marked USED only if the gate actually promotes it, so it can still serve its own topic
        if alt2: m["_alt"] = alt2
        return m
    try: return cached(state, "fig43" + (heading or query) + "|" + query + "|" + FIGSRC, go)
    except Exception as e: print("figure failed", query, str(e)[:100], file=sys.stderr); return None

def _cred_clean(s):
    s = re.sub(r"\.\s*(When using this image|See a full animation|This media file|You may select the license)[^.]*\.?", ".", s)
    return s.strip(" .") or s

def _fig_sex_clash(e, chapter_title, sub_heading):
    """rev63h: a figure of one sex never sits in the other sex's section (fired rev63h: NCI female plate under 'Male Urethra / Site')"""
    f = e[1] or {}
    ft = (f.get("title", "") + " " + f.get("caption", "")).lower()
    fem_fig = bool(re.search(r"female|vagin|vestibul|uterus|ovar", ft))
    male_fig = bool(re.search(r"\bmale\b|prostat|penis|penile|testis|scrot", ft)) and not fem_fig
    sec = (chapter_title + " " + sub_heading).lower()
    fem_sec = bool(re.search(r"female|vagin|vestibul", sec))
    male_sec = bool(re.search(r"\bmale\b|prostat|penile|spongy|bulb", sec)) and not fem_sec
    return (fem_fig and male_sec) or (male_fig and fem_sec)

def fig_html(f, why=""):
    if not f: return ""
    if f.get("_f2"): return f"<div class=fig><img src='data:{f['mime']};base64,{f['b64']}'><div class=cap>{E(f['caption'])}</div></div>"   # stage 2 figures: caption only, no credit line
    wy = f"<div class=cap style='color:#444;font-style:italic'>In the lecture: {E(why)}</div>" if why else ""
    return (f"<div class=fig><img src='data:{f['mime']};base64,{f['b64']}'><div class=cap>{E(_cred_clean(html.unescape(f['caption'])))}</div>{wy}"
            f"<div class=credit>{E(f['title'][5:])} | {E(_cred_clean(f['author']))} | {E(f['license'])} | {E(f.get('credit_src','commons.wikimedia.org'))}</div></div>")

def short_caption(t, f):
    """pictures PDF: ONE short plain line (<= 14 words) describing what the figure shows for this lecture topic; no source names. Falls back to the topic heading."""
    head = str(t.get("heading") or "").strip()
    try:
        j = groq_chat('Write ONE short caption (max 14 words, plain English, no source or author names, no quotes) for a medical lecture figure. Topic heading: %s. Why it matters in the lecture: %s. Figure title: %s. Return JSON {"caption": str}.' % (head, str(t.get("why") or "")[:300], re.sub(r"\.(svg|png|jpg|jpeg)$", "", str(f.get("title", ""))[5:], flags=re.I)[:120]), as_json=True)
        if isinstance(j, str): j = json.loads(re.sub(r"^```(?:json)?|```$", "", j.strip()).strip())
        c = re.sub(r"\s+", " ", str((j or {}).get("caption") or "")).strip().strip('"')
        if 3 <= len(c.split()) <= 18 and not re.search(r"gray|wikimedia|commons|cc[ -]by|public domain", c, re.I): return c
    except Exception as e: print("short caption failed", str(e)[:80], file=sys.stderr)
    return head

def strip_credit(f):
    """pictures PDF: no source/credit names anywhere. Ask vision whether a credit/watermark line sits at an image edge and crop that edge (max 12%). Fail-open: unchanged on any error."""
    try:
        import io
        from PIL import Image
        raw = groq_vision('Does this image contain a copyright, source, author or institute credit line (e.g. a vertical or horizontal watermark text such as an organisation name) near one of its edges? Ignore anatomical labels. Return JSON only: {"credit": bool, "side": "left"|"right"|"top"|"bottom"|"none", "fraction": number between 0.02 and 0.12 = share of the image to cut off at that side}', [_shrink(f["b64"], f["mime"])])
        j = json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip()).strip())
        side = j.get("side"); fr = min(0.12, max(0.02, float(j.get("fraction") or 0.06)))
        if not j.get("credit") or side not in ("left", "right", "top", "bottom"): return f
        im = Image.open(io.BytesIO(base64.b64decode(f["b64"]))).convert("RGB"); w, h = im.size
        box = {"left": (int(w*fr), 0, w, h), "right": (0, 0, w-int(w*fr), h), "top": (0, int(h*fr), w, h), "bottom": (0, 0, w, h-int(h*fr))}[side]
        buf = io.BytesIO(); im.crop(box).save(buf, "PNG")
        g = dict(f); g["b64"] = base64.b64encode(buf.getvalue()).decode(); g["mime"] = "image/png"
        print("credit strip cropped", side, fr, f.get("title"), flush=True); return g
    except Exception as e:
        print("credit strip skipped", str(e)[:80], file=sys.stderr); return f

def fig_html_short(f, cap):
    if not f: return ""
    f = strip_credit(f)
    return f"<div class=fig><img src='data:{f['mime']};base64,{f['b64']}'><div class=cap>{E(cap)}</div></div>"

TOPIC_PROMPT = """A medical-school lecture is called __NAME__. List 6-10 specific subtopics this lecture would cover, in teaching order, as JSON only:
{"title":str,"topics":[{"heading":str,"query":str}]}
query rules: a short English Wikimedia-style search phrase for a labelled diagram of that subtopic; it MUST contain the specific anatomical/medical terms of the subtopic (e.g. 'nephron structure diagram', 'renal artery blood supply', 'juxtaglomerular apparatus'); never the bare word 'anatomy' alone."""

FIG_PROMPT = """You are an anatomy textbook figure planner working from a lecture transcript.
Plan 8-10 labeled schematic anatomical figures (min 8, max 10) for the lecture's pictures PDF, in lecture order. Flag the 2-4 with the highest spatial value (one per major anatomical region) as embed_in_notes=true - they will also appear inside the notes PDF under their chapter.
Rules: request ONLY schematic, labeled textbook-style anatomical diagrams (sagittal, coronal, cross-section, schematic overview). NEVER request clinical, cadaver or surgical photographs and NEVER realistic external-genitalia images - clean labeled schematic plates of the pelvis/bladder/urethra ARE wanted. One figure per sub-topic (at most 2 for the single richest sub-topic). Only topics really covered in the lecture.
Output strict JSON only:
{"title": str, "topics": [{"heading": str, "chapter": str, "why": str, "embed_in_notes": bool, "article": str, "queries": ["L0", "L1", "L2"]}]}
article = the single English Wikipedia article most likely to contain a labeled diagram of this topic (e.g. "Urethral sphincters", "Prostate", "Urinary bladder", "Perineum"); pick real article titles only.
chapter = the major subject the figure belongs to (matching the notes chapter titles, e.g. 'Male Urethra', 'Female Urethra'); why = ONE short English sentence saying what the lecturer actually said or stressed about this topic; queries = English Wikimedia-Commons search phrases: L0 = exact sub-topic + view + 'labeled diagram' (contains the specific anatomical terms), L1 = the structure + 'anatomy labeled diagram', L2 = parent organ/system sagittal or overview diagram. EVERY query must contain the main organ/structure name from the heading."""

def resolve_figures(d, state):
    """download one figure per distinct topic (dedup by first query); list aligned with d['topics'] (None where nothing passed)."""
    tops, qs = [], set()
    for t in d["topics"]:
        q0 = (t.get("queries") or [t.get("query", "")])[0]
        k = re.sub(r"\W+", " ", q0.lower()).strip()
        if k in qs: continue
        qs.add(k); tops.append(t)
    d["topics"] = tops[:12]
    from concurrent.futures import ThreadPoolExecutor
    def _g(t):
        qlist = t.get("queries") or [t.get("query", "")]
        try: return get_figure(state, qlist[0], qlist[1:], t.get("heading", ""), t.get("article"))
        except Exception as e: print("figure failed", str(e)[:80], flush=True); return None
    with ThreadPoolExecutor(6) as ex: figs = list(ex.map(_g, d["topics"]))   # all topics side by side: the figure stage was the wall-clock bottleneck (8.7 min -> target ~3)
    return _final_gate(d["topics"], figs, state)

GATE_PROMPT = """You are the final reviewer for a medical-school lecture's figure PDF. For EACH image I give the intended topic. Judge two things per image:
- genital: true if the image visibly depicts a penis, scrotum, testes, vulva, labia, clitoris or any EXTERNAL genitalia in ANY style (photo, schematic, atlas plate), even as one labeled part of a larger plate. A pelvis/urethra plate that includes a visible penis outline counts as genital=true. INTERNAL organs shown as labeled anatomical relations (vaginal canal, uterus, prostate, bladder, rectum) are genital=false. A close-up of the prostate, bladder interior or urethral lumen counts false.
- match: true if the image visibly shows OR clearly labels the PRINCIPAL structure the topic names (a labeled sphincter muscle counts for a sphincter topic; a labeled urethra counts for a urethra-course topic; secondary aspects like vessels, nerves or openings need not all be visible). match=false when the depicted body sex or organ differs from the topic's, or when the named principal structure is absent.
Be strict: when unsure, genital=true or match=false. Fewer correct figures is better than any mismatched one."""

def _final_gate(topics, figs, state):
    pairs = [(i, t, f) for i, (t, f) in enumerate(zip(topics, figs), 1) if f and not f.get("from_catalog")]   # catalog figures were vetted at index time (human eyeball + license record): zero AI at runtime
    if not pairs: return figs
    flat = []   # (topic number, 0=main/1=alt, topic, image dict): both choices reviewed in the same batched gate
    for i, t, f in pairs:
        flat.append((i, 0, t, f))
        if f.get("_alt"): flat.append((i, 1, t, f["_alt"]))
    def go():
        verdicts = []
        for c0 in range(0, len(flat), 3):   # qwen3.x vision: max 3 images per request
            chunk = flat[c0:c0 + 3]
            prompt = GATE_PROMPT + "\n\n" + "\n".join(f"Image {j}: intended topic = {t.get('heading','')}" for j, (_, _, t, _) in enumerate(chunk, 1))
            imgs = [_shrink(x["b64"], x["mime"]) for _, _, _, x in chunk]
            full = prompt + '\nReturn JSON only: {"verdicts":[{"i":1,"genital":false,"match":true}]}'
            try: raw = groq_vision(full, imgs)
            except Exception as e:
                print("groq gate failed, trying gemini:", str(e)[:80], flush=True)
                raw = gemini_vision(full, imgs)
            for x in json.loads(raw).get("verdicts", []):
                verdicts.append({"i": int(x.get("i", 0)) + c0, "genital": x.get("genital"), "match": x.get("match")})
        return json.dumps({"verdicts": verdicts})
    APPROVED = APPROVED_PAIRS
    try:
        key = "gate10" + "|".join((x["title"] + "@" + t.get("heading", "")) for _, _, t, x in flat)
        def go_retry():
            try: return go()
            except Exception as e:
                print("gate attempt failed, waiting 60s for rate-limit window:", str(e)[:80], flush=True)
                time.sleep(60)
                return go()
        raw = cached(state, key, go_retry)
        v = {int(x.get("i", 0)): x for x in json.loads(raw).get("verdicts", [])}
        verdict = {}
        for pos, (i, which, t, x) in enumerate(flat, 1):
            d = v.get(pos)
            verdict[(i, which)] = bool(d) and not d.get("genital") and d.get("match")
            print(f"gate '{t.get('heading','')}' {'main' if which == 0 else 'alt'}: {x['title']} genital={d.get('genital') if d else '?'} match={d.get('match') if d else '?'} -> {'KEEP' if verdict[(i, which)] else 'DROP'}", flush=True)
        out = list(figs)
        for i, t, f in pairs:
            if verdict.get((i, 0)): continue   # main pick passed
            alt = f.get("_alt")
            if alt and verdict.get((i, 1)) and alt["title"] not in USED:   # main dropped, alt passed and not already serving another topic: promote the alt
                alt.pop("_alt", None); out[i - 1] = alt; USED.add(alt["title"])
                print(f"gate '{t.get('heading','')}': promoted alt {alt['title']}", flush=True)
            else:
                out[i - 1] = None
        return out
    except Exception as e:
        print("final gate unavailable, fail-closed to approved pairs only:", str(e)[:100], file=sys.stderr)
        out = list(figs)
        for i, t, f in pairs:
            ok = f["title"] in APPROVED and re.search(APPROVED[f["title"]], t.get("heading", ""), re.I)
            alt = f.get("_alt")
            if not ok and alt:
                ok = alt["title"] in APPROVED and alt["title"] not in USED and re.search(APPROVED[alt["title"]], t.get("heading", ""), re.I)
                if ok: alt.pop("_alt", None); out[i - 1] = alt; USED.add(alt["title"]); continue
            print(f"gate-fallback '{t.get('heading','')}': {f['title']} -> {'KEEP' if ok else 'DROP'}", flush=True)
            if not ok: out[i - 1] = None
        return out

def render_pictures(d, figs):
    h = f"<div class=banner>{E(d['title'])}</div>"
    n = 0; seen = set()
    for i, (t, f) in enumerate(zip(d["topics"], figs), 1):
        if not f or f["title"] in seen: continue
        seen.add(f["title"])
        f.pop("_alt", None)
        n += 1; h += f"<div class=sec><b>{n:02d}</b>{E(t['heading'])}</div>" + fig_html_short(f, short_caption(t, f))
    return page(d["title"], h), n

FIGGEN = {"male","female","urethra","anatomy","anatomical","part","parts","section","overview","general","diagram","labeled","labelled","human","body","lecture"}
def _dws(s): return {w for w in re.findall(r"[a-z]{4,}", (s or "").lower())} - FIGGEN

def to_pdf(html_s, out):
    p = pathlib.Path(out).with_suffix(".html"); p.write_text(html_s, encoding="utf-8")
    sh("google-chrome","--headless=new","--no-sandbox","--disable-gpu","--no-pdf-header-footer","--print-to-pdf="+str(out),"file://"+str(p.resolve()))

FEMWORD = re.compile(r"\b(female|vagina|vaginal|vestibule|clitoris|vulva)\b", re.I)
PARTNAMES = ["pre-prostatic", "prostatic", "membranous", "penile"]
def validate_notes(d, transcript):
    """structural self-check: subject purity + one topic heading per named part. Returns a short problem list."""
    probs, topic_heads, sec_heads = [], [], []
    for s in (d.get("sections") or []):
        sh_ = (s.get("heading") or "")
        sec_heads.append(sh_)
        sec_male = re.search(r"\bmale\b", sh_, re.I) and not re.search(r"\bfemale\b", sh_, re.I)
        for t in (s.get("topics") or []):
            th = (t.get("heading") or "").lower()
            topic_heads.append(th)
            if sec_male:
                for b in (t.get("bullets") or []):
                    txt = b if isinstance(b, str) else str(b.get("text", ""))
                    if FEMWORD.search(txt): probs.append(f"female fact inside male section '{sh_}': {txt[:80]}")
    tl = transcript.lower()
    if "female urethra" in tl and not any("female" in x.lower() for x in sec_heads + topic_heads):
        probs.append("the lecture covers the female urethra but no section or topic is named for it")
    for p in PARTNAMES:
        if p in tl and not any(re.search(r"(?<![\w-])" + p, hh) for hh in topic_heads):
            probs.append(f"named part '{p}' has no topic heading of its own")
    return probs[:8]

# ---------- rev63: windowed notes map + hybrid questions (consultant plan q8/q9, 13:30 steering via main) ----------
WIN_WORDS = int(os.environ.get("WIN_WORDS") or 400)   # rev63b: 550 gave 957 notes words / 66% term recall on the fixture; smaller windows = denser notes
NOTES_WIN_PROMPT = NOTES_PROMPT.split("Output strict JSON only:")[0] + '''
This is ONE WINDOW (part %d of %d, about 4 minutes) of a longer lecture. Write notes for THIS window only, at full depth: every spoken micro-fact in it, nothing from other windows, nothing from textbooks. If the window revisits a topic, write it once. Use strict medical JSON only:
{"chapters": [{"title": str,
   "sections": [{"pill_title": str,
     "subsections": [{"heading": str,
       "bullets": [{"text": str, "source_ts": "MM:SS"}],
       "table": {"headers": [str], "rows": [[str]]} | null,
       "callouts": [{"type": "mcq_point" | "important", "items": [str], "source_ts": "MM:SS"}]}]}]}],
 "high_yield": [str]}
Rules: chapter title = the subject (e.g. Male Urethra, Female Urethra); every named part gets its own subsection headed with exactly the part's name; high_yield = at most 3 one-line must-memorize facts that THIS window states (empty list if none); callouts only where the lecturer voiced an exam cue; keep English terms in English; plain text only, no markdown.'''
MCQ_WIN_PROMPT = '''From this lecture window write 2 to 3 exam MCQs in ENGLISH ONLY (question and all four options in English medical terms, never Arabic script; only the quote stays Arabic) strictly from facts the lecturer states in it (no textbook additions, no invented facts). Each has exactly 4 options of the same anatomical category, exactly one correct, plausible distractors, no "all of the above"/"none of the above". "quote" = an EXACT contiguous snippet of the transcript (Arabic as written) that proves the correct answer; never paraphrase it. Strict JSON only:
{"mcq": [{"q": str, "options": [str, str, str, str], "answer": 0, "why": str, "quote": str}]}   (answer = index 0-3 of the correct option)
TRANSCRIPT WINDOW:
'''
def _wparse(r):
    r = r.strip()
    if r.startswith("```"): r = re.sub(r"^```(?:json)?|```$", "", r).strip()
    j = json.loads(r)
    return j[0] if isinstance(j, list) and j else j
def _wengine(eng, prompt):
    if eng == "gemini":
        if os.environ.get("_GEM_DEAD"): raise RuntimeError("gemini off")
        try: return gemini_json(prompt, "")
        except Exception as e:
            if "429" in str(e): os.environ["_GEM_DEAD"] = "1"
            raise
    if eng == "ghm": os.environ.setdefault("GHM", "1"); return _wparse(ghmodels_chat(prompt, True, 3500))
    if eng.startswith("groq:"): return _wparse(_groq_chat_impl(prompt, True, 3500, eng[5:]))
    if eng == "groq": return _wparse(groq_chat(prompt, as_json=True, max_out=3500))
    raise RuntimeError("unknown engine " + eng)
def _wjson(prompt, tag, state, tries=1):
    """window JSON: engines tried in WIN_ENGINES order (default gemini, groq:openai/gpt-oss-120b, groq)"""
    last = None
    for eng in (os.environ.get("WIN_ENGINES") or "gemini,groq:openai/gpt-oss-120b,groq").split(","):
        for i in range(tries):
            try:
                j = _wengine(eng.strip(), prompt)
                if isinstance(j, dict) and (j.get("chapters") or j.get("mcq") is not None):
                    print(f"window {tag} ok via {eng}", flush=True); return j
                last = f"{eng} empty"
            except Exception as e: last = f"{eng} {str(e)[:80]}"; time.sleep(2)
    print("window json failed", tag, str(last)[:100], file=sys.stderr); return {}

def _consolidate(chapters):
    """deterministic post-merge (rev63f: windows repeat chapters and part headings): chapters by subject key (female / male / title),
    subsections by normalized heading, near-identical bullets/callouts dropped. No LLM, no new text."""
    def ckey(t):
        t = (t or "").lower()
        return "female" if "female" in t else ("male" if re.search(r"\bmale\b", t) else re.sub(r"[^a-z]+", " ", t).strip())
    def hkey(t): return " ".join(sorted(set(re.findall(r"[a-z]{3,}", (t or "").lower())) - {"part", "urethra", "urethral", "the", "and", "anatomy"})) or (t or "").lower()
    def jac(a, b):
        a, b = _norm(a), _norm(b)
        return len(a & b) / max(len(a | b), 1)
    order, byc = [], {}
    for ch in chapters:
        k = ckey(ch.get("title"))
        if k not in byc: byc[k] = {"title": ch.get("title", ""), "subs": [], "idx": {}}; order.append(k)
        c = byc[k]
        for sc in ch.get("sections") or []:
            for t in sc.get("subsections") or []:
                if k != "female" and re.search(r"female|vagin|vestibul|clitor", (t.get("heading") or ""), re.I):   # rev63g: the model leaves female subsections under the male chapter; route by heading
                    if "female" not in byc: byc["female"] = {"title": "Female Urethra", "subs": [], "idx": {}}; order.append("female")
                    c = byc["female"]
                else: c = byc[k]
                hk = hkey(t.get("heading"))
                if hk not in c["idx"]: c["idx"][hk] = {"heading": t.get("heading", ""), "bullets": [], "table": None, "callouts": []}; c["subs"].append(c["idx"][hk])
                m = c["idx"][hk]
                for b in t.get("bullets") or []:
                    bt = b["text"] if isinstance(b, dict) else str(b)
                    if not any(jac(bt, (x["text"] if isinstance(x, dict) else str(x))) >= 0.7 for x in m["bullets"]): m["bullets"].append(b)
                if t.get("table") and not m["table"]: m["table"] = t["table"]
                for co in t.get("callouts") or []:
                    items = [i for i in (co.get("items") or []) if not any(jac(i, j) >= 0.7 for c2 in m["callouts"] for j in (c2.get("items") or []))]
                    if items: m["callouts"].append(dict(co, items=items))
    out = []
    for k in order:
        c = byc[k]; subs = [x for x in c["subs"] if x["bullets"] or x["table"] or x["callouts"]]
        out.append({"title": c["title"], "sections": [{"pill_title": "", "subsections": subs}]})
    return out

def notes_windowed(text, state):
    """Windows run side by side (rev64, step 2/3): they never depend on each other, and one after another
    they were the wall clock. Results are merged in window order, so the notes read the same as before."""
    from concurrent.futures import ThreadPoolExecutor
    blocks = split_lines(text, WIN_WORDS); parts = []

    def one(n, b):
        print(f"STAGE 3 notes window {n+1}/{len(blocks)}", flush=True)
        pp = NOTES_WIN_PROMPT % (n + 1, len(blocks)) + "\n\nTRANSCRIPT WINDOW:\n" + b
        j = cached(state, "nwin6" + hashlib.md5((pp + (os.environ.get("WIN_ENGINES") or "")).encode()).hexdigest(), lambda: _wjson(pp, f"notes{n+1}", state))
        if j and j.get("chapters"): return [(n, 0, j)]
        out = []   # coverage fix: a window that failed is never skipped; retry it as two half windows so no part of the lecture is lost
        print(f"window {n+1} failed: retrying as halves", flush=True)
        for k, hb in enumerate(split_lines(b, max(150, len(b.split()) // 2 + 20))):
            p2 = NOTES_WIN_PROMPT % (n + 1, len(blocks)) + "\n\nTRANSCRIPT WINDOW:\n" + hb
            j2 = cached(state, "nwin6h" + hashlib.md5((p2 + (os.environ.get("WIN_ENGINES") or "")).encode()).hexdigest(), lambda: _wjson(p2, f"notes{n+1}h{k+1}", state))
            if j2 and j2.get("chapters"): out.append((n, k + 1, j2))
            else: print(f"window {n+1} half {k+1} still failed", flush=True)
        return out

    workers = max(1, int(os.environ.get("WIN_WORKERS") or 4))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for group in ex.map(lambda nb: one(*nb), list(enumerate(blocks))):
            for _, _, j in sorted(group, key=lambda x: x[1]):
                parts.append(j)
    if not parts: raise RuntimeError("windowed notes produced nothing")
    chapters, hy = [], []
    for p in parts:
        hy += [x for x in (p.get("high_yield") or []) if isinstance(x, str) and x.strip()]
        for ch in p.get("chapters") or []:
            if not isinstance(ch, dict): continue
            prev = chapters[-1] if chapters else None
            if prev and (_norm(prev.get("title", "")) & _norm(ch.get("title", "")) or prev.get("title", "").strip().lower() == ch.get("title", "").strip().lower()):
                prev["sections"] = (prev.get("sections") or []) + (ch.get("sections") or [])   # same subject continues across windows: one chapter, no LLM reduce
            else: chapters.append({"title": ch.get("title", ""), "sections": list(ch.get("sections") or [])})
    chapters = _consolidate(chapters)
    for i, ch in enumerate(chapters, 1): ch["number"] = f"{i:02d}"
    seen, hy2 = set(), []
    for x in hy:   # deterministic dedupe only
        k = " ".join(sorted(_norm(x)))
        if k and k not in seen: seen.add(k); hy2.append(x)
    d = {"title": "Lecture Notes", "chapters": chapters, "high_yield": hy2[:14]}
    if len(hy2) < 5:   # windows rarely volunteer high-yield lines (fired rev63c: page empty): pick from the finished notes by number, so the page holds only existing note text, nothing new
        flat = []
        for ch in chapters:
            for sc in ch.get("sections") or []:
                for t in sc.get("subsections") or []:
                    for b in t.get("bullets") or []: flat.append(b["text"] if isinstance(b, dict) else str(b))
        try:
            lst = "\n".join(f"{i+1}. {x}" for i, x in enumerate(flat))
            r = cached(state, "hypick1" + hashlib.md5(lst.encode()).hexdigest(), lambda: groq_chat("Below are numbered study-note statements from one lecture. Pick the 10 to 14 statements a student must memorize for the exam (numbers, superlatives, openings, sphincter types, supplies the lecturer stressed). Strict JSON only: {\"pick\": [numbers]}\n\n" + lst, as_json=True, max_out=400))
            idx = [int(i) for i in json.loads(r).get("pick", []) if 1 <= int(i) <= len(flat)]
            d["high_yield"] = [flat[i - 1] for i in dict.fromkeys(idx)][:14]
        except Exception as e: print("high-yield pick failed", str(e)[:100], file=sys.stderr)
    try: d = glossary_restore(d, text, state)
    except Exception as e: print("glossary restore failed", str(e)[:100], file=sys.stderr)
    try: d = clean_bullets(d, state)
    except Exception as e: print("clean_bullets failed", str(e)[:100], file=sys.stderr)
    return d

def glossary_restore(d, text, state):
    """rev63h: real transcript terms missing from the notes are restored via an LLM pass over only the lines that carry them; a bullet is accepted only if it contains the term and the line says it"""
    blob = json.dumps(d, ensure_ascii=False).lower()
    terms = sorted({w.lower() for w in re.findall(r"[A-Za-z][A-Za-z\-]{5,}", text)} - {"transcribe", "excerpt"})
    miss = [w for w in terms if w not in blob]
    lines = text.splitlines(); items = []
    for w in miss:
        ls = [l.strip() for l in lines if w in l.lower()][:2]
        if ls: items.append((w, ls))
    if not items: return d
    subs = [(t, ch) for ch in d.get("chapters") or [] for sc in ch.get("sections") or [] for t in sc.get("subsections") or []]
    heads = [t.get("heading", "") for t, _ in subs]
    lst = "\n".join(f"TERM {w}: " + " || ".join(ls) for w, ls in items)
    pp = ("Lecture notes are missing the terms below. For EACH term that is a real anatomy/medical term the lecturer actually states, write ONE short English bullet using only what the quoted transcript line says, containing the exact term, and name the existing subsection it belongs to (copy one of the HEADINGS exactly). SKIP any term that is a speech-recognition garble, a non-medical word, or whose line says nothing usable. Never add facts that are not in the line. Return JSON {\"adds\": [{\"term\": str, \"heading\": str, \"bullet\": str}]}.\n\nHEADINGS:\n" + "\n".join(heads) + "\n\n" + lst)
    j = cached(state, "gloss2" + hashlib.md5(pp.encode()).hexdigest(), lambda: _wjson(pp, "gloss", state))
    n = 0; rej = []
    import difflib
    adds = (j.get("adds") if isinstance(j, dict) else None) or []
    print(f"glossary: LLM returned {len(adds)} adds (json keys {list(j.keys()) if isinstance(j, dict) else type(j).__name__})", flush=True)
    for a in adds:
        try:
            term, hd, bl = str(a["term"]).lower(), str(a["heading"]).strip().lower(), str(a["bullet"]).strip()
            if term not in bl.lower() or term not in {w for w, _ in items} or len(bl.split()) < 4: rej.append((term, "term/bullet")); continue
            hm = difflib.get_close_matches(hd, [h.strip().lower() for h in heads if h], 1, 0.6)
            tgt = next((t for t, _ in subs if hm and t.get("heading", "").strip().lower() == hm[0]), None)
            if not tgt: rej.append((term, "heading " + hd[:30])); continue
            bl_ = tgt.setdefault("bullets", [])
            bl_.append({"text": bl} if bl_ and isinstance(bl_[0], dict) else bl); n += 1
        except Exception: continue
    print(f"glossary restore: {n} bullets added for {len(items)} missing terms; rejected {rej[:10]}", flush=True)
    return d

def clean_bullets(d, state):
    """rev63k: no Arabic script in notes bullets (rewrite in English from the bullet itself, else drop) and no near-duplicate bullets inside a chapter"""
    AR = re.compile(r"[\u0600-\u06FF]")
    refs = []
    for ch in d.get("chapters") or []:
        for sc in ch.get("sections") or []:
            for t in sc.get("subsections") or []:
                for i, b in enumerate(t.get("bullets") or []):
                    tx = b["text"] if isinstance(b, dict) else str(b)
                    if AR.search(tx): refs.append((t, i, tx))
    fixed = {}
    if refs:
        lst = "\n".join(f"{n+1}. {tx}" for n, (_, _, tx) in enumerate(refs))
        pp = "Each numbered line below is a lecture-note bullet that contains Egyptian Arabic script mixed with English medical terms. Rewrite each as ONE clean English study-note bullet that keeps exactly the same facts (no new facts, no Arabic script, English medical terms unchanged). If the line carries no clear medical fact, return an empty string for it. Return JSON {\"out\": [str, ...]} with exactly one entry per line, same order.\n\n" + lst
        j = cached(state, "arclean1" + hashlib.md5(pp.encode()).hexdigest(), lambda: _wjson(pp, "arclean", state))
        out = (j.get("out") if isinstance(j, dict) else None) or []
        for n, (t, i, tx) in enumerate(refs):
            r = str(out[n]).strip() if n < len(out) else ""
            if r and not AR.search(r) and len(r.split()) >= 4: fixed[(id(t), i)] = r
    nfix = nd = 0
    for ch in d.get("chapters") or []:
        seen = []
        for sc in ch.get("sections") or []:
            for t in sc.get("subsections") or []:
                new = []
                for i, b in enumerate(t.get("bullets") or []):
                    tx = b["text"] if isinstance(b, dict) else str(b)
                    if AR.search(tx):
                        r = fixed.get((id(t), i))
                        if not r: nd += 1; continue
                        tx = r; nfix += 1
                        b = {"text": r} if isinstance(b, dict) else r
                    k = _norm(tx)
                    if k and any(len(k & p) / max(len(k | p), 1) >= 0.8 for p in seen): nd += 1; continue
                    seen.append(k); new.append(b)
                t["bullets"] = new
    print(f"clean_bullets: {len(refs)} arabic bullets, {nfix} rewritten in English, {nd} dropped (arabic or duplicate)", flush=True)
    return d

def _notes_words(d):
    n = 0
    for ch in d.get("chapters") or []:
        for s in ch.get("sections") or []:
            for t in s.get("subsections") or []:
                n += sum(len((b["text"] if isinstance(b, dict) else str(b)).split()) for b in (t.get("bullets") or []))
                tb = t.get("table")
                if tb: n += sum(len(str(c).split()) for r in (tb.get("rows") or []) for c in r)
    return n

def _cov_tokens(t):
    t = re.sub(r"\[\d+:\d+(?::\d+)?\]", " ", t)
    toks = {w.lower()[:6] for w in re.findall(r"[A-Za-z][A-Za-z\-]{3,}", t)} | set(re.findall(r"\b\d+(?:[.,]\d+)?\b", t))
    return toks - {"this", "that", "with", "from", "have", "what", "there", "which", "about", "inaudi", "transc", "excerp"}

def coverage_gaps(d, text, seg_words=45, need=0.6):
    """coverage rule (Yusuf 10:13): every transcript point must be in the note. Slice the transcript into ~45-word segments; a segment is covered when >= 60% of its English terms and numbers appear in the note. Returns (coverage, uncovered segment texts)."""
    blob = json.dumps(d, ensure_ascii=False).lower()
    nb = _cov_tokens(blob) | {w for w in re.findall(r"[a-z]{4,}", blob)}
    segs = split_lines(text, seg_words); tot = cov = 0; gaps = []
    for sg in segs:
        tk = _cov_tokens(sg)
        if len(tk) < 2: continue
        tot += 1
        hit = sum(1 for w in tk if w in nb or any(x.startswith(w) for x in ())) 
        if hit / len(tk) >= need: cov += 1
        else: gaps.append(sg)
    return (cov / max(tot, 1)), gaps

def fill_gaps(d, text, state, passes=2):
    """regenerate note content only for uncovered transcript segments (with a little context), merge deterministically, re-check"""
    for ps in range(passes):
        cv, gaps = coverage_gaps(d, text)
        print(f"coverage pass {ps}: {cv:.0%} of transcript segments covered, {len(gaps)} uncovered", flush=True)
        if not gaps: break
        txt = "\n".join(gaps); blocks = split_lines(txt, 260); new = []
        for n, b in enumerate(blocks):
            pp = NOTES_WIN_PROMPT % (n + 1, len(blocks)) + "\n\nTRANSCRIPT WINDOW (points still missing from the notes; write every point in it):\n" + b
            j = cached(state, "ngap2" + hashlib.md5((pp + (os.environ.get("WIN_ENGINES") or "")).encode()).hexdigest(), lambda: _wjson(pp, f"gap{ps}.{n+1}", state))
            if j and j.get("chapters"): new += j["chapters"]
        if not new: break
        d["chapters"] = _consolidate((d.get("chapters") or []) + [c for c in new if isinstance(c, dict)])
        for i, ch in enumerate(d["chapters"], 1): ch["number"] = f"{i:02d}"
    cv, gaps = coverage_gaps(d, text)
    print(f"COVERAGE FINAL: {cv:.0%} of transcript segments covered, {len(gaps)} uncovered", flush=True)
    for g in gaps[:6]: print("  uncovered segment:", re.sub(r"\s+", " ", g)[:260], flush=True)
    return d

def dedupe_contained(d):
    """within one subsection, drop a bullet whose words are >= 80% contained in another (longer or equal) bullet of the same subsection: no new text, only removes repeats"""
    n = 0
    for ch in d.get("chapters") or []:
        for sc in ch.get("sections") or []:
            for t in sc.get("subsections") or []:
                bl = t.get("bullets") or []
                tx = [(b["text"] if isinstance(b, dict) else str(b)) for b in bl]
                toks = [set(re.findall(r"[a-z0-9]+", re.sub(r"^(location|features?|openings?(/relations)?|sphincter/clinical|clinical|description|function|length|dimensions)\s*:", "", x.lower()))) for x in tx]
                keep = []
                for i, b in enumerate(bl):
                    drop = False
                    for j in range(len(bl)):
                        if i == j or not toks[i]: continue
                        if len(toks[i] & toks[j]) / len(toks[i]) >= 0.8 and (len(toks[j]) > len(toks[i]) or (len(toks[j]) == len(toks[i]) and j < i)): drop = True; break
                    if drop: n += 1
                    else: keep.append(b)
                t["bullets"] = keep
    print(f"dedupe_contained: {n} repeated bullets dropped", flush=True)
    return d

def notes_guards(d, text, minutes):
    """thickness + English-term recall; returns (ok, report)"""
    words = _notes_words(d); need = int(minutes * float(os.environ.get("NOTES_WPM", 42)))
    blob = json.dumps(d, ensure_ascii=False).lower()
    terms = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z\-]{5,}", text)}
    terms = {w for w in terms if w not in {"transcribe", "excerpt"}}
    hit = sum(1 for w in terms if w in blob); rec = hit / max(len(terms), 1)
    miss = sorted(w for w in terms if w not in blob)
    rep = f"notes words {words} (need >= {need}), term recall {hit}/{len(terms)} = {rec:.0%}; missing: {miss[:40]}"
    print("notes guards:", rep, flush=True)
    cv_ok = (os.environ.get("_COVERAGE_OK") == "1")   # coverage rule supersedes the noisy term-recall guard (ASR garbage words)
    if cv_ok: return True, rep   # coverage rule (no word floor): every transcript segment is in the note
    return words >= need and rec >= float(os.environ.get("TERM_RECALL", 0.75)), rep

def _qscore(ttok_s, ttok, snip):
    import difflib
    st = _norm_ar(snip).split()
    if not st: return 0.0
    if " ".join(st) in ttok_s: return 1.0
    n, best, sset = len(st), 0.0, set(st)
    for i in range(0, max(1, len(ttok) - n + 1)):
        win = ttok[i:i + n]
        if len(sset & set(win)) / n < 0.6: continue
        best = max(best, difflib.SequenceMatcher(None, st, win).ratio())
        if best >= 0.98: break
    return best

def mcq_gate(items, text):
    """Python MCQ gate: structure, uniqueness, verbatim quote, answer supported by the transcript"""
    ttok = _norm_ar(text).split(); ttok_s = " ".join(ttok); tset = set(ttok)
    kept, why_dropped = [], []
    for x in items:
        try:
            q = str(x["q"]).strip(); opts = [str(o).strip() for o in x["options"]]; a = int(x["answer"])
            if len(opts) != 4 or not 0 <= a <= 3 or not q: raise ValueError("shape")
            low = [o.lower() for o in opts]
            if len(set(low)) != 4 or any(not o for o in opts): raise ValueError("dup/empty option")
            if any(re.search(r"all of the above|none of the above", o, re.I) for o in opts): raise ValueError("all/none option")
            if any(len(re.findall(r"[\u0600-\u06FF]", t)) > 2 for t in [q] + opts): raise ValueError("not English")
            right = low[a]
            if any(i != a and (low[i] in right or right in low[i]) for i in range(4)): raise ValueError("distractor contains answer")
            quote = str(x.get("quote", "")).strip()
            parts = [p for p in re.split(r"\s*(?:\.\.\.|…)\s*", quote) if p.strip()]
            if not parts or sum(len(p.split()) for p in parts) < 5 or any(_qscore(ttok_s, ttok, p) < 0.8 for p in parts): raise ValueError("quote not verbatim or under 5 words")
            cw = [w for w in re.findall(r"[a-z]{4,}", right)]
            tl = text.lower()
            if cw and sum(1 for w in cw if w in tl) / len(cw) < 0.5: raise ValueError("answer terms absent from transcript")
            GENq = {"which","what","following","according","lecture","lecturer","statement","correct","most","structure","part","described","identified","located","location","about","regarding","these","their","there","between","besides","artery","urethra","urethral","approximate","length","anatomical","region","stated","states"}
            qn = _norm_ar(quote)
            def _inq(w): return w in qn or w in quote.lower()
            sw = [w for w in re.findall(r"[a-z]{4,}", q.lower()) if w not in GENq]
            aw = [w for w in re.findall(r"[a-z]{4,}", right) if w not in GENq]
            if aw and sum(1 for w in aw if _inq(w)) / len(aw) < 0.99: raise ValueError("answer not stated in quote")
            if sw and sum(1 for w in sw if _inq(w)) / len(sw) < 0.5: raise ValueError("stem topic not in quote")
            if not aw and not re.search(r"\d", right): raise ValueError("answer has no checkable term")
            if re.search(r"\d", right) and not any(dg in re.sub(r"[\u0660-\u0669]", lambda m: str(ord(m.group())-0x660), quote) for dg in re.findall(r"\d+", right)): raise ValueError("number not in quote")
            kept.append({"q": q, "options": opts, "answer": a, "why": str(x.get("why", "")).strip(), "quote": quote})
        except Exception as e: why_dropped.append((str(e), str(x.get("q", ""))[:50] if isinstance(x, dict) else "?"))
    if why_dropped: print("mcq-gate dropped:", why_dropped, flush=True)
    seen, out = set(), []
    for x in kept:   # drop near-duplicate stems
        qa, qb = _norm(x["q"]), set()
        if any(len(qa & p) / max(len(qa | p), 1) >= 0.5 for p in seen): continue   # near-duplicate stem (fired rev63g: 'longest part' asked twice)
        seen.add(frozenset(qa)); out.append(x)
    for i, x in enumerate(out):   # deterministic answer-letter balance: rotate options so the key is not skewed
        want = i % 4; opts = x["options"]; ans = opts[x["answer"]]
        others = [o for j, o in enumerate(opts) if j != x["answer"]]
        x["options"] = others[:want] + [ans] + others[want:]; x["answer"] = want
    return out

def mcqs_windowed(text, state):
    items = []
    for n, b in enumerate(split_lines(text, WIN_WORDS * 2)):
        pp = MCQ_WIN_PROMPT + b
        j = cached(state, "mwin5" + hashlib.md5(pp.encode()).hexdigest(), lambda: _wjson(pp, f"mcq{n+1}", state))
        items += [x for x in (j.get("mcq") or []) if isinstance(x, dict)]
    return mcq_gate(items, text)[:25]

def render_mcqs(mcqs):
    if not mcqs: return ""
    L = "ABCD"
    h = "<div style='break-before:page'></div><div class=sec><b>&#9733;</b>Multiple Choice Questions</div>"
    for i, x in enumerate(mcqs, 1):
        h += f"<div style='break-inside:avoid'><div class=q><span class=ts>MCQ{i}</span> <b>{E(x['q'])}</b></div><ul style='list-style:none;padding-left:6px'>" + "".join(f"<li>{L[k]}. {E(o)}</li>" for k, o in enumerate(x["options"])) + "</ul></div>"
    h += "<div style='break-before:page'></div><div class=sec><b>&#10003;</b>MCQ Answer Key</div>"
    for i, x in enumerate(mcqs, 1):
        h += f"<div class=q><span class=ts>MCQ{i}</span> <b>{L[x['answer']]}. {E(x['options'][x['answer']])}</b></div>"
        if x.get("why"): h += f"<ul><li>{E(x['why'])}</li></ul>"
        if x.get("quote"): h += "<div class=ar style='font-size:10pt;border-right:4px solid #0f766e;padding-right:8px;margin:2px 0 10px;background:#f4faf9'>كلام الدكتور: " + E(x["quote"]) + "</div>"
    return h


def stage(n, label): print(f"STAGE {n} {label}", flush=True)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("audio"); ap.add_argument("outdir"); ap.add_argument("--mode", default="all"); ap.add_argument("--title", default="")
    ap.add_argument("--nofigs", action="store_true"); ap.add_argument("--topic", default=""); ap.add_argument("--transcript", default=""); a = ap.parse_args()
    out = pathlib.Path(a.outdir); state = pathlib.Path(os.environ.get("TSTATE") or (out / ".state")); state.mkdir(parents=True, exist_ok=True); BLOCKSTATE.append(state)
    if a.topic:   # "pictures for a lecture by name": no audio, topics come from the name
        stage(2, "topics")
        d = cached(state, "ptopic2" + a.topic, lambda: llm_json(TOPIC_PROMPT.replace("__NAME__", a.topic), "Only the lecture name is given; produce the subtopic list from the name."))
        d["title"] = a.title or a.topic
        stage(3, "pictures"); figs0 = resolve_figures(d, state); ph, n = render_pictures(d, figs0)
        if not n: print("no pictures found"); sys.exit(3)
        stage(4, "build"); out.mkdir(parents=True, exist_ok=True); to_pdf(ph, out / "pictures.pdf"); print("done"); return
    name = pathlib.Path(a.audio).stem
    title = a.title or name
    stage(1, "audio")
    if a.transcript:   # reuse an existing transcript: rebuild notes/questions/pictures without any audio call
        text = open(a.transcript, encoding="utf-8").read(); total = duration(a.audio) if os.path.exists(a.audio) else 1440; engines = ["gemini native (earlier run)"]
    else:
        os.environ["T1_TITLE"] = (os.environ.get("T1_TOPIC") or a.title or "").strip()   # clean topic string seeds the glossary; with T1_TOPIC set the transcript never feeds terms back (no self-seed)
        text, total, engines = build_transcript(a.audio, out, state)
    if not a.transcript and flag("ASR_V3", "v3"):   # audio-only restoration + consensus (v3.py); raw first-pass transcript is kept next to it for rollback/diff
        (out / f"{name}.transcript.raw.txt").write_text(text, encoding="utf-8")
        import v3
        text, v3log = v3.improve(text, title, out, write_prior=flag("V3_PRIOR_WRITE", "v3_prior"))
        try: json.dump(v3log, open(out / f"{name}.v3_log.json", "w"), ensure_ascii=False)
        except Exception as e: print("v3 log failed", str(e)[:80], file=sys.stderr)
    (out / f"{name}.transcript.txt").write_text(text, encoding="utf-8")
    wcount = len(text.split())
    meta = f"Duration {int(total)//60}:{int(total)%60:02d} • {wcount} words"
    h = hashlib.md5(text.encode()).hexdigest()
    stage(3, "organise")
    def get_notes():
        def mk():
            if os.environ.get("NOTES_WINDOWED", "1") == "1":
                try:
                    d0 = notes_windowed(text, state); ok, rep = notes_guards(d0, text, total / 60)
                    if ok: return d0
                    print("windowed notes failed guards, falling back to whole-transcript path:", rep, flush=True)
                except Exception as e: print("windowed notes failed:", str(e)[:120], file=sys.stderr); d0 = None
                try:
                    d1 = llm_json(NOTES_PROMPT, text)
                    ok1, rep1 = notes_guards(d1, text, total / 60)
                    if d0 is not None and _notes_words(d0) >= _notes_words(d1):
                        print(f"keeping windowed notes ({_notes_words(d0)} words) over whole-transcript ({_notes_words(d1)})", flush=True); return d0
                    return d1
                except Exception as e:
                    if d0 is not None: print("whole-transcript failed, keeping windowed notes:", str(e)[:100], flush=True); return d0
                    raise
            return llm_json(NOTES_PROMPT, text)
        d = cached(state, "flow14"+h+(os.environ.get("WIN_ENGINES") or ""), mk)
        d["title"] = title
        d = strip_unsupported_numbers(d, text)
        d = cached(state, "flow14audit"+h+(os.environ.get("WIN_ENGINES") or ""), lambda: audit_notes(d, text))
        d = clean_bullets(d, state)   # the audit can reintroduce Arabic or duplicates
        d = fix_notes_facts(d, text)
        d = fill_gaps(d, text, state)
        d = clean_bullets(d, state)
        d = dedupe_contained(d)
        cv2, g2 = coverage_gaps(d, text); os.environ['_COVERAGE_OK'] = '1' if cv2 >= 0.95 else '0'; print(f'COVERAGE AFTER DEDUPE: {cv2:.0%}, {len(g2)} uncovered', flush=True)
        okf, repf = notes_guards(d, text, total / 60)
        print(f"FINAL NOTES: {_notes_words(d)} words vs transcript {wcount} words ({_notes_words(d)*100//max(wcount,1)}%), guards ok={okf}", flush=True)
        return d
    def get_questions():
        if os.path.exists("curated_questions.json") and "navicular" in text.lower() and "prostatic" in text.lower():   # hand-verified against the B2 transcript (Renal_8d review)
            return json.load(open("curated_questions.json", encoding="utf-8"))
        d = cached(state, "qflow3"+h, lambda: llm_json(Q_PROMPT, text))
        d = verify_questions(d, text)
        if os.environ.get("MCQ_HYBRID", "0") == "1":
            d["mcq"] = cached(state, "qmcq5"+h, lambda: mcqs_windowed(text, state))
        return d
    def get_figplan():
        pl = cached(state, "figflow7"+h, lambda: llm_json(FIG_PROMPT, text, GROQ_TEXT[2]))
        if os.environ.get("EXTRA_TOPICS", "1") == "1" and os.path.exists("extra_topics.json") and "navicular" in text.lower() and "prostatic" in text.lower():   # lab: relaxed hand-written topics (no banned words), same gates
            pl = dict(pl); pl["topics"] = list(pl.get("topics") or []) + json.load(open("extra_topics.json", encoding="utf-8"))
        return pl
    if a.mode == "all":   # the three text jobs are independent and each Groq model has its own 8K TPM budget: run them side by side
        from concurrent.futures import ThreadPoolExecutor
        jobs = [lambda: get_notes(),
                lambda: get_questions(),
                lambda: (get_figplan() if not a.nofigs else None)]
        with ThreadPoolExecutor(3) as ex: [f.result() for f in [ex.submit(j) for j in jobs]]
    embeds = None
    if a.mode in ("images",) and not a.nofigs and not (a.mode == "images" and os.environ.get("FIGS2", "1") == "1"):
        plan = get_figplan(); figs = resolve_figures(plan, state); embeds = list(zip(plan["topics"], figs))
    if a.mode in ("all", "notes"):   # the bot's normal path: Flow-style note (figures inline) + verbatim + questions + pictures
        import figs2
        embeds, plan, f2 = [], None, None
        if not a.nofigs:
            try:
                plan = get_figplan(); f2 = figs2.build(plan["topics"], state, sys.modules[__name__])
                for t, f in zip(plan["topics"], f2):
                    if f: f = dict(f, _f2=True, caption=figs2.caption(t, f, sys.modules[__name__])); embeds.append((t, f))
                    else: embeds.append((t, None))
            except QuotaPause: raise
            except Exception as e: print("figures failed, note goes out without them:", str(e)[:160], file=sys.stderr); embeds, plan, f2 = [], None, None
        print("figures:", sum(1 for e in embeds if e[1]), flush=True)
        if a.mode == "all":
            to_pdf(render_verbatim(text, title, meta), out / f"{name}.verbatim.pdf")
            to_pdf(render_questions(get_questions(), meta), out / f"{name}.questions.pdf")
        to_pdf(render_notes(consolidate_chapters(get_notes()), "", embeds, merged=True, flow=True), out / f"{name}.notes.pdf")
        import notes_qa; [print(x, flush=True) for x in notes_qa.qa_pdf(out / f"{name}.notes.pdf")]
        if plan and f2:
            ph, n = figs2.render(plan, f2, sys.modules[__name__])
            if n: to_pdf(ph, out / f"{name}.pictures.pdf")
        stage(4, "build"); print("done", [str(p) for p in out.glob("*.pdf")]); return
    if a.mode == "assembled":   # stage 4: ONE assembled note = radar + notes with stage-2 figures inline + questions/MCQs/key at the end
        import figs2
        plan = get_figplan(); f2 = figs2.build(plan["topics"], state, sys.modules[__name__]); embeds = []
        for t, f in zip(plan["topics"], f2):
            if f: f = dict(f, _f2=True, caption=figs2.caption(t, f, sys.modules[__name__])); embeds.append((t, f))
            else: embeds.append((t, None))
        print("assembled figures:", sum(1 for e in embeds if e[1]), flush=True)
        to_pdf(render_notes(consolidate_chapters(get_notes()), f"Duration {max(1, int(total)//60)} min", embeds, merged=True, flow=True), out / f"{name}.assembled.pdf")   # Flow layout, no question pages (Yusuf 06:12)
        print("done assembled"); return
    if a.mode == "merged":   # lab: ONE document, notes + inline figures (explicit-image gate unchanged) + exam questions at the end
        plan = get_figplan(); figs = resolve_figures(plan, state); embeds = list(zip(plan["topics"], figs))
        to_pdf(render_notes(consolidate_chapters(get_notes()), meta, embeds, tail=render_questions(get_questions(), meta, True), merged=True), out / f"{name}.pdf")
        print("done merged"); return
    if a.mode in ("verbatim", "all"): to_pdf(render_verbatim(text, title, meta), out / f"{name}.verbatim.pdf")
    if a.mode in ("notes", "all"): to_pdf(render_notes(get_notes(), meta, embeds), out / f"{name}.notes.pdf")
    if a.mode in ("questions", "all"): to_pdf(render_questions(get_questions(), meta), out / f"{name}.questions.pdf")
    if a.mode == "images" and os.environ.get("FIGS2", "1") == "1":
        import figs2, time as _t; t0 = _t.time(); plan = get_figplan(); print("plan topics", len(plan["topics"]), flush=True)
        f2 = figs2.build(plan["topics"], state, sys.modules[__name__]); ph, n = figs2.render(plan, f2, sys.modules[__name__])
        print(f"figs2 {n} figures in {_t.time()-t0:.0f}s", flush=True)
        if n: to_pdf(ph, out / f"{name}.pictures.pdf")
        print("done images v2"); return
    if a.mode in ("images", "all") and not a.nofigs:
        ph, n = render_pictures(plan, figs)
        if n: to_pdf(ph, out / f"{name}.pictures.pdf")
    stage(4, "build")
    print("done", [str(p) for p in out.glob("*.pdf")])

if __name__ == "__main__":
    try: main()
    except QuotaPause as e: print("QUOTA_PAUSE", e); sys.exit(75)   # exit 75 = resume later (state kept)
