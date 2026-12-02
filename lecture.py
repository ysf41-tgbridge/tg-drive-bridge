#!/usr/bin/env python3
"""Free lecture pipeline: audio -> verbatim / medical notes / important questions PDFs.
Engines (all free tier): Gemini 3 Flash (primary), 3.5 Flash Lite, 3.5 Transcribe, Groq Whisper (last resort).
Usage: lecture.py AUDIO OUTDIR [--mode verbatim|notes|questions|all]
Env: GEMINI_API_KEY, optional GROQ_API_KEY. State and cache live in OUTDIR/.state (resumable)."""
import os, sys, re, json, time, base64, hashlib, subprocess, html, urllib.request, urllib.error, argparse, pathlib, random

KEY = os.environ.get("GEMINI_API_KEY", "")
CHAIN = ["gemini-3.5-flash", "gemini-3-flash-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.5-transcribe"]
KEY2 = os.environ.get("GEMINI_API_KEY2", "")   # second AI Studio project on the same account (user-approved), a quota tier before Groq
KEY3 = os.environ.get("GEMINI_API_KEY3", "")   # third project, same approved pattern
KEY4 = os.environ.get("GEMINI_API_KEY4", "")   # fourth project, same approved pattern
KEY5 = os.environ.get("GEMINI_API_KEY5", "")   # fifth project, same approved pattern
KEYS = {"2": KEY2, "3": KEY3, "4": KEY4, "5": KEY5}
for _suf in ("2", "3", "4", "5"):
    if KEYS[_suf]:
        CHAIN = CHAIN[:5] + [m + "@" + _suf for m in CHAIN[:5]] + CHAIN[5:]
STRONG = 5 * (1 + sum(1 for _s in ("2", "3", "4", "5") if KEYS[_s]))   # CHAIN[:STRONG] are the verbatim-grade engines; weaker ones are skipped once a daily quota hits (STRICT_PRIMARY)
TEXT_CHAIN = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3-flash-preview"]  # text-only work spends lite quota first
for _suf in ("2", "3", "4", "5"):
    if KEYS[_suf]: TEXT_CHAIN = TEXT_CHAIN + [m + "@" + _suf for m in TEXT_CHAIN[:3]]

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
VOCAB_FILE = os.environ.get("VOCAB_FILE", "")   # optional lecture glossary, one term per line
BUILTIN_VOCAB = ["pre-prostatic", "prostatic", "membranous", "bulbourethral", "corpus spongiosum",
                 "corpus cavernosum", "navicular fossa", "perineal membrane", "internal pudendal",
                 "internal iliac", "lateral horn cells", "ejaculatory duct", "كتاب القسم", "سيميستر"]

def load_vocab():
    terms = list(BUILTIN_VOCAB)
    if VOCAB_FILE and os.path.exists(VOCAB_FILE):
        terms += [l.strip() for l in open(VOCAB_FILE, encoding="utf-8") if l.strip()]
    return terms[:40]

class QuotaPause(Exception): pass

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
 "Plain text only, no markdown, no HTML entities.")

TAIL_WORDS = 30   # previous-chunk words passed as read-only continuation context

def call(model, parts, cfg=None, tries=5):
    key = KEY
    _mk = re.search(r"@(\d)$", model)
    if _mk: model, key = model[:-2], KEYS.get(_mk.group(1), "")
    for i in range(tries):
        body = {"contents":[{"role":"user","parts":parts}]}
        if cfg: body["generationConfig"] = cfg
        req = urllib.request.Request(API.format(model), json.dumps(body).encode(),
              {"Content-Type":"application/json","x-goog-api-key":key})
        try:
            j = json.loads(urllib.request.urlopen(req, timeout=600).read())
            c = j["candidates"][0]
            return "".join(p.get("text","") for p in c["content"]["parts"])
        except urllib.error.HTTPError as e:
            msg = e.read().decode()
            if e.code == 429:
                m = re.search(r"retry in ([\d.]+)s", msg)
                if "PerDay" in msg or "per day" in msg.lower(): raise QuotaPause(msg[:200])
                time.sleep(min(float(m.group(1)) + 2 if m else 30, 90)); continue
            if e.code in (500, 503, 504):
                # 503s may count against the free daily quota: one jittered retry, then give up on this model
                if i == 0: time.sleep(4); continue          # fast fail: the next engine (or Groq) is quicker than waiting
                raise RuntimeError("model overloaded (503): " + model)
            if e.code == 400 and cfg and "thinkingConfig" in cfg:
                cfg = {k: v for k, v in cfg.items() if k != "thinkingConfig"}; continue
            raise
        except (KeyError, IndexError): time.sleep(5)
    raise RuntimeError("retries exhausted on " + model)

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

def groq_chat(prompt, as_json=False, max_out=2500, first=None):
    k = os.environ.get("GROQ_API_KEY")
    if not k: raise RuntimeError("no groq key")
    last = None
    order = ([first] + [x for x in GROQ_TEXT if x != first]) if first else GROQ_TEXT
    for m in order:
        body = {"model": m, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": max_out}
        if as_json: body["response_format"] = {"type": "json_object"}
        if "gpt-oss" in m: body["reasoning_effort"] = "low"
        for i in range(4):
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
                if e.code in (429, 503): time.sleep(20 + 15 * i); continue
                if e.code == 413: raise TooBig(msg)
                break
            except Exception as e: last = f"{m} {e}"; time.sleep(5)
    raise RuntimeError("groq text failed: " + str(last))

def split_lines(text, words=700):
    blocks, cur, n = [], [], 0
    for ln in text.split("\n"):
        w = len(ln.split())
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

def repair_blocks(text, prompt, ratio=(0.8, 1.25), words=500):
    """text-only repair on Groq in <=700-word blocks; a block whose length drifts is kept as is"""
    out = []
    for b in split_lines(text, words):
        try:
            r = groq_chat(prompt + "\n\nTRANSCRIPT:\n" + b, max_out=3000)
            out.append(r if ratio[0] < len(r) / max(len(b), 1) < ratio[1] else b)
        except Exception as e: print("groq repair block failed", str(e)[:100], file=sys.stderr); out.append(b)
    return "\n".join(out)

def groq(path):
    k = os.environ.get("GROQ_API_KEY")
    if not k: raise RuntimeError("no groq key")
    r = subprocess.run(["curl","-s","https://api.groq.com/openai/v1/audio/transcriptions","-H","Authorization: Bearer "+k,
        "-F","model=whisper-large-v3","-F","file=@"+path,"-F","response_format=verbose_json","-F","language=ar","-F","temperature=0"],
        capture_output=True, text=True).stdout
    j = json.loads(r); return "\n".join(f"[{int(s['start'])//60:02d}:{int(s['start'])%60:02d}] {s['text'].strip()}" for s in j["segments"])

GROQ_REPAIR = """You are a medical transcript editor for Egyptian Arabic lectures with inline English medical terms. Repair the raw ASR transcript below.
1. Restore English terms: Arabic-transliterated English medical terms go back to exact English spelling in place.
2. Fix clipped or misheard terms using the glossary and the medical context.
3. Keep Egyptian Arabic as spoken: do NOT convert to Modern Standard Arabic, do NOT translate English terms to Arabic. Keep Quran/hadith with diacritics.
4. Keep everything: no summary, no omitted repetitions, keep every [MM:SS] stamp and the order.
5. Output ONLY the repaired transcript."""
STRICT_PRIMARY = os.environ.get("STRICT_PRIMARY", "1") == "1"  # pause for quota resume instead of falling back to weaker engines

ENGINE_FAILS = 0
def transcribe_chunk(state, path, tag, prev_tail=""):
    data = base64.b64encode(open(path,"rb").read()).decode()
    ptext = PROMPT
    if prev_tail:
        ptext += ("\nThe previous excerpt ended with these exact words:\n«" + prev_tail + "»\n"
                  "Continue verbatim from the exact next spoken word; do NOT repeat or re-transcribe those words.")
    vocab = load_vocab()
    if vocab: ptext += "\nGlossary (keep this exact spelling when these terms are said):\n" + "\n".join(vocab)
    dur_s = duration(path); min_w = int(dur_s / 60 * float(os.environ.get("MIN_WPM", 55)))
    ptext += (f"\nThis excerpt is {dur_s/60:.1f} minutes long. A complete transcript of continuous speech has roughly {int(dur_s/60*110)} words. "
              "Transcribe to the very end of the audio; do not stop early, do not summarise, do not skip any passage.")
    parts = [{"text": ptext}, {"inline_data":{"mime_type":"audio/ogg","data":data}}]
    best = None
    cfg = {"temperature": 0, "thinkingConfig": {"thinkingLevel": "minimal"}}
    paused = False
    ex = exhausted(state)
    global ENGINE_FAILS
    for m in CHAIN:
        if ENGINE_FAILS >= 3 and os.environ.get("GROQ_API_KEY"): break   # circuit breaker: Gemini is overloaded right now, go to Groq at once
        if m in ex: paused = True; continue   # known daily-capped today (Pacific)
        if STRICT_PRIMARY and paused and m in CHAIN[STRONG:]:
            continue   # a strong engine hit its daily cap: skip weaker engines, wait for resume
        try:
            res = cached(state, tag + m + ptext, lambda: {"engine": m, "text": call(m, parts, cfg)})
            w = len(re.findall(r"[^\s\[\]\d:]+", re.sub(r"\[\d+:\d+\]", " ", res["text"])))
            if w >= min_w: return res
            print(f"chunk too short on {m}: {w} words < {min_w}; trying the next engine", file=sys.stderr, flush=True)
            if best is None or w > best[0]: best = (w, res)
            continue
        except QuotaPause:
            paused = True; mark_exhausted(state, m); continue
        except Exception as e: ENGINE_FAILS += 1; print("engine failed", m, str(e)[:120], file=sys.stderr)
    if best is not None and best[0] >= min_w * 0.6: return best[1]
    if os.environ.get("GROQ_API_KEY"):   # overflow: free Groq whisper-large-v3 + text-only repair, so the job never waits for the reset
        def g():
            raw = groq(path)
            fix = GROQ_REPAIR + "\n\nGLOSSARY:\n" + "\n".join(load_vocab()) + "\n\nPREVIOUS CHUNK TAIL (context only, do not repeat):\n" + prev_tail
            out = repair_blocks(raw, fix)
            if out == raw and GEMINI_TEXT_FALLBACK:
                for m in TEXT_CHAIN:
                    try:
                        o = call(m, [{"text": fix + "\n\nTRANSCRIPT:\n" + raw}], {"temperature": 0, "thinkingConfig": {"thinkingLevel": "low"}})
                        if 0.8 < len(o) / max(len(raw), 1) < 1.25: return o
                    except Exception as e: print("groq repair failed", m, str(e)[:100], file=sys.stderr)
            return out
        return cached(state, tag + "groqrep", lambda: {"engine": "groq-whisper+repair (overflow)", "text": g()})
    if paused:
        raise QuotaPause("strong engines hit their daily free quota; pausing for cron resume")
    raise RuntimeError("no engine available")

def clean(t):
    t = html.unescape(html.unescape(t))
    t = re.sub(r"(?m)^\s*\[?(\d{1,2}:\d{2})\]?\s*", lambda m: "[" + m.group(1) + "] ", t)   # models sometimes drop the brackets on later stamps
    t = re.sub(r"(?im)^\s*(sure|certainly|okay|ok|here is|here's|here are|i hope|hope this|let me know|of course|absolutely)\b[^\n]*\n?", "", t)   # model chatter, anywhere in the chunk
    t = re.sub(r"(?m)^\s*(بالتأكيد|إليك|تفضل)[^\n]*\n?", "", t)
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
                    if abs(words_seen - pos0) <= 25: return False
                    if key == k or difflib.SequenceMatcher(None, key, k).ratio() >= 0.85: return True
                    a, b = set(key.split()), set(k.split())
                    return len(a & b) / max(1, min(len(a), len(b))) >= 0.7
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
Fix ONLY the following, and touch nothing else:
1. Chunk seams around these timestamps: {seams}. At each seam fix truncated/broken words, repeated tail bleed from the previous chunk, and dropped particles (الـ, للـ).
2. Impossible English morphology (e.g. 'arterials supply' -> 'arterial supply', spurious plurals like 'passages for semen' -> 'passage for semen').
3. Number anomalies: duplicated list numbers, spinal-level typos (digits next to C/T/L/S levels).
4. Glued or broken Arabic words (e.g. بصال -> بص الـ).
5. Quran verses and hadith: exact canonical wording with full diacritics; remove stray diacritics elsewhere.
6. Restore clipped English words (missing first letters, e.g. 'الinary bladder' -> 'urinary bladder') and, only when the intended term is unambiguous from medical context, de-transliterate Arabic-script spellings of English terms (e.g. البلفس -> pelvis, البيرنيال -> perineal, الانفيور فيسيكال -> inferior vesical).
Keep every [MM:SS] stamp where it is, keep all spoken fillers and self-questions, keep the order and content. Return ONLY the full corrected transcript as plain text."""

def reconcile(state, text, seams):
    if not seams: return text
    def go():
        lines = text.split("\n"); p0 = RECON_PROMPT.replace("{seams}", ", ".join(seams))
        idx = [i for i, ln in enumerate(lines) if any(ln.startswith(sm) for sm in seams)] or []
        for i in idx:   # repair only a window around each seam: small enough for Groq's 8K TPM
            a, b = max(0, i - 25), min(len(lines), i + 25)
            win = "\n".join(lines[a:b])
            try: r = groq_chat(p0 + "\n\nTRANSCRIPT:\n" + win, max_out=3000)
            except Exception as e: print("recon window failed", str(e)[:100], file=sys.stderr); continue
            rl = r.split("\n")
            if 0.85 < len(r) / max(len(win), 1) < 1.15 and len(rl) == b - a and rl[0].lstrip().startswith("["):
                lines[a:b] = rl
        return "\n".join(lines)
    try: out = cached(state, "reconw" + hashlib.md5(text.encode()).hexdigest(), go)
    except Exception as e: print("recon skipped", str(e)[:100], file=sys.stderr); return text
    return out if 0.85 < len(out) / max(len(text), 1) < 1.15 else text

def build_transcript(src, out, state):
    total = duration(src); chunks = plan_chunks(src, total); parts, engines = [], set()
    prev_text = ""
    from concurrent.futures import ThreadPoolExecutor
    def _prep(i):
        s, e = chunks[i]; p = state / f"c{i:03d}.ogg"
        if not p.exists() or p.stat().st_size < 1000:
            tp = str(p) + ".part.ogg"; cut_audio(src, s, e, tp); os.replace(tp, p)
    with ThreadPoolExecutor(max_workers=4) as ex: list(ex.map(_prep, range(len(chunks))))   # all cuts up front, in parallel
    print(f"STAGE 2 transcribe 0/{len(chunks)}", flush=True)                                  # audio prep is over: move the bar now
    for i, (s, e) in enumerate(chunks):
        p = state / f"c{i:03d}.ogg"
        tail = " ".join(prev_text.split()[-TAIL_WORDS:]) if prev_text else ""
        r = transcribe_chunk(state, str(p), f"{hashlib.md5(open(p,'rb').read()).hexdigest()}", tail)
        engines.add(r["engine"])
        cur = clean(r["text"]).strip()
        if prev_text: cur = dedupe_seam(prev_text, cur)
        prev_text = cur
        parts.append(shift(cur, s))
        print(f"chunk {i+1}/{len(chunks)} ok ({r['engine']})", flush=True); print(f"STAGE 2 transcribe {i+1}/{len(chunks)}", flush=True)
    seams = [f"[{int(s)//60:02d}:{int(s)%60:02d}]" for s, _ in chunks[1:]]
    raw = "\n\n".join(parts)
    print("STAGE 2 reconcile", flush=True)
    text = cached(state, "transcript1-" + hashlib.md5(raw.encode()).hexdigest(), lambda: monotonic_stamps(dedupe_global(reconcile(state, raw, seams))))   # pin the reconciled transcript: notes/questions iterate on a stable text
    for closer in ("والسلام عليكم", "سُبْحَانَكَ"):
        i = text.rfind(closer)
        if i > len(text) * 0.5:
            j = text.find("\n", i)
            text = text[: j if j > 0 else len(text)]
            break
    return text, total, sorted(engines)

# ---------- notes / questions ----------
NOTES_PROMPT = """You are a medical-school study-notes writer. From the lecture transcript below produce STUDY NOTES IN ENGLISH (medical terms stay English) as JSON only.
Schema: {"title":str,"sections":[{"heading":str,"topics":[{"heading":str,"bullets":[str|{"text":str,"children":[str]}],
"callouts":[{"type":"MCQ POINT"|"IMPORTANT"|"WRITTEN EXAM","text":str}],"table":{"caption":str,"columns":[str],"rows":[[str]]}|null,"figure_query":str|null}]}],"summary":[str]}
Rules: STRUCTURE FIRST: before writing, list the distinct SUBJECTS of the lecture (e.g. male urethra, female urethra, catheterization) and create exactly one top-level section per subject - never mix two subjects' facts in one section (if the lecturer compares subjects in one breath, put the comparison ONLY in the Quick comparison table, and give each subject's fact in its own section), and never leave a subject without its own section; inside a subject, every named part/subdivision gets its own topic whose heading is exactly the part's name (e.g. 'Prostatic part', 'Membranous part', 'Penile (spongy) part') - if the lecturer names N parts, the notes contain N part topics, no merging, no dropping; then COMPLETENESS:  every anatomical part, subdivision, opening, sphincter, muscle, nerve, artery, vein, lymph node group, length or number the lecturer names MUST appear in the notes, each in its correct section (if the lecturer describes 4 parts, all 4 get their own topic block, never drop one); strictly separate subjects (never put female-urethra facts under a male-urethra heading or vice versa); for EACH subject include explicit bullets for arterial supply, venous drainage, lymphatic drainage and nerve supply whenever the lecturer mentions them, naming which artery/nerve supplies which part; capture every exam caveat or trap the lecturer voices (e.g. 'in old MCQs another answer is accepted', 'do not confuse X with Y', alternative textbook naming) as a "WRITTEN EXAM" callout; figure_query = a short English search phrase for ONE well-known textbook-style diagram that illustrates the topic (e.g. 'male urethra anatomy diagram'), set it for at most one topic per section, else null; follow the lecturer's order; only facts said in the lecture (no invention); give EACH major subject its own top-level section (e.g. male urethra, female urethra) with a clear heading; callout type may also be "WRITTEN EXAM" for anything the lecturer said is a written/exam question or stressed repeatedly (use these generously, they are the high-yield points); mark low-yield items the lecturer said are not important with the bullet prefix "(low-yield) "; keep the lecturer's own terms and names of the department textbook; the LAST section must be a "Quick comparison" section with one table comparing the subjects (length, parts, function, sphincters, blood supply, lymphatics, clinical) and a one-line step-by-step "pathway" bullet; neuro/vascular supply and lymphatics get ONE combined table; every number/classification kept exactly; MCQ POINT = a testable fact; IMPORTANT = a warning or must-know; use a table for any comparison or classification; plain text, no HTML, no markdown. Capture every explicit distinction the lecturer draws (e.g. sphincter vs meatus) as its own bullet pair, and every reason or naming explanation he gives (e.g. why the department textbook lists the pre-prostatic part separately). NEGATIONS AND WARNINGS: every explicit lecturer negation or distinction warning (e.g. 'these muscles are like the levator ani BUT they are NOT the levator ani', 'do not confuse X with Y') MUST appear as an IMPORTANT callout - never drop one. ZERO ADDITIONS: never add an anatomical fact the lecturer did not state (no aspects, relations, locations, nerve supplies or arterial branches he did not name - e.g. never write 'on the ventral aspect of the penis', and never give a part a nerve supply he never discussed). HEDGE SETTLEMENT: when the lecturer weighs options and settles ('let us just say X'), write ONLY the settled version - never present the discarded option as a confirmed contribution. TEXTBOOK CONTRADICTIONS the lecturer points out (e.g. 'the book says 4 parts then counts 3') become a WRITTEN EXAM callout. PARTS TABLE: when a subject has multiple named parts, its section MUST include one table comparing the parts (part | length | location | caliber/dilation | openings/contents/sphincter). VERBATIM FIDELITY: write the lecturer's numbers, names and terms EXACTLY as he said them - never blend or average them with textbook values (if he said 5 cm, write 5 cm; the textbook range goes only into a [CHECK] note, never into the fact itself). NEVER silently replace the lecturer's term with the textbook term in the body text and then flag your own replacement - the body keeps HIS words, the correction lives only inside the [CHECK] flag. ZERO HALLUCINATION: never attribute a number, range or statement to the lecturer that is not verbatim in the transcript (never write 'the lecturer also mentions 3-4 cm' when he said only 5 cm - write his 5 cm and flag it [CHECK: textbook says 3-4 cm]). The FIRST section must be an 'Exam radar' section with three short bullet groups: Written-exam points, MCQ points, and Excluded-by-lecturer items. If the lecturer gives a part alternative names, keep them all in the topic heading or a bullet (e.g. 'Penile (spongy / bulbous) part'). If the lecturer says one system mirrors another (e.g. 'the venous drainage is exactly like the arterial'), write that explicitly as that subject's bullet - never drop it. When the lecturer ranks importance (e.g. 'this is not the important thing', 'focus on X'), record the ranking as a callout: type 'EXAM PRIORITY', text naming what is high-yield vs low-yield in his words. If the lecturer explicitly sets an item aside or excludes it (e.g. 'forget it for now', 'not our topic', 'let us just say X instead'), NEVER include it as a fact anywhere - at most one short 'Excluded by lecturer: ...' bullet naming what he excluded. Never repeat the same sentence or fact in two places: a fact lives in exactly ONE of (bullet, callout, table, summary); callouts are one line each in exam-trap wording. The "summary" array is the exam-night cheat sheet: 6-8 short bullets carrying the actual numbers and key facts (lengths, the narrowest and widest points, the lymphatic rule, the catheterization steps) - NEVER a meta-description of the notes (never 'Comprehensive study notes covering...'). When the lecturer NAMES a deferred or excluded topic as a fact or location (e.g. 'the membranous urethra lies in the deep perineal pouch, whose borders are not our topic'), keep one bullet stating the named fact itself and exclude only the deferred details - department MCQs may use the name. In every combined neuro/vascular/lymphatic table include a row for EVERY named part; if the lecturer groups one part with another (e.g. the pre-prostatic shares the prostatic supply), give it its own row reading 'as prostatic'. The Quick comparison section also gets a 'Narrowest vs dilated' mini-table (the narrow sites vs the dilated regions) and 2-4 short 'Memory hooks' bullets (e.g. 'Internal parts -> internal iliac | external parts -> inguinal')."""
Q_PROMPT = """From the lecture transcript below write the IMPORTANT QUESTIONS the doctor stressed or hinted at, in English, as JSON only:
{"title":str,"mcq":[{"q":str,"choices":[str,str,str,str],"answer":"A|B|C|D","why":str}],"short":[{"q":str,"a":str,"doctor_quote":str}],"hints":[{"topic":str,"text":str}]}
For each short question, doctor_quote = the lecturer's exact spoken words (copied from the transcript, Arabic with English terms in place) where he stressed or hinted at it, or empty string; the quote must be ONE complete transcript sentence that actually supports the answer, cleaned of stutters - never an arbitrary fragment that merely mentions the topic, and it must be ON THE SAME SUBJECT as the question (an arterial-supply question never quotes a lymphatic-drainage sentence; if none fits, empty string). Only from the lecture. Start every MCQ stem with [Recall] or [Clinical Case]; [Clinical Case] is reserved for stems with an actual patient scenario (a person, presentation or finding) - a rephrased fact question is [Recall]. RULES: (a) never two questions on the same fact; (b) every point the lecturer called written/exam/important gets at least one question; (c) never ask about something the lecturer did not state (no 'function of X' if he gave none); (d) the four choices must be mutually exclusive, exactly one correct, and the question wording exact on superlatives (say 'narrowest segment' or 'least dilatable' when that is what he meant); (e) put the correct choice in any position (choices get shuffled later by code); (f) use the lecturer's terms and the department textbook's naming consistently; (g) at least 30% of the MCQs must be clinical/application vignettes (e.g. catheterization injury, infection, nerve lesion) built only from facts the lecturer said - any scenario he never mentioned (e.g. a pelvic-fracture or straddle-injury case) must start its stem with '[Clinical Bonus - خارج المحاضرة]'; (h) distractors must be plausible, from the SAME anatomical category as the answer, and REAL anatomical structures only - never invent a nonexistent term (e.g. 'inferior vesical nerve' does not exist); (h1) never two questions testing the same learning objective (e.g. only ONE question on the external sphincter's nerve); no question's stem, choices or explanation may reveal or hint at another question's answer; at least 40% of MCQs must be clinical vignettes; (h2) COVERAGE: every distinct topic of the notes gets at least one question - include the blood supply of EACH named part (e.g. the bulbourethral artery), the female urethra's arterial/venous/lymphatic/nerve supply (a female-arterial-supply MCQ and a female-lymphatics MCQ are REQUIRED), the internal urethral sphincter's innervation, and at least one question on the function comparison (passage for urine and semen vs urine only); (i) short questions must target comparisons, exam traps and 'why/how' reasoning (e.g. sphincter vs meatus, why catheterization needs traction), not rephrase the MCQs; (j) every IMPORTANT, WRITTEN EXAM and MCQ POINT callout in the reviewed notes gets at least one MCQ (distinction warnings like 'X is NOT Y', the named narrow sites, key duct openings, historical exam notes); (k) no two choices of an MCQ may be clinically or anatomically correct - replace any second defensible choice with a clearly wrong one; (l) when the correct answer rests on a lecturer claim the notes flag with [CHECK], start the stem with 'According to the lecture...' and keep the flag in 'why'; (m) never name a plexus when the question asks for a nerve; (n) never build a question on content the lecturer explicitly excluded or deferred to another course (e.g. erection mechanics he postponed); (o) never make a number or claim the notes flag with [CHECK] the unqualified correct answer of an MCQ - either avoid that question or start the stem 'According to the lecture...' and keep the flag in 'why'; (p) distractors must be anatomically plausible for the SAME SEX and region as the patient in the question (never uterine or vaginal arteries for a male patient, never glans penis in a female question), not absurd or comedic (never 'long, coiled urethra', cardiac muscle, axillary nodes or 'rotating the penis 180 degrees' style filler), and never an 'X only' option built on a structure the lecture never named (e.g. 'Prostatic utricle only'); (q) guaranteed MCQs for the high-yield set: the lymphatic-drainage priority (internal iliac primary vs obturator secondary) and any historical exam note the lecturer mentions - an old MCQ named after a doctor (fired: the Dr Atef old-MCQ note about the membranous part's arterial supply MUST produce an MCQ every time, never drop it). The Dr Atef MCQ must test the PARENT-VESSEL controversy exactly as he framed it (department book: internal pudendal via the bulbourethral artery vs his old MCQs accepting internal iliac) - never reduce it to naming the artery itself (fired: an MCQ asked which artery supplies the membranous part and lost the exam point). 15-25 MCQs, 8-12 short questions, and 'hints' (REQUIRED, at least 4 items, never empty: each time the lecturer said this is important / will come in the exam / written question, naming the TOPIC or SECTION where he stressed it (never a timestamp - transcript timestamps are unreliable)) = places where the lecturer said it is important / in the exam. When an answer depends on a classification scheme, name the scheme in the stem (e.g. 'According to the 4-part classification...'). Count the clinical vignettes: at least 8 of every 20 MCQs must be vignettes; convert recall questions into vignettes when short. ZERO OVERLAP: no short question may test a fact that any MCQ already tests. Plain text only."""

GEM_TEXT = ["gemini-3-flash-preview", "gemini-3.5-flash", "gemini-3.6-flash", "gemini-3-flash-preview@2", "gemini-3.5-flash@2"]
if KEY3: GEM_TEXT = GEM_TEXT + ["gemini-3-flash-preview@3", "gemini-3.5-flash@3"]
def gemini_json(prompt, body, max_out=30000, think="medium"):
    """one call with the WHOLE transcript (long context): coherent notes, no per-block seams. Returns parsed JSON or raises."""
    last = None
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
        except Exception as e: last = f"{m} {str(e)[:100]}"; print("gemini text failed", last, file=sys.stderr)
    raise RuntimeError("gemini text failed: " + str(last))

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
    for m in [CHAIN[0], CHAIN[1], "gemini-3.5-flash-lite"]:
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

FIGSEEN = set()
def render_notes(d, meta, state=None):
    d = dedupe_notes(d)
    checks = []
    for s in d["sections"]:
        for t in s["topics"]:
            tb_, ca_ = [], []
            for b in (t.get("bullets") or []):
                if isinstance(b, dict):
                    b["text"] = _strip_checks(b["text"], checks, t["heading"])
                    b["children"] = [_strip_checks(c, checks, t["heading"]) for c in (b.get("children") or [])]
                    tb_.append(b)
                else: tb_.append(_strip_checks(b, checks, t["heading"]))
            t["bullets"] = tb_
            for c in (t.get("callouts") or []): c["text"] = _strip_checks(c["text"], checks, t["heading"])
            tb = t.get("table")
            if tb: tb["rows"] = [[_strip_checks(c, checks, tb.get("caption") or t["heading"]) for c in r] for r in tb["rows"]]
    if d.get("summary"): d["summary"] = [_strip_checks(x, checks, "Quick summary") for x in d["summary"]]
    h = f"<div class=banner>{E(d['title'])}</div><div class=meta>{E(meta)}</div>"
    for i, s in enumerate(d["sections"], 1):
        h += f"<div class=sec><b>{i:02d}</b>{E(s['heading'])}</div>"
        for t in s["topics"]:
            h += f"<div class=topic>{E(t['heading'])}</div><ul>"
            for b in (t.get("bullets") or []):
                if isinstance(b, dict): h += f"<li>{E(b['text'])}<ul>" + "".join(f"<li>{E(c)}</li>" for c in (b.get('children') or [])) + "</ul></li>"
                else: h += f"<li>{E(b)}</li>"
            h += "</ul>"
            for c in (t.get("callouts") or []):
                cls = "mcq" if c["type"].startswith("MCQ") else ("wr" if c["type"].startswith("WRITTEN") else "imp")
                h += f"<div class='box {cls}'><h6>{E(c['type'])}</h6>{E(c['text'])}</div>"
            if state is not None and t.get("figure_query"):
                f = get_figure(state, t["figure_query"])
                if f and f["title"] not in FIGSEEN: FIGSEEN.add(f["title"]); h += fig_html(f)
            tb = t.get("table")
            if tb: h += f"<table><caption>{E(tb['caption'])}</caption><tr>" + "".join(f"<th>{E(c)}</th>" for c in tb["columns"]) + "</tr>" + "".join("<tr>" + "".join(f"<td>{E(c)}</td>" for c in r) + "</tr>" for r in tb["rows"]) + "</table>"
    if d.get("summary"): h += "<div class=sec><b>★</b>Quick summary</div><ul>" + "".join(f"<li>{E(x)}</li>" for x in d["summary"]) + "</ul>"
    if checks:
        keep, remap = [], {}
        for i, (w, c) in enumerate(checks, 1):
            if re.search(r"\[%d\][^0-9]" % i, h) or h.endswith("[%d]" % i):
                remap[i] = len(keep) + 1; keep.append((w, c))
        if len(keep) != len(checks):
            print("orphan flags dropped:", [i for i in range(1, len(checks)+1) if i not in remap], flush=True)
            h = re.sub(r"\[(\d{1,2})\]", lambda m: ("[%d]" % remap[int(m.group(1))]) if int(m.group(1)) in remap else "", h)
            checks = keep
    if checks:
        h += "<div class=sec><b>!</b>Lecture vs textbook - points to review</div><table><tr><th>#</th><th>Where</th><th>Flag</th></tr>" + "".join(f"<tr><td>{i}</td><td>{E(w)}</td><td>{E(c)}</td></tr>" for i, (w, c) in enumerate(checks, 1)) + "</table>"
    h = re.sub(r"\[(\d{1,2})\]", r"<span class=chk>[\1]</span>", h)
    return page(d["title"], h)

def short_html(x, i=0):
    q = f"<div class=q dir=auto style='unicode-bidi:plaintext'><b>{i}. {E(x['q'])}</b><br>{_keep_checks(_inject_missing_notes(x['a']))}"
    if x.get("doctor_quote"):
        q += "<div class=ar style='font-size:10.5pt;border-right:4px solid #0f766e;padding-right:8px;margin-top:4px'>كلام الدكتور: " + E(x["doctor_quote"]) + "</div>"
    return q + "</div>"

CHK_RE = re.compile(r"\s*\[CHECK:\s*([^\]]*)\]\s*")
def _keep_checks(s):
    """render [CHECK: ...] as a visible textbook note instead of stripping it"""
    parts = CHK_RE.split(str(s))
    out = E(parts[0])
    for k in range(1, len(parts) - 1, 2):
        note = parts[k].strip()
        if re.fullmatch(r"(?i)(textbook|written|exam|note|notes|lecture|vs|and|or|the|of|s|[ .\-])+", note):
            out += E(parts[k + 1])  # drop placeholder notes that carry no actual correction
            continue
        out += " <span class=chk>[Textbook note: " + E(note) + "]</span>" + E(parts[k + 1])
    return out.strip()
def _strip_checks(s, bag, ctx):
    if not isinstance(s, str): return s
    def _rep(m):
        flag = m.group(1).strip()
        def _normf(x): return re.sub(r"^(textbook says|references say)\s+", "", x.lower()).strip(" .")
        for i, (w, f) in enumerate(bag):
            if _normf(f) == _normf(flag): return " [" + str(i + 1) + "] "
        bag.append((ctx, flag))
        return " [" + str(len(bag)) + "] "
    return CHK_RE.sub(_rep, s).strip()


MISSING_NOTE_RULES = [
    (r"(?i)bulbourethral", "artery of the bulb", "textbook standard name is the artery of the bulb of the penis"),
    (r"(?i)prostatic[^.]*inferior vesical|inferior vesical[^.]*prostatic", "middle rectal", "textbook states the prostatic urethra is supplied by both the inferior vesical AND middle rectal arteries"),
    (r"(?i)(internal pudendal).*(penile|spongy)|(penile|spongy).*(internal pudendal)", "urethral artery", "textbook says the penile urethra is supplied by branches of the internal pudendal: the urethral artery, the artery of the bulb, and the dorsal artery of the penis"),
    (r"(?i)(inguinal).*(spongy|penile|external part)|(spongy|penile|external part).*(inguinal)", "deep inguinal", "textbook says the spongy urethra drains mainly to the deep inguinal nodes; the superficial inguinal nodes are for the penile skin"),
    (r"(?i)(perineal membrane).*(pelvic floor|floor of the pelvis)|(pelvic floor|floor of the pelvis).*(perineal membrane)", "levator ani", "textbook says the membranous urethra pierces the perineal membrane only, NOT the pelvic floor/levator ani"),
    (r"(?i)(?<!pre-)prostatic[^.]*?(?<![\d.])(?:4|5) ?cm\b|(?<![\d.])(?:4|5) ?cm\b[^.]*?(?<!pre-)prostatic", "3-4 cm", "textbook says the prostatic part is 3-4 cm long"),
    (r"(?i)T10-?L2", "T11-L2", "textbook says T11-L2"),
    (r"(?i)(traction|pulled|pulling|lift\w*|attract\w*)[^.]*(straighten|straight)|(straighten\w*)[^.]*(curve|urethra)|straight (pathway|line|urethra)", "prepubic", "textbook says traction straightens ONLY the anterior/prepubic curve; the fixed infrapubic curve remains, so the urethra retains a J-shape"),
    (r"(?i)membranous[^.]*narrowest|narrowest[^.]*membranous", "external urethral meatus", "textbook says the external urethral meatus is the narrowest point of the entire urethra"),
]
def _fix_asr_slip(s):
    if not isinstance(s, str):
        return s
    s = re.sub(r"(?i)attract the penis forward(,? and upward)?", "pull the penis forward and upward", s)
    s = re.sub(r"(?i)attracted forward", "pulled forward and upward", s)
    return s

def _inject_missing_notes(s):
    """append the mandatory [CHECK] note when an answer asserts a flagged claim without its note"""
    if not isinstance(s, str) or not s.strip():
        return s
    s = _fix_asr_slip(s)
    for pat, marker, note in MISSING_NOTE_RULES:
        if re.search(pat, s) and marker.lower() not in s.lower():
            s = s.rstrip() + " [CHECK: " + note + "]"
    return s

def _shuffle_mcq(d):
    rng = random.Random()
    qs = [q for q in (d.get("mcq") or []) if len(q.get("choices", [])) == 4 and q.get("answer", "") in "ABCD"]
    if not qs: return d
    best = None
    for _ in range(400):
        pos = [rng.randrange(4) for _ in qs]
        cnt = [pos.count(i) for i in range(4)]
        dev = max(cnt) - min(cnt)
        run = mx = 1
        for a, b in zip(pos, pos[1:]):
            run = run + 1 if a == b else 1
            mx = max(mx, run)
        score = (mx, dev)
        if best is None or score < best[0]: best = (score, pos)
        if mx <= 2 and dev <= 2: break
    for q, p in zip(qs, best[1]):
        ch = q["choices"]; old_i = "ABCD".index(q["answer"])
        others = [c for j, c in enumerate(ch) if j != old_i]
        rng.shuffle(others)
        it = iter(others)
        q["choices"] = [ch[old_i] if k == p else next(it) for k in range(4)]
        q["answer"] = "ABCD"[p]
    return d

def render_questions(d, meta):
    d = _shuffle_mcq(d)
    h = f"<div class=banner>{E(d['title'])}</div><div class=meta>{E(meta)}</div><div class=sec><b>MCQ</b>Multiple choice</div>"
    for i, q in enumerate(d["mcq"], 1):
        q["q"] = _fix_asr_slip(q.get("q", ""))
        q["choices"] = [_fix_asr_slip(c) for c in q.get("choices", [])]
        h += f"<div class=q dir=auto style='unicode-bidi:plaintext'><b>{i}. {E(q['q'])}</b><br>" + "<br>".join(f"{'ABCD'[j]}. {E(c)}" for j, c in enumerate(q["choices"])) + "</div>"
    h += "<div class=sec><b>Q</b>Short questions</div>" + "".join(short_html(x, i) for i, x in enumerate(d["short"], 1))
    if d.get("hints"): h += "<div class=sec><b>!</b>Where the doctor stressed it</div><ul>" + "".join(f"<li><span class=ts>{E(x.get('topic') or x.get('time',''))}</span> {E(x.get('text',''))}</li>" for x in d["hints"]) + "</ul>"
    h += "<div style='break-before:page'></div><div class=sec><b>&#10003;</b>MCQ answer key</div><ol>" + "".join(f"<li><b>{E(q['answer'])}</b> - {_keep_checks(_inject_missing_notes(q.get('why','').strip()))}</li>" for q in d["mcq"]) + "</ol>"
    h = re.sub(r"(\[CHECK: [^\]]*\])", r"<span class=chk>\1</span>", h)
    return page(d["title"], h)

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
    for st, bds in groups:
        body = E(" ".join(bds)); body = re.sub(r"([A-Za-z][A-Za-z0-9\-'’/ ()%.,+]*[A-Za-z0-9)%])", r"<span class=en>\1</span>", body)
        h += f"<div class=ts>{E(st)}</div><p class='seg ar'>{body}</p>"
    return page(title, h, rtl=True)


# ---------- figures (free-licensed images only: Wikimedia Commons) ----------
import urllib.request, urllib.parse, base64
UA = {"User-Agent": "LectureBridge/1.0 (private study tool)"}
OKLIC = re.compile(r"^(cc[ -]by|cc0|public domain|pd|attribution)", re.I)
def http(req, tries=5):
    for i in range(tries):
        time.sleep(1.5)
        try: return urllib.request.urlopen(req, timeout=60).read()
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
        ii = (p.get("imageinfo") or [{}])[0]; md = ii.get("extmetadata", {})
        lic = md.get("LicenseShortName",{}).get("value","")
        if re.search(r"[-_ ](es|fr|de|pt|it|ru|zh|ja|ko|tr|pl|nl|sv|fi|uk|cs|hu|id|vi|he|fa)\.(png|jpe?g)$", p["title"], re.I): continue
        if not ii.get("thumburl") or ii.get("mime") not in ("image/jpeg","image/png") or ii.get("width",0) < 500 or not OKLIC.match(lic): continue
        cap = html.unescape(re.sub(r"<[^>]+>","",md.get("ImageDescription",{}).get("value",""))) or p["title"][5:].rsplit(".",1)[0]
        out.append({"title": p["title"], "thumb": ii["thumburl"], "page": ii.get("descriptionurl",""), "license": lic,
                    "author": re.sub(r"<[^>]+>","",md.get("Artist",{}).get("value",""))[:80], "caption": trim(cap)})
    return out


def wiki_images(query):
    """Images used in the top English-Wikipedia articles for the topic (curated, English labels)."""
    base = "https://en.wikipedia.org/w/api.php"
    def api(**p):
        p["format"] = "json"; return json.loads(http(urllib.request.Request(base + "?" + urllib.parse.urlencode(p), headers=UA)))
    out = []
    for hit in api(action="query", list="search", srsearch=query, srlimit=2).get("query",{}).get("search",[]):
        d = api(action="query", generator="images", titles=hit["title"], gimlimit=50, prop="imageinfo", iiprop="url|extmetadata|size|mime", iiurlwidth=1000)
        for p in d.get("query",{}).get("pages",{}).values():
            ii = (p.get("imageinfo") or [{}])[0]; md = ii.get("extmetadata", {}); lic = md.get("LicenseShortName",{}).get("value","")
            if not ii.get("thumburl") or ii.get("mime") not in ("image/jpeg","image/png") or ii.get("width",0) < 400 or not OKLIC.match(lic): continue
            cap = html.unescape(re.sub(r"<[^>]+>","",md.get("ImageDescription",{}).get("value",""))) or p["title"][5:].rsplit(".",1)[0]
            out.append({"title": p["title"], "thumb": ii["thumburl"], "page": ii.get("descriptionurl",""), "license": lic, "wiki": hit["title"],
                        "author": re.sub(r"<[^>]+>","",md.get("Artist",{}).get("value",""))[:80], "caption": trim(cap)})
    return out

USED = set()
def get_figure(state, query):
    if re.search(r"penis|penile|glans|foreskin|scrot|testi|genital|phallus|erect|sperm|semen|vas deferens|spongios|cavernos|male urethra|urethra|prostat|reproductive|ejaculat|catheter|epididym|bulbo", query, re.I): return None   # standing rule (Yusuf): no figures of male genital/urethral anatomy at all
    def go():
        c = []
        try: c += wiki_images(query)
        except Exception as e: print("wiki failed", str(e)[:80], file=sys.stderr)
        try: c += commons(query, 15)
        except Exception as e: print("commons failed", str(e)[:80], file=sys.stderr)
        if not c: return None
        GEN = {"anatomy","anatomical","diagram","diagrams","structure","structures","labelled","labeled","illustration","schematic","scheme","drawing","section","cross","human","male","female","with","from","showing","model","overview","location","general","parts","part","view","figure","body","system","normal","gross","wall","layers","layer"}
        words = set(re.findall(r"[a-z]{4,}", query.lower())) - GEN
        if not words: words = set(re.findall(r"[a-z]{4,}", query.lower()))
        BAD = re.compile(r"cell carcinoma|clitor|vulva|vagina|uterus cross|stain|slide|section of the|photo|photograph|nude|genital|erotic|sex|patient|surgery|intraoperative|specimen|x-?ray|radiograph|histolog|micrograph|penetration|arousal|engorged|labia|menopaus|vaginal mucosa|injection|ct image|erection|pornograph|nipple|breast", re.I)
        GOOD = re.compile(r"diagram|schematic|illustration|drawing|cross.?section|labell?ed|anatomy|scheme|figure|gray|openstax", re.I)
        def score(x):
            t = x["title"] + " " + x["caption"]
            return len(words & set(re.findall(r"[a-z]{4,}", t.lower()))) + (3 if GOOD.search(t) else 0) + (3 if x.get('wiki') else 0) - (10 if BAD.search(t) else 0)
        c = [x for x in c if not BAD.search(x["title"] + " " + x["caption"])]
        if not re.search(r"female|woman|women|vagin|uter|ovar|gyn|vulv|clitor|labia", query, re.I):   # modesty + relevance: no female-genital figures for a male/general topic
            c = [x for x in c if not re.search(r"female|woman|women|vagin|uter|ovar|clitor|labia|vulv|gynec|pregnan|fetus|fetal", x["title"] + " " + x["caption"], re.I)]
        # English labels only: reject figures whose file name or caption is in another language
        c = [x for x in c if not re.search(r"[^\x00-\x7f\u2010-\u2015\u2018-\u201d]", x["title"] + x["caption"]) and not re.search(r"(^|[ _\-.(])(es|fr|de|pt|it|ru|ar|nl|pl|tr|sv|cs|zh|ja|ko|hu|ro|el|fa|he|id|vi)([ _\-.)]|$)|hiperplasia|prostata|vejiga|ureter[ao] |vessie|blase|vescica|próstata", x["title"] + " " + x["caption"], re.I)]
        # only drawings: png/svg files, or jpg that is explicitly a diagram/illustration from a textbook source; plain jpg files are usually photographs
        c = [x for x in c if re.search(r"\.(png|svg)$", x["title"], re.I) or re.search(r"diagram|illustrat|drawing|schem|openstax|gray|blausen|servier|labell?ed", x["title"] + " " + x["caption"], re.I)]
        c = [x for x in c if not re.search(r"meatus.*(photo|human)|external urethral orifice|real|actual", x["title"] + " " + x["caption"], re.I)]
        c = [x for x in c if not re.search(r"penis|penile|glans|foreskin|scrot|testi|testicle|genital|corpus (cavernosum|spongiosum)|phallus|vas deferens|erect|sperm|semen|male urethra|laid open|urethra", x["title"] + " " + x["caption"], re.I)]   # standing rule: never any penis/genital figure
        stem = lambda ws: {w[:5] for w in ws}
        need = max(1, (len(words) + 1) // 2)     # at least half of the specific query words (5-letter stems) must appear in title/caption
        c = [x for x in c if len(stem(words) & stem(re.findall(r"[a-z]{4,}", (x["title"] + " " + x["caption"]).lower()))) >= need]
        if not c: return None
        c.sort(key=lambda x: -score(x))
        c = [x for x in c if x["title"] not in USED] or c
        m = c[0]
        raw = http(urllib.request.Request(m["thumb"], headers=UA))
        USED.add(m["title"]); m["b64"] = base64.b64encode(raw).decode(); m["mime"] = "image/png" if m["thumb"].lower().endswith(".png") else "image/jpeg"
        return m
    try: return cached(state, "fig13" + query, go)
    except Exception as e: print("figure failed", query, str(e)[:100], file=sys.stderr); return None

def fig_html(f, why=""):
    if not f: return ""
    wy = f"<div class=cap style='color:#444;font-style:italic'>In the lecture: {E(why)}</div>" if why else ""
    return (f"<div class=fig><img src='data:{f['mime']};base64,{f['b64']}'><div class=cap>{E(html.unescape(f['caption']))}</div>{wy}"
            f"<div class=credit>{E(f['title'][5:])} | {E(f['author'])} | {E(f['license'])} | commons.wikimedia.org</div></div>")

TOPIC_PROMPT = """A medical-school lecture is called __NAME__. List 6-10 specific subtopics this lecture would cover, in teaching order, as JSON only:
{"title":str,"topics":[{"heading":str,"query":str}]}
query rules: a short English Wikimedia-style search phrase for a labelled diagram of that subtopic; it MUST contain the specific anatomical/medical terms of the subtopic (e.g. 'nephron structure diagram', 'renal artery blood supply', 'juxtaglomerular apparatus'); never the bare word 'anatomy' alone."""

FIG_PROMPT = """From the lecture transcript below list the main topics (max 10, lecture order) as JSON only:
{"title":str,"topics":[{"heading":str,"query":str,"why":str}]}  where why = ONE short English sentence saying what the lecturer actually said or stressed about this topic (so the figure is tied to a real point in the lecture); query = short English Wikimedia-Commons style search phrase for a labelled anatomy/pathology/physiology diagram of that topic. Only topics really covered."""

def render_pictures(d, state):
    h = f"<div class=banner>{E(d['title'])}</div>"
    n = 0; seen = set()
    from concurrent.futures import ThreadPoolExecutor
    def _g(t):
        try: return get_figure(state, t["query"])
        except Exception as e: print("figure failed", str(e)[:80], flush=True); return None
    tops, qs = [], set()
    for t in d["topics"]:   # one figure per distinct query, at most 12 topics (blocks each list their own)
        k = re.sub(r"\W+", " ", t["query"].lower()).strip()
        if k in qs: continue
        qs.add(k); tops.append(t)
    d = dict(d, topics=tops[:12])
    with ThreadPoolExecutor(3) as ex: figs = list(ex.map(_g, d["topics"]))   # figure lookups side by side (3 at once, polite to Wikimedia)
    for i, (t, f) in enumerate(zip(d["topics"], figs), 1):
        if not f or f["title"] in seen: continue
        seen.add(f["title"])
        n += 1; h += f"<div class=sec><b>{n:02d}</b>{E(t['heading'])}</div>" + fig_html(f, t.get('why', ''))
    return page(d["title"], h), n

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

def stage(n, label): print(f"STAGE {n} {label}", flush=True)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("audio"); ap.add_argument("outdir"); ap.add_argument("--mode", default="all"); ap.add_argument("--title", default="")
    ap.add_argument("--nofigs", action="store_true"); ap.add_argument("--topic", default=""); ap.add_argument("--transcript", default=""); a = ap.parse_args()
    out = pathlib.Path(a.outdir); state = pathlib.Path(os.environ.get("TSTATE") or (out / ".state")); state.mkdir(parents=True, exist_ok=True); BLOCKSTATE.append(state)
    if a.topic:   # "pictures for a lecture by name": no audio, topics come from the name
        stage(2, "topics")
        d = cached(state, "ptopic2" + a.topic, lambda: llm_json(TOPIC_PROMPT.replace("__NAME__", a.topic), "Only the lecture name is given; produce the subtopic list from the name."))
        d["title"] = a.title or a.topic
        stage(3, "pictures"); ph, n = render_pictures(d, state)
        if not n: print("no pictures found"); sys.exit(3)
        stage(4, "build"); out.mkdir(parents=True, exist_ok=True); to_pdf(ph, out / "pictures.pdf"); print("done"); return
    name = pathlib.Path(a.audio).stem
    title = a.title or name
    stage(1, "audio")
    if a.transcript:   # reuse an existing transcript: rebuild notes/questions/pictures without any audio call
        text = open(a.transcript, encoding="utf-8").read(); total = duration(a.audio) if os.path.exists(a.audio) else 1440; engines = ["gemini native (earlier run)"]
    else: text, total, engines = build_transcript(a.audio, out, state)
    (out / f"{name}.transcript.txt").write_text(text, encoding="utf-8")
    meta = f"Duration {int(total)//60} min"
    h = hashlib.md5(text.encode()).hexdigest()
    stage(3, "organise")
    def get_notes():
        d = cached(state, "notes27"+h, lambda: review(REVIEW_NOTES, "NOTES", llm_json(NOTES_PROMPT, text, GROQ_TEXT[0]), text))
        d = json.loads(_fix_asr_slip(json.dumps(d, ensure_ascii=False)))
        probs = validate_notes(d, text)
        if probs:
            print("notes repair:", "; ".join(probs)[:200], flush=True)
            d = cached(state, "notes27fix"+h, lambda: review(REVIEW_NOTES + "\n\nKNOWN STRUCTURAL PROBLEMS IN THIS DRAFT - fix every one of them:\n- " + "\n- ".join(probs), "NOTES", d, text))
            d = json.loads(_fix_asr_slip(json.dumps(d, ensure_ascii=False)))
        return d
    if a.mode == "all":   # the three text jobs are independent and each Groq model has its own 8K TPM budget: run them side by side
        from concurrent.futures import ThreadPoolExecutor
        jobs = [lambda: get_notes(),
                lambda: cached(state, "q29"+h, lambda: review(REVIEW_Q, "QUESTIONS", llm_json(Q_PROMPT, text + "\n\nREVIEWED NOTES (same lecture, already checked; stay consistent with their names, numbers and [CHECK] flags):\n" + json.dumps(get_notes(), ensure_ascii=False), GROQ_TEXT[1]), text, get_notes())),
                lambda: (cached(state, "figs3"+h, lambda: llm_json(FIG_PROMPT, text, GROQ_TEXT[2])) if not a.nofigs else None)]
        with ThreadPoolExecutor(3) as ex: [f.result() for f in [ex.submit(j) for j in jobs]]
    if a.mode in ("verbatim", "all"): to_pdf(render_verbatim(text, title, meta), out / f"{name}.verbatim.pdf")
    if a.mode in ("notes", "all"): to_pdf(render_notes(get_notes(), meta, None if a.nofigs else state), out / f"{name}.notes.pdf")
    if a.mode in ("questions", "all"): to_pdf(render_questions(cached(state, "q29"+h, lambda: review(REVIEW_Q, "QUESTIONS", llm_json(Q_PROMPT, text + "\n\nREVIEWED NOTES (same lecture, already checked; stay consistent with their names, numbers and [CHECK] flags):\n" + json.dumps(get_notes(), ensure_ascii=False)), text, get_notes())), meta), out / f"{name}.questions.pdf")
    if a.mode in ("images", "all") and not a.nofigs:
        ph, n = render_pictures(cached(state, "figs3"+h, lambda: llm_json(FIG_PROMPT, text)), state)
        if n: to_pdf(ph, out / f"{name}.pictures.pdf")
    stage(4, "build")
    print("done", [str(p) for p in out.glob("*.pdf")])

if __name__ == "__main__":
    try: main()
    except QuotaPause as e: print("QUOTA_PAUSE", e); sys.exit(75)   # exit 75 = resume later (state kept)
