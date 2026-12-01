#!/usr/bin/env python3
"""Free lecture pipeline: audio -> verbatim / medical notes / important questions PDFs.
Engines (all free tier): Gemini 3 Flash (primary), 3.5 Flash Lite, 3.5 Transcribe, Groq Whisper (last resort).
Usage: lecture.py AUDIO OUTDIR [--mode verbatim|notes|questions|all]
Env: GEMINI_API_KEY, optional GROQ_API_KEY. State and cache live in OUTDIR/.state (resumable)."""
import os, sys, re, json, time, base64, hashlib, subprocess, html, urllib.request, urllib.error, argparse, pathlib

KEY = os.environ.get("GEMINI_API_KEY", "")
CHAIN = ["gemini-3-flash-preview", "gemini-3.5-flash-lite", "gemini-3.5-transcribe"]
API = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
CHUNK_S, MAX_S = 300, 360          # target / hard max chunk seconds
VOCAB = ""                          # optional medical glossary, one term per line (kept short)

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

def cut_opus(src, s, e, dst):
    sh("ffmpeg","-v","error","-y","-ss",f"{s:.2f}","-t",f"{e-s:.2f}","-i",src,"-ac","1","-ar","16000",
       "-af","highpass=f=70,loudnorm=I=-18:TP=-2:LRA=11","-c:a","libopus","-b:a","24k",dst)

PROMPT = ("Transcribe this lecture excerpt verbatim, exactly as spoken. The speaker uses Egyptian Arabic mixed with English medical terms. "
 "Write Arabic speech in Arabic script. Write every English word and medical term in English (Latin) letters, in place, exactly as spoken; "
 "never transliterate English into Arabic letters, never translate, never summarise, never skip speech. "
 "Start with [MM:SS] and put a new [MM:SS] stamp about every 30 seconds (time within this excerpt). "
 "Quran verses and hadith get full Arabic diacritics (tashkeel) and the exact canonical wording; nothing else gets diacritics. "
 "Plain text only, no markdown, no HTML entities.")

def call(model, parts, cfg=None, tries=5):
    body = {"contents":[{"role":"user","parts":parts}]}
    if cfg: body["generationConfig"] = cfg
    for i in range(tries):
        req = urllib.request.Request(API.format(model), json.dumps(body).encode(),
              {"Content-Type":"application/json","x-goog-api-key":KEY})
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
            if e.code in (500, 503, 504): time.sleep(8 * (i + 1)); continue
            raise
        except (KeyError, IndexError): time.sleep(5)
    raise RuntimeError("retries exhausted on " + model)

def cached(state, key, fn):
    f = state / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".json")
    if f.exists(): return json.loads(f.read_text())["v"]
    v = fn(); f.write_text(json.dumps({"v": v}, ensure_ascii=False)); return v

def groq(path):
    k = os.environ.get("GROQ_API_KEY")
    if not k: raise RuntimeError("no groq key")
    r = subprocess.run(["curl","-s","https://api.groq.com/openai/v1/audio/transcriptions","-H","Authorization: Bearer "+k,
        "-F","model=whisper-large-v3","-F","file=@"+path,"-F","response_format=verbose_json","-F","prompt=Egyptian Arabic lecture with English medical terms kept in English"],
        capture_output=True, text=True).stdout
    j = json.loads(r); return "\n".join(f"[{int(s['start'])//60:02d}:{int(s['start'])%60:02d}] {s['text'].strip()}" for s in j["segments"])

def transcribe_chunk(state, path, tag):
    data = base64.b64encode(open(path,"rb").read()).decode()
    parts = [{"text": PROMPT + (("\nGlossary (keep spelling):\n"+VOCAB) if VOCAB else "")}, {"inline_data":{"mime_type":"audio/ogg","data":data}}]
    paused = False
    for m in CHAIN:
        try:
            return cached(state, tag + m + PROMPT, lambda: {"engine": m, "text": call(m, parts)})
        except QuotaPause: paused = True; continue
        except Exception as e: print("engine failed", m, str(e)[:120], file=sys.stderr)
    if paused and not os.environ.get("GROQ_API_KEY"): raise QuotaPause("all Gemini engines hit their daily free quota")
    return cached(state, tag + "groq", lambda: {"engine": "groq-whisper (last resort)", "text": groq(path)})

def shift(text, off):
    def f(m):
        t = int(m.group(1)) * 60 + int(m.group(2)) + int(off)
        return f"[{t//3600:02d}:{t%3600//60:02d}:{t%60:02d}]" if t >= 3600 else f"[{t//60:02d}:{t%60:02d}]"
    return re.sub(r"\[(\d{1,2}):(\d{2})\]", f, text)

def build_transcript(src, out, state):
    total = duration(src); chunks = plan_chunks(src, total); parts, engines = [], set()
    for i, (s, e) in enumerate(chunks):
        p = state / f"c{i:03d}.ogg"
        if not p.exists(): cut_opus(src, s, e, str(p))
        r = transcribe_chunk(state, str(p), f"{hashlib.md5(open(p,'rb').read()).hexdigest()}")
        engines.add(r["engine"]); parts.append(shift(r["text"].strip(), s))
        print(f"chunk {i+1}/{len(chunks)} ok ({r['engine']})", flush=True)
    return "\n\n".join(parts), total, sorted(engines)

# ---------- notes / questions ----------
NOTES_PROMPT = """You are a medical-school study-notes writer. From the lecture transcript below produce STUDY NOTES IN ENGLISH (medical terms stay English) as JSON only.
Schema: {"title":str,"sections":[{"heading":str,"topics":[{"heading":str,"bullets":[str|{"text":str,"children":[str]}],
"callouts":[{"type":"MCQ POINT"|"IMPORTANT","text":str}],"table":{"caption":str,"columns":[str],"rows":[[str]]}|null}]}],"summary":[str]}
Rules: follow the lecturer's order; only facts said in the lecture (no invention); every number/classification kept exactly; MCQ POINT = a testable fact; IMPORTANT = a warning or must-know; use a table for any comparison or classification; plain text, no HTML, no markdown."""
Q_PROMPT = """From the lecture transcript below write the IMPORTANT QUESTIONS the doctor stressed or hinted at, in English, as JSON only:
{"title":str,"mcq":[{"q":str,"choices":[str,str,str,str],"answer":"A|B|C|D","why":str}],"short":[{"q":str,"a":str}],"hints":[{"time":"MM:SS","text":str}]}
Only from the lecture. 15-25 MCQs, 8-12 short questions, and 'hints' = places where the lecturer said it is important / in the exam. Plain text only."""

def llm_json(prompt, transcript):
    for m in CHAIN[:2]:
        try:
            t = call(m, [{"text": prompt + "\n\nTRANSCRIPT:\n" + transcript}], {"responseMimeType":"application/json"})
            j = json.loads(t)
            if isinstance(j, list): j = j[0]
            return j
        except Exception as e: print("json engine failed", m, str(e)[:100], file=sys.stderr)
    raise RuntimeError("notes generation failed on all engines")

E = lambda s: html.escape(str(s), quote=True)   # the ONLY escaping step, applied once on raw text

CSS = """@page{size:A4;margin:16mm 14mm 18mm}*{box-sizing:border-box}body{font-family:'Noto Sans','DejaVu Sans',sans-serif;font-size:11pt;line-height:1.5;color:#1b1b1b}
.banner{background:#0f766e;color:#fff;padding:14px 18px;border-radius:10px;font-size:20pt;font-weight:700;margin-bottom:12px}
.sec{background:#0f766e;color:#fff;padding:6px 12px;border-radius:8px;font-weight:700;margin:16px 0 8px;break-after:avoid}.sec b{opacity:.7;margin-right:8px}
.topic{background:#e6f4f1;border-radius:14px;padding:3px 12px;font-weight:700;margin:10px 0 4px;display:inline-block;break-after:avoid}
ul{margin:2px 0 6px 18px;padding:0}li{margin:2px 0}.box{border-radius:8px;padding:7px 11px;margin:7px 0;break-inside:avoid;border-left:5px solid}
.mcq{background:#f3ecff;border-color:#7c3aed}.imp{background:#fdecec;border-color:#dc2626}.box h6{margin:0 0 2px;font-size:8.5pt;letter-spacing:.06em}
table{border-collapse:collapse;width:100%;margin:8px 0;break-inside:avoid}th{background:#0f766e;color:#fff}th,td{border:1px solid #9bb;padding:4px 7px;text-align:left;font-size:10pt}caption{caption-side:top;text-align:left;font-weight:700;padding:3px 0}
.ar{direction:rtl;text-align:right;font-family:'Noto Naskh Arabic','Noto Sans Arabic','Noto Sans',serif;font-size:12.5pt;line-height:2}
.ts{direction:ltr;display:inline-block;background:#0f766e;color:#fff;border-radius:10px;padding:0 8px;font-size:8.5pt;margin:0 0 3px;font-family:'DejaVu Sans',sans-serif}
p.seg{margin:6px 0 12px;break-inside:avoid}.en{direction:ltr;unicode-bidi:isolate;font-family:'Noto Sans','DejaVu Sans',sans-serif;font-size:10.5pt}
.meta{color:#555;font-size:9pt;margin-bottom:10px}.q{margin:8px 0;break-inside:avoid}.ans{color:#0f766e;font-weight:700}"""

def page(title, body, rtl=False):
    return f"<!doctype html><html lang=\"{'ar' if rtl else 'en'}\"><meta charset=\"utf-8\"><title>{E(title)}</title><style>{CSS}</style><body>{body}</body></html>"

def render_notes(d, meta):
    h = f"<div class=banner>{E(d['title'])}</div><div class=meta>{E(meta)}</div>"
    for i, s in enumerate(d["sections"], 1):
        h += f"<div class=sec><b>{i:02d}</b>{E(s['heading'])}</div>"
        for t in s["topics"]:
            h += f"<div class=topic>{E(t['heading'])}</div><ul>"
            for b in t.get("bullets", []):
                if isinstance(b, dict): h += f"<li>{E(b['text'])}<ul>" + "".join(f"<li>{E(c)}</li>" for c in b.get('children', [])) + "</ul></li>"
                else: h += f"<li>{E(b)}</li>"
            h += "</ul>"
            for c in t.get("callouts", []):
                cls = "mcq" if c["type"].startswith("MCQ") else "imp"
                h += f"<div class='box {cls}'><h6>{E(c['type'])}</h6>{E(c['text'])}</div>"
            tb = t.get("table")
            if tb: h += f"<table><caption>{E(tb['caption'])}</caption><tr>" + "".join(f"<th>{E(c)}</th>" for c in tb["columns"]) + "</tr>" + "".join("<tr>" + "".join(f"<td>{E(c)}</td>" for c in r) + "</tr>" for r in tb["rows"]) + "</table>"
    if d.get("summary"): h += "<div class=sec><b>★</b>Quick summary</div><ul>" + "".join(f"<li>{E(x)}</li>" for x in d["summary"]) + "</ul>"
    return page(d["title"], h)

def render_questions(d, meta):
    h = f"<div class=banner>{E(d['title'])}</div><div class=meta>{E(meta)}</div><div class=sec><b>MCQ</b>Multiple choice</div>"
    for i, q in enumerate(d["mcq"], 1):
        h += f"<div class=q><b>{i}. {E(q['q'])}</b><br>" + "<br>".join(f"{'ABCD'[j]}. {E(c)}" for j, c in enumerate(q["choices"])) + f"<br><span class=ans>Answer: {E(q['answer'])}</span> {E(q.get('why',''))}</div>"
    h += "<div class=sec><b>Q</b>Short questions</div>" + "".join(f"<div class=q><b>{E(x['q'])}</b><br>{E(x['a'])}</div>" for x in d["short"])
    h += "<div class=sec><b>!</b>Where the doctor stressed it</div><ul>" + "".join(f"<li><span class=ts>{E(x['time'])}</span> {E(x['text'])}</li>" for x in d.get("hints", [])) + "</ul>"
    return page(d["title"], h)

def render_verbatim(text, title, meta):
    h = f"<div class=banner>{E(title)}</div><div class=meta>{E(meta)}</div>"   # no forced page break after the title: no blank first page
    for seg in re.split(r"\n\s*(?=\[\d)", text):
        m = re.match(r"\[([\d:]+)\]\s*(.*)", seg.strip(), re.S)
        if not m: continue
        body = E(m.group(2)); body = re.sub(r"([A-Za-z][A-Za-z0-9\-'’/ ()%.,+]*[A-Za-z0-9)%])", r"<span class=en>\1</span>", body)
        h += f"<div class=ts>{E(m.group(1))}</div><p class='seg ar'>{body}</p>"
    return page(title, h, rtl=True)

def to_pdf(html_s, out):
    p = pathlib.Path(out).with_suffix(".html"); p.write_text(html_s, encoding="utf-8")
    sh("google-chrome","--headless=new","--no-sandbox","--disable-gpu","--no-pdf-header-footer","--print-to-pdf="+str(out),"file://"+str(p.resolve()))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("audio"); ap.add_argument("outdir"); ap.add_argument("--mode", default="all"); ap.add_argument("--title", default=""); a = ap.parse_args()
    out = pathlib.Path(a.outdir); state = pathlib.Path(os.environ.get("TSTATE") or (out / ".state")); state.mkdir(parents=True, exist_ok=True)
    name = pathlib.Path(a.audio).stem
    title = a.title or name
    text, total, engines = build_transcript(a.audio, out, state)
    (out / f"{name}.transcript.txt").write_text(text, encoding="utf-8")
    meta = f"Duration {int(total)//60} min | engines: {', '.join(engines)}"
    if a.mode in ("verbatim", "all"): to_pdf(render_verbatim(text, title, meta), out / f"{name}.verbatim.pdf")
    if a.mode in ("notes", "all"): to_pdf(render_notes(cached(state, "notes"+hashlib.md5(text.encode()).hexdigest(), lambda: llm_json(NOTES_PROMPT, text)), meta), out / f"{name}.notes.pdf")
    if a.mode in ("questions", "all"): to_pdf(render_questions(cached(state, "q"+hashlib.md5(text.encode()).hexdigest(), lambda: llm_json(Q_PROMPT, text)), meta), out / f"{name}.questions.pdf")
    print("done", [str(p) for p in out.glob("*.pdf")])

if __name__ == "__main__":
    try: main()
    except QuotaPause as e: print("QUOTA_PAUSE", e); sys.exit(75)   # exit 75 = resume later (state kept)
