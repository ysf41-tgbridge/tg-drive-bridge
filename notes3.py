"""Three-stage hierarchical notes (Fable order 2). Pure orchestration; llm(prompt) -> parsed JSON dict is injected so it is unit-testable offline.
 stage a: coverage map from the transcript (topics with source_segment_ids, no summarizing)
 stage b: each topic written separately with a per-topic word target (thickness + term-recall guards)
 stage c: coverage audit that only adds from uncovered transcript segments
The result matches the existing notes dict (chapters -> sections -> subsections -> bullets)."""
import re, json

AR = re.compile(r"[\u0600-\u06FF]")
def segs_of(text):
    return {f"S{i:04d}": l.strip() for i, l in enumerate([x for x in text.splitlines() if x.strip()], 1)}
def _words(t): return len(re.sub(r"\[\d+:\d+\]", " ", t).split())
def _terms(t): return {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z\-]{5,}", t)}
def _norm(t): return re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()

MAP_PROMPT = """Build a COVERAGE MAP of this lecture excerpt. Do not summarize. List every distinct topic the lecturer teaches, in order. Return JSON {"topics": [{"chapter": str, "topic": str, "segment_ids": [str]}]}.
chapter = the major subject (e.g. Male Urethra, Female Urethra). topic = the exact name of the part/subject taught (e.g. Prostatic Part, Blood Supply). segment_ids = the ids of the segments where this topic is spoken (copy ids exactly). Every segment id must appear in at least one topic. English only.
SEGMENTS (id: text):
%s"""

WRITE_PROMPT = """Write study-note bullets for ONE topic of a medical lecture. Use ONLY the segments below. Keep every spoken number, measurement, relation, synonym and exam cue. English medical bullets only: no Arabic script, no markdown. About %d words in total, as 3 to 8 short bullets. Return JSON {"bullets": [str]}.
CHAPTER: %s
TOPIC: %s
SEGMENTS:
%s"""

AUDIT_PROMPT = """These transcript segments contain facts that the notes do not yet cover. Write at most %d short English bullets that add ONLY what these segments say (no outside knowledge), each containing the exact English medical term it is about. Name the topic each bullet belongs to by copying one of TOPICS exactly. Return JSON {"adds": [{"topic": str, "bullet": str}]}.
TOPICS:
%s
SEGMENTS (id: text):
%s"""

def stage_a(text, llm, window_segments=18):
    segs = segs_of(text); ids = sorted(segs); topics = {}
    for i in range(0, len(ids), window_segments):
        blk = ids[i:i + window_segments]
        j = llm(MAP_PROMPT % "\n".join(f"{k}: {segs[k]}" for k in blk)) or {}
        for t in (j.get("topics") or []) if isinstance(j, dict) else []:
            if not isinstance(t, dict): continue
            sid = [x for x in (t.get("segment_ids") or []) if x in segs]
            if not sid: continue
            ch = str(t.get("chapter", "")).strip() or "Lecture"
            key = (re.sub(r"\s+", " ", ch.lower()), _norm(str(t.get("topic", ""))))
            e = topics.setdefault(key, {"chapter": ch, "topic": str(t.get("topic", "")).strip() or "General", "segment_ids": []})
            e["segment_ids"] += [x for x in sid if x not in e["segment_ids"]]
    covered = {x for t in topics.values() for x in t["segment_ids"]}
    miss = [k for k in ids if k not in covered]
    if miss:   # nothing silently dropped: orphans go to an explicit catch-all topic (stage c / reviewers see it)
        topics[("lecture", "other points")] = {"chapter": "Lecture", "topic": "Other Points", "segment_ids": miss}
    return list(topics.values()), segs

def stage_b(topics, segs, llm, words_per_source=0.45, lo=0.6, hi=1.4):
    """per-topic word target = 45% of source words (clamped 30-260); one retry when thin, over-long, Arabic, or terms are missing"""
    out = []
    for t in topics:
        src = "\n".join(f"{k}: {segs[k]}" for k in t["segment_ids"]); sw = _words(src)
        target = max(30, min(260, int(sw * words_per_source)))
        terms = _terms(src); best = []
        for attempt in range(2):
            j = llm(WRITE_PROMPT % (target, t["chapter"], t["topic"], src)) or {}
            bl = [str(b).strip() for b in ((j.get("bullets") if isinstance(j, dict) else None) or []) if str(b).strip() and not AR.search(str(b))]
            w = sum(len(b.split()) for b in bl); blob = " ".join(bl).lower()
            rec = (sum(1 for x in terms if x in blob) / len(terms)) if terms else 1.0
            ok = bool(bl) and lo * target <= w <= hi * target and rec >= 0.6
            if len(bl) and (not best or w > sum(len(b.split()) for b in best)): best = bl
            if ok: best = bl; break
        out.append(dict(t, bullets=best, target=target))
    return out

def stage_c(sections, segs, llm, max_adds=10):
    """add from the transcript only: segments whose English terms are absent from every bullet of their topic"""
    blob_by = {id(s): " ".join(s["bullets"]).lower() for s in sections}
    uncovered = []
    for s in sections:
        for sid in s["segment_ids"]:
            miss = {x for x in _terms(segs[sid]) if x not in blob_by[id(s)]}
            if miss: uncovered.append(sid)
    uncovered = sorted(set(uncovered))
    adds_total = 0
    if uncovered:
        topic_names = [s["topic"] for s in sections]
        for i in range(0, len(uncovered), 15):
            blk = uncovered[i:i + 15]
            j = llm(AUDIT_PROMPT % (max_adds, "\n".join(topic_names), "\n".join(f"{k}: {segs[k]}" for k in blk))) or {}
            for a in (j.get("adds") if isinstance(j, dict) else None) or []:
                if not isinstance(a, dict): continue
                b = str(a.get("bullet", "")).strip(); tp = _norm(str(a.get("topic", "")))
                if len(b.split()) < 4 or AR.search(b): continue
                sec = next((s for s in sections if _norm(s["topic"]) == tp), None)
                src = " ".join(segs[k] for k in blk).lower()
                if not sec or not (_terms(b) & _terms(src)): continue   # must name a term the segments really contain
                if b.lower() in " ".join(sec["bullets"]).lower(): continue
                sec["bullets"].append(b); adds_total += 1
    return sections, adds_total

def assemble(sections):
    """-> notes dict in the existing shape: chapter per subject, subsection per topic"""
    chapters = {}; order = []
    for s in sections:
        k = re.sub(r"\s+", " ", s["chapter"].lower())
        if k not in chapters: chapters[k] = {"title": s["chapter"], "sections": [{"pill_title": "", "subsections": []}]}; order.append(k)
        if s["bullets"]: chapters[k]["sections"][0]["subsections"].append({"heading": s["topic"], "bullets": s["bullets"]})
    return {"title": "Lecture Notes", "chapters": [dict(chapters[k], number=f"{i:02d}") for i, k in enumerate(order, 1)], "high_yield": []}

def build(text, llm, target_words=None):
    topics, segs = stage_a(text, llm)
    secs = stage_b(topics, segs, llm)
    secs, adds = stage_c(secs, segs, llm)
    d = assemble(secs)
    words = sum(len(b.split()) for s in secs for b in s["bullets"])
    rep = {"topics": len(topics), "segments": len(segs), "words": words, "audit_adds": adds, "target_words": target_words,
           "within_80_120": (target_words is not None and 0.8 * target_words <= words <= 1.2 * target_words)}
    return d, rep
