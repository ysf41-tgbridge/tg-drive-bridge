"""Constrained transcript repair with an edit log (Fable order 4).
Allowed edits: (a) Arabic-script/transliterated span -> its English glossary term, (b) letter-spacing fixes (same letters, spaces removed),
(c) unify known abbreviations, (d) light punctuation. Forbidden: removing fillers, rewording, adding words/diagnoses.
Every proposed edit is logged; it is auto-applied only when confidence >= 0.95, replacement is a glossary term (for kind 'term'),
the original span is a verbatim substring of its segment, and the term has supporting context. The LLM only PROPOSES; Python decides."""
import re, json

AR = re.compile(r"[\u0600-\u06FF]")
ABBR = {"uti": "UTI", "bph": "BPH", "ivp": "IVP", "ct": "CT", "mri": "MRI", "usg": "US"}
CONF_MIN = 0.95

def _squash(s): return re.sub(r"[\s\u200c\u200d]+", "", s)
def _alnum(s): return re.sub(r"[^\w]", "", s, flags=re.U).lower()

def classify(orig, repl, glossary):
    """-> kind in {'term','spacing','abbr','punct'} or None (forbidden edit)"""
    if orig == repl: return None
    if _squash(orig) == _squash(repl) and AR.search(orig) and len(repl.split()) < len(orig.split()): return "spacing"   # letters identical, only gaps removed, never more words
    if _alnum(orig) == _alnum(repl) and len(orig.split()) == len(repl.split()): return "punct"
    if orig.strip().lower() in ABBR and ABBR[orig.strip().lower()] == repl.strip(): return "abbr"
    if repl.strip().lower() in {g.lower() for g in glossary} and AR.search(orig) and not AR.search(repl) and len(orig.split()) <= 4 and len(repl.split()) <= 4:
        return "term"
    return None


# ---- evidence gate (Fable: model confidence is not calibrated; accept a term only on objective evidence) ----
EVIDENCE = False        # off by default; the lab turns it on (repairlab EVIDENCE=1)
PHON_MIN = 0.72
_AR2LAT = {"ب":"b","ت":"t","ث":"t","ج":"g","ح":"","خ":"k","د":"d","ذ":"d","ر":"r","ز":"z","س":"s","ش":"s","ص":"s","ض":"d","ط":"t","ظ":"z","ع":"","غ":"g","ف":"f","ق":"k","ك":"k","ل":"l","م":"m","ن":"n","ه":"","ة":"t","و":"","ي":"","ى":"","ا":"","أ":"","إ":"","آ":"","ء":"","ئ":"","ؤ":""}
def skeleton(s):
    """consonant skeleton of an Arabic-script rendering or a Latin term, on a shared small alphabet (vowels, h, w, y dropped; c/q/k->k, j/g->g, p/b->b, v/f->f, x->ks, th/t->t, sh/s->s)."""
    out = []
    s = re.sub(r"(^|\s)[وفبك]?ال[ـ]?", r"\1", s)   # drop the Arabic definite article (and a clitic before it) so it does not become a spurious 'l'
    for ch in s.lower():
        if ch in _AR2LAT: out.append(_AR2LAT[ch]); continue
        if "a" <= ch <= "z": out.append({"c":"k","q":"k","j":"g","p":"b","v":"f","x":"ks","h":"","w":"","y":"","a":"","e":"","i":"","o":"","u":""}.get(ch, ch))
    t = "".join(out)
    return re.sub(r"(.)\1+", r"\1", t)
def _lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1): cur[j] = min(prev[j-1] + (x != y), prev[j] + 1, cur[j-1] + 1)
        prev = cur
    return prev[-1]
def phon_sim(orig, repl):
    a, b = skeleton(orig), skeleton(repl)
    if not a or not b: return 0.0
    return 1.0 - _lev(a, b) / max(len(a), len(b))
def evidence_ok(orig, repl, supports=()):
    """objective evidence: close phonetic skeleton match (>= PHON_MIN), and when a second-engine hypothesis is supplied, the term must appear in it."""
    if phon_sim(orig, repl) < PHON_MIN: return False, f"phonetic similarity {phon_sim(orig, repl):.2f} < {PHON_MIN}"
    if supports and not any(repl.lower() in str(h).lower() for h in supports): return False, "second engine does not support the term"
    return True, "ok"

def validate_edit(edit, segments, glossary, full_text):
    """returns (ok, reason, kind)"""
    sid = edit.get("source_segment_id"); seg = segments.get(sid)
    if seg is None: return False, "unknown segment", None
    orig, repl = str(edit.get("original_span", "")), str(edit.get("replacement", ""))
    if not orig.strip() or orig not in seg: return False, "original span not verbatim in segment", None
    kind = classify(orig, repl, glossary)
    if kind is None: return False, "edit type not allowed (reword/removal/not glossary)", None
    try: conf = float(edit.get("confidence", 0))
    except Exception: conf = 0.0
    if EVIDENCE and kind == "term":
        ok, why = evidence_ok(orig, repl, edit.get("supports") or ())
        if not ok: return False, why, kind
        if conf < 0.6: return False, f"confidence {conf:.2f} < 0.6", kind
    elif conf < CONF_MIN: return False, f"confidence {conf:.2f} < {CONF_MIN}", kind
    if kind == "term" and not EVIDENCE:
        low = full_text.lower(); term = repl.strip().lower()
        others = [g for g in glossary if g.lower() != term and g.lower() in seg.lower()]
        if low.count(term) < 1 and not others: return False, "no supporting context for glossary term", kind
    return True, "ok", kind

def apply_edits(segments, edits, glossary, full_text=None):
    """segments: {id: text}. Returns (new_segments, log). Raw input segments are never mutated (raw chunk transcripts stay immutable)."""
    full_text = full_text if full_text is not None else "\n".join(segments.values())
    out = dict(segments); log = []
    for e in edits:
        ok, why, kind = validate_edit(e, out, glossary, full_text)
        rec = {"original_span": e.get("original_span"), "replacement": e.get("replacement"), "term_id": e.get("term_id"),
               "confidence": e.get("confidence"), "source_segment_id": e.get("source_segment_id"), "kind": kind, "applied": ok, "reason": why}
        if ok:
            sid = e["source_segment_id"]; out[sid] = out[sid].replace(e["original_span"], e["replacement"], 1)
        log.append(rec)
    # hard guard: the repair may never change a segment's letter count by more than 35% (no silent loss)
    for sid, t in list(out.items()):
        a, b = len(_squash(segments[sid])), len(_squash(t))   # non-space characters: letter-spacing fixes do not count as loss
        if a and abs(a - b) / a > 0.35 and len(segments[sid].split()) > 6:
            out[sid] = segments[sid]
            for r in log:
                if r["source_segment_id"] == sid and r["applied"]: r["applied"] = False; r["reason"] = "reverted: segment word count drifted (>35% of letters)"
    return out, log

def split_segments(text):
    """one segment per transcript line; id = S0001... ; keeps [MM:SS] prefix inside the segment"""
    segs = {}
    for i, l in enumerate([x for x in text.splitlines() if x.strip()], 1): segs[f"S{i:04d}"] = l
    return segs

def join_segments(segs): return "\n".join(segs[k] for k in sorted(segs))

PROMPT = """You propose CONSTRAINED edits for an Egyptian-Arabic medical lecture transcript. Return JSON {"edits": [{"segment_id": str, "original_span": str, "replacement": str, "term_id": str, "confidence": number}]}.
Allowed only: (1) replace an Arabic-script transliteration of an English medical term with that exact English term, the replacement MUST be one of the GLOSSARY terms; (2) join letters of one Arabic word that were split by spaces; (3) unify an abbreviation; (4) light punctuation.
Forbidden: removing fillers or repetitions, rewording, translating, adding words, adding diagnoses. original_span must be copied exactly from the segment. confidence 0 to 1, be honest; use >= 0.95 only when the segment context makes the term certain.
GLOSSARY:
%s

SEGMENTS (id: text):
%s"""

def repair(text, glossary, llm, block_segments=25):
    """llm(prompt) -> parsed JSON dict. Returns (repaired_text, log)."""
    segs = split_segments(text); ids = sorted(segs); edits = []
    for i in range(0, len(ids), block_segments):
        blk = ids[i:i + block_segments]
        j = llm(PROMPT % ("\n".join(sorted(glossary)), "\n".join(f"{k}: {segs[k]}" for k in blk)))
        for e in (j.get("edits") if isinstance(j, dict) else None) or []:
            if isinstance(e, dict):
                e = dict(e); e["source_segment_id"] = e.pop("segment_id", e.get("source_segment_id")); edits.append(e)
    new, log = apply_edits(segs, edits, glossary, text)
    return join_segments(new), log
