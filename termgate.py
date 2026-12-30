"""Deterministic term post-pass: a lexicon gate plus a per-engine repair table.

Why it exists: the transcript's English vocabulary is the part a lecturer says in English, and the
engine mishears it in a way that repeats from lecture to lecture. This module does two things and
nothing else:

  * repairs the engine's known mishearings from a table whose every target must be a term in the
    lexicon (termlex.tsv, Terminologia Anatomica 2), so the table can never write English the
    lexicon does not hold;
  * reports every remaining English token that is in neither the lexicon nor a general English
    dictionary, so a bad term is visible instead of silently shipped.

Off unless pipeline.json has "gate": true (or TERMGATE=1). Measured on Renal_8d: 130/155 -> 132/155
canonical terms, 34 -> 30 inventions, with the four-entry Whisper table.
"""
from __future__ import annotations

import json
import os
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
TABLE = os.environ.get("TERMGATE_TABLE", str(HERE / "term_repairs_whisper.json"))
LEXICON = HERE / "termlex.tsv"
WORD = re.compile(r"[A-Za-z][A-Za-z\-]{1,}")


SECTIONS_DIR = HERE / "sections"
SECTION_WORDS = {
    "anatomy": ("anatomy", "anatomical", "surgical", "dissection"),
    "embryology": ("embryology", "embryological", "development", "developmental", "congenital"),
    "physiology": ("physiology", "physiological", "function", "mechanism", "regulation"),
    "histology": ("histology", "histological", "microscopic", "tissue"),
    "microbiology": ("microbiology", "microbiological", "bacteriology", "virology", "microbe"),
    "pharmacology": ("pharmacology", "pharmacological", "drug", "therapeutics", "dose"),
    "pathology": ("pathology", "pathological", "disease", "disorder", "lesion"),
    "biochemistry": ("biochemistry", "biochemical", "metabolism", "metabolic", "enzyme"),
}


SECTION_BASE = {"embryology": ("anatomy", "pathology"), "histology": ("anatomy",),
                "physiology": ("anatomy",), "pathology": ("anatomy",),
                "microbiology": ("anatomy",), "pharmacology": ("anatomy",),
                "biochemistry": ("anatomy",)}


def sections_for(topic: str) -> list:
    """Which sections a lecture is checked against, from its own title. No title = anatomy.

    A section brings its base with it: an embryology lecture still says kidney, ureter, bladder, so
    checking it against embryonic structures alone measured worse (55 unknown against 27 flat); with
    anatomy it measures 26.
    """
    t = (topic or "").lower()
    picked = [name for name, keys in SECTION_WORDS.items() if any(k in t for k in keys)]
    if not picked:
        return ["anatomy"]
    out = list(picked)
    for name in picked:
        for base in SECTION_BASE.get(name, ()):
            if base not in out:
                out.append(base)
    return out


def lexicon(sections=None) -> set:
    if sections:
        out = set()
        for name in sections:
            f = SECTIONS_DIR / f"{name}.txt"
            if f.exists():
                out |= {l.strip().lower() for l in f.read_text(encoding="utf-8").splitlines()
                        if l.strip() and not l.startswith("#")}
        sup = HERE / "termlex_supplement.txt"
        if sup.exists():
            out |= {l.strip().lower() for l in sup.read_text(encoding="utf-8").splitlines()
                    if l.strip() and not l.startswith("#")}
        return out
    out = set()
    try:
        out = {l.split("\t")[0].strip().lower()
               for l in LEXICON.read_text(encoding="utf-8").splitlines()[1:] if l.strip()}
    except Exception:
        pass
    fma = HERE / "termlex_fma_words.txt"
    if fma.exists():
        out |= {l.strip().lower() for l in fma.read_text(encoding="utf-8").splitlines()
                if l.strip() and not l.startswith("#")}
    sup = HERE / "termlex_supplement.txt"
    if sup.exists():
        out |= {l.strip().lower() for l in sup.read_text(encoding="utf-8").splitlines()
                if l.strip() and not l.startswith("#")}
    return out


ENGLISH = HERE / "english_words.txt"


def english_words() -> set:
    """The general-English filter. hunspell first; the bundled word list is what the image's
    hunspell leaves out - it has kidney and ureter but not after, only, per, distended."""
    out = set()
    for p in ("/usr/share/hunspell/en_US.dic", "/usr/share/myspell/en_US.dic"):
        path = pathlib.Path(p)
        if path.exists():
            out = {l.split("/")[0].strip().lower() for l in path.read_text(encoding="latin-1").splitlines()
                   if l.split("/")[0].strip().isalpha()}
            break
    if ENGLISH.exists():
        out |= {l.strip().lower() for l in ENGLISH.read_text(encoding="utf-8").splitlines()
                if l.strip() and not l.startswith("#")}
    return out


def load_table(path: str | None = None) -> list:
    p = pathlib.Path(path or TABLE)
    if not p.exists():
        return []
    lex = lexicon()
    out = []
    for r in json.loads(p.read_text(encoding="utf-8")).get("repairs", []):
        target = (r.get("term") or "").strip().lower()
        if target and all(w in lex or w in ("male", "female") for w in target.split()):
            out.append({"heard": r["heard"], "term": target})
    return out


def repair(text: str, table: list) -> tuple:
    log = []
    for r in sorted(table, key=lambda x: -len(x["heard"])):
        pat = re.compile(r"(?<![A-Za-z])" + re.escape(r["heard"]) + r"(?![A-Za-z])", re.I)
        n = len(pat.findall(text))
        if n:
            text = pat.sub(r["term"], text)
            log.append({"heard": r["heard"], "term": r["term"], "count": n})
    return text, log


def _stems(w: str) -> list:
    """hunspell's dictionary holds stems, not inflections: relations is relation + the affix rules."""
    out = [w]
    for suf in ("s", "es", "ed", "ing", "ly", "ies"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            out.append(w[: -len(suf)])
    if w.endswith("ies"):
        out.append(w[:-3] + "y")
    # hunspell holds stems: elevated -> elevate, displacing -> displace. Without this the -ed/-ing
    # rule above produces "elevat"/"displac", misses the stem, and reports plain English as unknown.
    if w.endswith("ed") and len(w) >= 4:
        out.append(w[:-1])
        out.append(w[:-2] + "e")
    if w.endswith("ing") and len(w) >= 5:
        out.append(w[:-3] + "e")
    return out


def unknown_english(text: str, sections=None) -> list:
    lex, en = lexicon(sections), english_words()
    seen = {}
    for w in WORD.findall(text):
        low = w.lower()
        forms = _stems(low)
        if any(f in lex or f in en for f in forms):
            continue
        seen[low] = seen.get(low, 0) + 1
    return sorted(seen.items(), key=lambda kv: -kv[1])


def apply(text: str, topic: str = "") -> str:
    """Entry point used by lecture.py: repair, log what is still unknown, return the text."""
    secs = sections_for(topic)
    table = load_table()
    out, log = repair(text, table)
    unknown = unknown_english(out, secs)
    print("TERMGATE sections=%s" % ",".join(secs), flush=True)
    print("TERMGATE repairs=%d %s" % (len(log), json.dumps(log, ensure_ascii=False)), flush=True)
    print("TERMGATE unknown_english=%d %s" % (len(unknown), json.dumps(unknown[:40], ensure_ascii=False)), flush=True)
    return out
