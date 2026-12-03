"""Offline figure selection from the local catalog (SQLite + FTS5). Zero AI, zero network at runtime.
Catalog figures are pre-vetted at build time (per-image license record + human eyeball pass), so they skip the runtime visual gate.
Env: CATALOG_DB (path), CAT_ACCEPT (default 0.35), CAT_MARGIN (default 0.10), CAT_MAX (per-topic picks, default 1)."""
import os, re, sqlite3, base64, unicodedata, threading

DB = os.environ.get("CATALOG_DB", "catalog_data/catalog.db")
ACCEPT = float(os.environ.get("CAT_ACCEPT", "0.35"))
MARGIN = float(os.environ.get("CAT_MARGIN", "0.10"))
MAXK = int(os.environ.get("CAT_MAX", "1"))
_LOCK = threading.Lock()
STOP = {"anatomy", "anatomical", "diagram", "labeled", "labelled", "section", "overview", "human", "body",
        "relations", "supply", "course", "structure", "structures", "opening", "openings", "anatomic"}

def _norm(s):
    s = unicodedata.normalize("NFKD", s or "")
    s = s.lower()
    s = re.sub(r"[ً-ْٰـ]", "", s)          # arabic diacritics + tatweel
    s = re.sub(r"[أإآ]", "ا", s); s = re.sub(r"ة$", "ه", s)
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _strip_al(s):
    return re.sub(r"\bال", "", s)

def _toks(s):
    return {(w[:-1] if len(w) > 3 and w.endswith("s") else w) for w in _norm(s).split()}

def available():
    return os.path.exists(DB)

def _con():
    return sqlite3.connect(DB)

def _direct(con, qn):
    """topic -> canonical term via alias map: substring match OR token-set containment (Arabic aliases matched after ال-stripping)."""
    qt = _toks(qn) | _toks(_strip_al(qn))
    rows = con.execute("SELECT alias, term_id FROM term_aliases").fetchall()
    hits = []
    for alias, tid in rows:
        a = _norm(alias)
        if not a: continue
        if a in qn or _strip_al(a) in _strip_al(qn):
            hits.append((len(a) + 100, tid))   # exact substring outranks token containment
            continue
        at = _toks(a)
        if len(at) >= 2 and at <= qt:
            hits.append((len(a), tid))
    hits.sort(reverse=True)
    return [t for _, t in dict.fromkeys(hits)]

INTERNAL_TERMS = {"bladder_trigone", "bladder_neck", "ureterovesical"}
def _internal_ok(con, fid, q_external):
    """a plate of the bladder interior never serves an external-orifice/vestibule topic (fired rev55: trigone schematic served 'Female Urethral Orifice and Vestibule')"""
    if not q_external: return True
    terms = {r[0] for r in con.execute("SELECT term_id FROM term_figure_map WHERE figure_id=?", (fid,))}
    return not (terms & INTERNAL_TERMS)

def _sex_ok(con, fid, q_female, q_male):
    """a figure's mapped systems must not cross the topic's sex: a male-organ plate never serves a female topic and vice versa."""
    systems = {r[0] for r in con.execute("SELECT DISTINCT t.system FROM term_figure_map m JOIN terms t ON t.id=m.term_id WHERE m.figure_id=?", (fid,))}
    if q_female and "male_repro" in systems: return False
    if q_male and "female_repro" in systems: return False
    return True

def pick(heading, query, k=None, used=()):
    """-> list of figure dicts shaped like lecture.py live candidates (with from_catalog=True). [] when nothing confident.
    Serialized: resolve_figures calls this from a thread pool; the used-set claim must be atomic."""
    if not available(): return []
    with _LOCK:
        out = _pick(heading, query, k or MAXK, used)
        if hasattr(used, "add"):
            for f in out: used.add(f["title"])
        return out

def _pick(heading, query, k, used):
    qn = _norm((heading or "") + " " + (query or ""))
    if not qn: return []
    q_female = any(w in qn for w in ("female", "vagina", "vaginal", "vestibule", "uterus"))
    q_male = (("male" in qn and "female" not in qn) or "prostat" in qn) and not q_female
    q_external = any(w in qn for w in ("vestibule", "external", "meatus"))   # topic is about the EXTERNAL opening: internal-bladder plates (trigone, bladder neck, UVJ) never match it
    qw = {w for w in re.findall(r"[a-z]{4,}", qn)} - STOP
    con = _con()
    try:
        term_ids = _direct(con, qn)
        scored, direct = {}, set()
        if term_ids:
            marks = ",".join("?" * len(term_ids))
            for fid, tid in con.execute(f"SELECT figure_id, term_id FROM term_figure_map WHERE term_id IN ({marks})", term_ids):
                scored[fid] = 1.0; direct.add(fid)
        fts_q = " OR ".join(w for w in re.findall(r"[a-z0-9]{3,}", qn) if len(w) > 2)[:400]
        if fts_q:
            try:
                rows = con.execute("SELECT f.id, bm25(figures_fts) FROM figures_fts JOIN figures f ON f.id=figures_fts.rowid WHERE figures_fts MATCH ? AND f.active=1 LIMIT 12", (fts_q,)).fetchall()
                if rows:
                    lo, hi = min(b for _, b in rows), max(b for _, b in rows)
                    for fid, b in rows:
                        s = 1.0 - ((b - lo) / (hi - lo) if hi > lo else 0.0)   # bm25: lower is better -> min-max normalize to 0..1
                        if fid not in direct: scored[fid] = max(scored.get(fid, 0), 0.85 * s)
            except Exception:
                pass
        if not scored: return []
        order = sorted(scored.items(), key=lambda kv: -kv[1])
        top = order[0][1]
        out = []
        for fid, sc in order:
            if len(out) >= k: break
            if sc < ACCEPT: break
            if out and sc < top - MARGIN and len(out) >= 1: break
            row = con.execute("SELECT title, file, license, author, credit, caption, page, source, tags FROM figures WHERE id=? AND active=1", (fid,)).fetchone()
            if not row: continue
            title, fn, lic, author, credit, caption, page, source, tags = row
            if title in used: continue
            if not _sex_ok(con, fid, q_female, q_male): continue
            if not _internal_ok(con, fid, q_external): continue
            if fid not in direct:
                tw = set(re.findall(r"[a-z]{4,}", ((tags or "") + " " + (caption or "")).lower()))
                if sc < 0.75 or len(qw & tw) < 2: continue   # FTS-only picks must be strong AND share real content words; a wrong figure is worse than none
            path = os.path.join(os.path.dirname(DB), "images", fn)
            if not os.path.exists(path): continue
            raw = open(path, "rb").read()
            out.append({"title": title, "b64": base64.b64encode(raw).decode(), "mime": "image/png" if fn.lower().endswith(".png") else "image/jpeg",
                        "caption": caption, "author": author, "license": lic, "page": page, "credit": credit,
                        "credit_src": "commons.wikimedia.org", "vetted": "catalog:" + (source or ""), "from_catalog": True})
        return out
    finally:
        con.close()
