"""Offline figure selection from the local catalog (SQLite + FTS5). Zero AI, zero network at runtime.
Catalog figures are pre-vetted at build time (per-image license record + human eyeball pass), so they skip the runtime visual gate.
Env: CATALOG_DB (path), CAT_ACCEPT (default 0.35), CAT_MARGIN (default 0.10), CAT_MAX (per-topic picks, default 1)."""
import os, re, sqlite3, base64, unicodedata

DB = os.environ.get("CATALOG_DB", "catalog_data/catalog.db")
ACCEPT = float(os.environ.get("CAT_ACCEPT", "0.35"))
MARGIN = float(os.environ.get("CAT_MARGIN", "0.10"))
MAXK = int(os.environ.get("CAT_MAX", "1"))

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

def available():
    return os.path.exists(DB)

def _con():
    return sqlite3.connect(DB)

def _direct(con, qn):
    """topic -> canonical term via alias map (Arabic aliases matched after ال-stripping)."""
    words = set(qn.split()) | set(_strip_al(qn).split())
    rows = con.execute("SELECT alias, term_id FROM term_aliases").fetchall()
    hits = []
    for alias, tid in rows:
        a = _norm(alias)
        if a and (a in qn or _strip_al(a) in _strip_al(qn)):
            hits.append((len(a), tid))
    hits.sort(reverse=True)
    return [t for _, t in dict.fromkeys(hits)]

def pick(heading, query, k=None, used=()):
    """-> list of figure dicts shaped like lecture.py live candidates (with from_catalog=True). [] when nothing confident."""
    if not available(): return []
    k = k or MAXK
    qn = _norm((heading or "") + " " + (query or ""))
    if not qn: return []
    con = _con()
    try:
        term_ids = _direct(con, qn)
        scored = {}   # fig id -> score
        if term_ids:
            marks = ",".join("?" * len(term_ids))
            for fid, tid in con.execute(f"SELECT figure_id, term_id FROM term_figure_map WHERE term_id IN ({marks})", term_ids):
                scored[fid] = max(scored.get(fid, 0), 1.0)
        # FTS5 bm25 over title+tags+caption as secondary signal
        fts_q = " OR ".join(w for w in re.findall(r"[a-z0-9]{3,}", qn) if len(w) > 2)[:400]
        if fts_q:
            try:
                rows = con.execute("SELECT f.id, bm25(figures_fts) FROM figures_fts JOIN figures f ON f.id=figures_fts.rowid WHERE figures_fts MATCH ? AND f.active=1 LIMIT 12", (fts_q,)).fetchall()
                if rows:
                    lo, hi = min(b for _, b in rows), max(b for _, b in rows)
                    for fid, b in rows:
                        s = 1.0 - ((b - lo) / (hi - lo) if hi > lo else 0.0)   # bm25: lower is better -> min-max normalize to 0..1
                        scored[fid] = max(scored.get(fid, 0), 0.85 * s)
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
            row = con.execute("SELECT title, file, license, author, credit, caption, page, source FROM figures WHERE id=? AND active=1", (fid,)).fetchone()
            if not row: continue
            title, fn, lic, author, credit, caption, page, source = row
            if title in used: continue
            path = os.path.join(os.path.dirname(DB), "images", fn)
            if not os.path.exists(path): continue
            raw = open(path, "rb").read()
            out.append({"title": title, "b64": base64.b64encode(raw).decode(), "mime": "image/png" if fn.lower().endswith(".png") else "image/jpeg",
                        "caption": caption, "author": author, "license": lic, "page": page, "credit": credit,
                        "credit_src": "commons.wikimedia.org", "vetted": "catalog:" + (source or ""), "from_catalog": True})
        return out
    finally:
        con.close()
