#!/usr/bin/env python3
"""Build catalog.db from reviewed staging rows (status='ok'). Schema: figures + terms + term_aliases + term_figure_map + FTS5."""
import json, os, re, sqlite3, unicodedata

OUT = "/tmp/catdata"
def _norm(s):
    s = unicodedata.normalize("NFKD", s or "").lower()
    s = re.sub(r"[ً-ْٰـ]", "", s)
    s = re.sub(r"[أإآ]", "ا", s); s = re.sub(r"ة$", "ه", s)
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()

def main():
    terms = json.load(open("/tmp/br/catalog/terms.json"))["terms"]
    src = sqlite3.connect(os.path.join(OUT, "staging.db"))
    dbp = os.path.join(OUT, "catalog.db")
    if os.path.exists(dbp): os.remove(dbp)
    con = sqlite3.connect(dbp)
    con.executescript("""
    CREATE TABLE figures(id INTEGER PRIMARY KEY, title TEXT UNIQUE, file TEXT, license TEXT, author TEXT,
                         credit TEXT, caption TEXT, page TEXT, source TEXT, tags TEXT, active INTEGER DEFAULT 1);
    CREATE TABLE terms(id TEXT PRIMARY KEY, en TEXT, system TEXT);
    CREATE TABLE term_aliases(alias TEXT, term_id TEXT, PRIMARY KEY(alias, term_id));
    CREATE TABLE term_figure_map(term_id TEXT, figure_id INTEGER, PRIMARY KEY(term_id, figure_id));
    CREATE VIRTUAL TABLE figures_fts USING fts5(title, tags, caption, content='figures', content_rowid='id');
    """)
    for t in terms:
        con.execute("INSERT INTO terms VALUES(?,?,?)", (t["id"], t["en"], t.get("system", "")))
        for a in [t["en"]] + t.get("syn", []) + t.get("ar", []):
            con.execute("INSERT OR IGNORE INTO term_aliases VALUES(?,?)", (_norm(a), t["id"]))
    seen = {}
    n = 0
    for row in src.execute("SELECT term_id,title,page,license,author,credit,caption,source,local FROM cand WHERE status='ok'"):
        tid, title, page, lic, author, credit, cap, source, local = row
        if title in seen:
            fid = seen[title]
        else:
            fn = os.path.basename(local)
            tags = _norm(title[5:].rsplit(".", 1)[0] if title.startswith("File:") else title)
            cur = con.execute("INSERT INTO figures(title,file,license,author,credit,caption,page,source,tags) VALUES(?,?,?,?,?,?,?,?,?)",
                              (title, fn, lic, author, credit, cap, page, source, tags))
            fid = cur.lastrowid
            con.execute("INSERT INTO figures_fts(rowid,title,tags,caption) VALUES(?,?,?,?)", (fid, title, tags, _norm(cap or "")))
            seen[title] = fid; n += 1
        con.execute("INSERT OR IGNORE INTO term_figure_map VALUES(?,?)", (tid, fid))
    con.commit()
    print("figures:", n, "term-links:", con.execute("SELECT COUNT(*) FROM term_figure_map").fetchone()[0])
    print("per-source:", con.execute("SELECT source, COUNT(*) FROM figures GROUP BY 1").fetchall())

if __name__ == "__main__":
    main()
