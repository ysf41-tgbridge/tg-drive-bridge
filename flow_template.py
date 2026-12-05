"""Flow note template (locked layout). Measured from Flow's own PDF (Renal_8d notes, A4, HeadlessChrome/Skia, Noto Sans):
page A4, all margins 16 mm (45.7 pt, content width 504 pt); body Noto Sans 11 pt, colour #1b1b1b; banner 20 pt bold white on teal #0f766e, radius 10;
meta line 9 pt #555; numbered section bars 11 pt bold white on teal, number at 70% opacity; sub-heading = pale-mint pill (#e6f4f1, radius 14, 11 pt bold);
bullets 11 pt; callouts = tinted box with 5 px left bar, label 8.5 pt bold caps (WRITTEN EXAM amber #d97706 on #fff4d6, MCQ POINT purple #7c3aed on #f3ecff,
IMPORTANT / EXAM PRIORITY red #dc2626 on #fdecec); tables: teal header, 10 pt, grid #99bbbb, bold 11 pt title above; source chip 9 pt #3730a3 in a #eef2ff box;
last section 'Quick summary' (star bar). A new note only supplies content through render_flow(doc); no formatting is rebuilt.
doc = {title, meta, radar:{written,mcq,priority,excluded}, chapters:[{title, blocks:[{type:'pill'|'bullets'|'callout'|'table'|'figure', ...}]}], summary:[str]}
 pill: {text}  bullets: {items:[str]}  callout: {kind:'written'|'mcq'|'important'|'priority', items:[str]}
 table: {title, headers:[str], rows:[[str]]}  figure: {b64, mime, caption}
"""
import html as _h

def E(x): return _h.escape(str(x if x is not None else ""))

CSS = """@page{size:A4;margin:16mm}*{box-sizing:border-box}body{font-family:'Noto Sans','DejaVu Sans',sans-serif;font-size:11pt;line-height:1.5;color:#1b1b1b;margin:0}
.banner{background:#0f766e;color:#fff;padding:14px 18px;border-radius:10px;font-size:20pt;font-weight:700;margin-bottom:12px}
.meta{color:#555;font-size:9pt;margin-bottom:10px}
.sec{background:#0f766e;color:#fff;padding:6px 12px;border-radius:8px;font-weight:700;margin:16px 0 18px;break-after:avoid}.sec b{opacity:.7;margin-right:8px}
.topic{background:#e6f4f1;border-radius:14px;padding:3px 12px;font-weight:700;margin:10px 0 10px;display:inline-block;break-after:avoid}
.sec+.topic,.sec+ul{margin-top:0}
ul{margin:2px 0 6px 18px;padding:0}li{margin:2px 0;break-inside:avoid}
.box{border-radius:8px;padding:10px 16px 8px 11px;margin:7px 0;break-inside:avoid;border-left:5px solid}.box h6{margin:0 0 2px;font-size:8.5pt;letter-spacing:.06em}
.mcq{background:#f3ecff;border-color:#7c3aed}.imp{background:#fdecec;border-color:#dc2626}.wr{background:#fff4d6;border-color:#d97706}
.tt{font-weight:700;margin:10px 0 4px;break-after:avoid}
table{border-collapse:collapse;width:100%;margin:0 0 8px;break-inside:avoid}th{background:#0f766e;color:#fff}th,td{border:1px solid #9bb;padding:4px 7px;text-align:left;font-size:10pt;vertical-align:middle}
.chk{display:inline-block;background:#eef2ff;border:1px solid #818cf8;color:#3730a3;border-radius:6px;padding:0 6px;font-size:9pt}
.pbrk{break-before:page;margin-top:0}
.fig{margin:8px 0;text-align:center;break-inside:avoid}.fig img{max-width:78%;max-height:95mm}.cap{font-size:9.5pt;color:#333}
"""

_KIND = {"written": ("wr", "WRITTEN EXAM"), "mcq": ("mcq", "MCQ POINT"), "important": ("imp", "IMPORTANT"), "priority": ("imp", "EXAM PRIORITY")}

def banner(title, meta): return f"<div class=banner>{E(title)}</div><div class=meta>{E(meta)}</div>"
def section(n, title): return f"<div class=sec><b>{n:02d}</b>{E(title)}</div>"
def pill(t): return f"<div class=topic>{E(t)}</div>"
def bullets(items): return "<ul>" + "".join(f"<li>{E(i)}</li>" for i in items if i) + "</ul>" if items else ""
def callout(kind, items):
    cls, lab = _KIND.get(kind, _KIND["important"])
    return "".join(f"<div class='box {cls}'><h6>{lab}</h6>{E(i)}</div>" for i in items if i)
def table(title, headers, rows):
    t = f"<div class=tt>{E(title)}</div>" if title else ""
    return t + "<table><tr>" + "".join(f"<th>{E(c)}</th>" for c in headers) + "</tr>" + "".join("<tr>" + "".join(f"<td>{E(c)}</td>" for c in r) + "</tr>" for r in rows) + "</table>"
def figure(f): return f"<div class=fig><img src='data:{f['mime']};base64,{f['b64']}'><div class=cap>{E(f['caption'])}</div></div>"

def block(b):
    t = b.get("type")
    if t == "pill": return pill(b["text"])
    if t == "bullets": return bullets(b["items"])
    if t == "callout": return callout(b["kind"], b["items"])
    if t == "table": return table(b.get("title", ""), b["headers"], b["rows"])
    if t == "figure": return figure(b)
    return ""

def radar(r):
    """Flow page-1 block: pill 'High-Yield Focus', labelled bullets, EXAM PRIORITY callout"""
    if not r: return ""
    lines = []
    for k, lab in (("written", "Written-exam points"), ("mcq", "MCQ points"), ("excluded", "Excluded-by-lecturer items")):
        if r.get(k): lines.append(f"{lab}: " + "; ".join(r[k]))
    return pill("High-Yield Focus") + bullets(lines) + callout("priority", r.get("priority") or [])

def render_flow(doc, css_extra=""):
    n = 1; h = banner(doc["title"], doc.get("meta", ""))
    if doc.get("radar") and any(doc["radar"].values()):
        h += section(n, "Exam Radar") + radar(doc["radar"]); n += 1
    for ch in doc.get("chapters") or []:
        h += section(n, ch["title"]); n += 1
        h += "".join(block(b) for b in ch.get("blocks") or [])
    if doc.get("summary"):
        h += "<div class='sec pbrk'><b>&#9733;</b>Quick summary</div>" + bullets(doc["summary"])
    return f"<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><title>{E(doc['title'])}</title><style>{CSS}{css_extra}</style><body>{h}</body></html>"
