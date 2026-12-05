"""Flow note template v3 (locked). Cloned from the REAL Flow note flow_notes.pdf (A4, HeadlessChrome/Skia, Noto Sans).
Banner: teal, dashed inner border, italic title, no meta. Section bar: teal number tab + mint bar, italic teal title.
Sub-head L1: dark-teal pill. L2: teal italic underlined with diamond. Boxes ONLY: MCQ POINT (indigo header, lavender body) and IMPORTANT (red header, pink body).
Tables: tinted header, bold first column. Final page 'Important Notes' collects every boxed point. No quick summary, no radar, no meta.
doc = {title, chapters:[{title, blocks:[{type:'pill'|'sub'|'bullets'|'callout'|'table'|'figure', ...}]}], summary:[(kind,text)]}
"""
import html as _h

def E(x): return _h.escape(str(x if x is not None else ""))

CSS = """@page{size:A4;margin:16mm}*{box-sizing:border-box}body{font-family:'Noto Sans','DejaVu Sans',sans-serif;font-size:11pt;line-height:1.5;color:#1b1b1b;margin:0}
.banner{background:#0f766e;color:#fff;padding:7px;border-radius:12px;margin-bottom:16px}.banner div{border:2px dashed rgba(255,255,255,.75);border-radius:8px;padding:14px 18px;font-size:20pt;font-weight:700;font-style:italic;text-align:center}
.sec{display:flex;align-items:stretch;margin:18px 0 12px;break-after:avoid}.sec .n{background:#0f766e;color:#fff;font-size:20pt;font-weight:700;font-style:italic;width:46px;text-align:center;border-radius:8px 0 0 8px;line-height:1.5}.sec .t{background:#d9f0ec;color:#0f766e;font-weight:700;font-style:italic;font-size:14pt;flex:1;padding:6px 14px;border-radius:0 8px 8px 0}
.topic{background:#115e59;color:#fff;border-radius:14px;padding:3px 14px;font-weight:700;margin:12px 0 8px;display:inline-block;break-after:avoid}
.sub{color:#0f766e;font-style:italic;font-weight:700;text-decoration:underline;margin:10px 0 4px;break-after:avoid}.sub:before{content:"\\25C6";font-size:8pt;margin-right:6px;text-decoration:none;display:inline-block}
ul{margin:2px 0 6px 18px;padding:0;list-style:none}li{margin:2px 0;break-inside:avoid;position:relative}li:before{content:"";position:absolute;left:-14px;top:.55em;width:6px;height:6px;border-radius:50%;background:#0f766e}
.box{border-radius:8px;margin:8px 0;break-inside:avoid;overflow:hidden}.box h6{margin:0;padding:3px 12px;font-size:9pt;letter-spacing:.06em;color:#fff}.box p{margin:0;padding:7px 12px}
.mcq{background:#ece9fb;border:1px solid #4338ca}.mcq h6{background:#3730a3}.imp{background:#fdeaea;border:1px solid #b91c1c}.imp h6{background:#991b1b}
.tt{font-weight:700;margin:10px 0 4px;break-after:avoid}
table{border-collapse:collapse;width:100%;margin:0 0 8px;break-inside:avoid}th{background:#e6edf3;color:#1b1b1b;font-weight:700}th,td{border:1px solid #cbd5e1;padding:4px 7px;text-align:left;font-size:10pt;vertical-align:middle}td:first-child{font-weight:700}
.pbrk{break-before:page;margin-top:0}
.row{border-radius:8px;padding:7px 12px 7px 14px;margin:6px 0;break-inside:avoid;border-left:5px solid}.row.mcq{background:#ece9fb;border-color:#3730a3}.row.imp{background:#fdeaea;border-color:#991b1b}
.fig{margin:8px 0;text-align:center;break-inside:avoid}.fig img{max-width:78%;max-height:95mm}.cap{font-size:9pt;color:#666}
"""

_KIND = {"written": ("mcq", "MCQ POINT"), "mcq": ("mcq", "MCQ POINT"), "important": ("imp", "IMPORTANT"), "priority": ("imp", "IMPORTANT")}

def banner(title): return f"<div class=banner><div>{E(title)}</div></div>"
def section(n, title, star=False): return f"<div class='sec{' pbrk' if star else ''}'><div class=n>{'&#9733;' if star else f'{n:02d}'}</div><div class=t>{E(title)}</div></div>"
def pill(t): return f"<div class=topic>{E(t)}</div>"
def sub(t): return f"<div class=sub>{E(t)}</div>"
def bullets(items): return "<ul>" + "".join(f"<li>{E(i)}</li>" for i in items if i) + "</ul>" if items else ""
def callout(kind, items):
    cls, lab = _KIND.get(kind, _KIND["important"])
    return "".join(f"<div class='box {cls}'><h6>{lab}</h6><p>{E(i)}</p></div>" for i in items if i)
def table(title, headers, rows):
    t = f"<div class=tt>{E(title)}</div>" if title else ""
    return t + "<table><tr>" + "".join(f"<th>{E(c)}</th>" for c in headers) + "</tr>" + "".join("<tr>" + "".join(f"<td>{E(c)}</td>" for c in r) + "</tr>" for r in rows) + "</table>"
def figure(f): return f"<div class=fig><img src='data:{f['mime']};base64,{f['b64']}'><div class=cap>{E(f['caption'])}</div></div>"

def block(b):
    t = b.get("type")
    if t == "pill": return pill(b["text"])
    if t == "sub": return sub(b["text"])
    if t == "bullets": return bullets(b["items"])
    if t == "callout": return callout(b["kind"], b["items"])
    if t == "table": return table(b.get("title", ""), b["headers"], b["rows"])
    if t == "figure": return figure(b)
    return ""

def render_flow(doc, css_extra=""):
    n = 1; h = banner(doc["title"])
    for ch in doc.get("chapters") or []:
        h += section(n, ch["title"]); n += 1
        h += "".join(block(b) for b in ch.get("blocks") or [])
    if doc.get("summary"):
        h += section(0, "Important Notes", star=True)
        for k, it in doc["summary"]:
            cls = _KIND.get(k, _KIND["important"])[0]
            h += f"<div class='row {cls}'>{E(it)}</div>"
    return f"<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><title>{E(doc['title'])}</title><style>{CSS}{css_extra}</style><body>{h}</body></html>"
