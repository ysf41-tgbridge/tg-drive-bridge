"""Flow note template v3 (locked). Cloned from the REAL Flow note flow_notes.pdf (A4, HeadlessChrome/Skia, Noto Sans).
Banner: teal, dashed inner border, italic title, no meta. Section bar: teal number tab + mint bar, italic teal title.
Sub-head L1: dark-teal pill. L2: teal italic underlined with diamond. Boxes ONLY: MCQ POINT (indigo header, lavender body) and IMPORTANT (red header, pink body).
Tables: tinted header, bold first column. Final page 'Important Notes' collects every boxed point. No quick summary, no radar, no meta.
doc = {title, chapters:[{title, blocks:[{type:'pill'|'sub'|'bullets'|'callout'|'table'|'figure', ...}]}], summary:[(kind,text)]}
"""
import html as _h, re as _re
_MEAS = _re.compile(r"(\b\d+(?:\.\d+)?(?:\s*(?:to|-|\u2013)\s*\d+(?:\.\d+)?)?\s*(?:cm|mm|ml|mL|mmHg|%|days?|weeks?|months?|years?|hours?|minutes?)\b)")
_NOUN = {"nerve","nerves","artery","arteries","vein","veins","sphincter","sphincters","gland","glands","ligament","duct","ducts","fossa","plexus","nodes","fascia","membrane","muscle","urethra","canal","part"}
_BARE_OK = {"sphincter","sphincters","fossa","plexus"}
_STOP = set("the a an of and or in on at to by from with is are was as its their this that these which into onto than then also only most more least not all both each any some other receive receives received composed called termed adds added lecturer lecturers textbook textbooks male female entire whole single short long wide narrow upper lower inner outer terminal dilated skeletal smooth voluntary involuntary for per via over under near above below between within passes pierces contains surrounded measuring begins ends enters leaves forms form has have had can may will does do being been be it they he she we you i".split())
class _TermRx:
    def finditer(self, x):
        import re
        ws = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9'-]*", x)]
        out, i = [], 0
        class M:
            def __init__(s, a, b): s.a, s.b = a, b
            def start(s): return s.a
            def end(s): return s.b
            def group(s, n): return x[s.a:s.b]
        while i < len(ws):
            w = ws[i][0].lower()
            if w in _NOUN and not ws[i][0][0].isdigit():
                j = i
                while j > 0 and i - j < 2 and ws[j-1][0].lower() not in _STOP and not ws[j-1][0][0].isdigit() and ws[j-1][0].lower() not in _NOUN and x[ws[j-1][2]:ws[j][1]].strip() == "": j -= 1
                if j < i or w in _BARE_OK: out.append(M(ws[j][1], ws[i][2]))
            i += 1
        return out
_TERM = _TermRx()
def emph(txt):
    """Flow emphasis: bold lead-in before the first colon, bold key terms, bold + teal underline on measurements"""
    t = str(txt if txt is not None else ""); lead = ""
    m = _re.match(r"^([^:]{2,42}):\s+(.*)$", t, _re.S)
    if m and "(" not in m.group(1): lead, t = m.group(1), m.group(2)
    def seg(x, rx, fn):
        out, last = [], 0
        for mm in rx.finditer(x): out.append(_h.escape(x[last:mm.start()])); out.append(fn(mm.group(1))); last = mm.end()
        out.append(_h.escape(x[last:])); return "".join(out)
    parts = _MEAS.split(t); h = ""
    for i, p in enumerate(parts):
        if i % 2: h += "<b class=u>" + _h.escape(p) + "</b>"
        else: h += seg(p, _TERM, lambda g: "<b>" + _h.escape(g) + "</b>")
    return (f"<b>{_h.escape(lead)}:</b> " if lead else "") + h

def E(x): return _h.escape(str(x if x is not None else ""))

CSS = """@page{size:A4;margin:45px 30px}*{box-sizing:border-box}body{font-family:'Noto Sans','DejaVu Sans',sans-serif;font-size:16px;line-height:1.7;color:#23312F;margin:0}
.banner{background:#3A93A0;border-radius:12px;padding:7px;margin:0 0 21px}.banner div{border:2px dashed rgba(255,255,255,.6);border-radius:5px;padding:14px 21px;font-size:26.4px;line-height:1.3;font-weight:700;font-style:italic;color:#fff}
.sec{display:flex;height:105px;margin:21px 0 24px;border-radius:12px;overflow:hidden;background:#D6E8EA;break-after:avoid;break-inside:avoid}.sec .n{background:#3A93A0;color:#fff;font-size:44.8px;font-weight:700;font-style:italic;width:101px;display:flex;align-items:center;justify-content:center}.sec .t{color:#2B6F79;font-weight:700;font-style:italic;font-size:20px;flex:1;padding-left:20px;display:flex;align-items:center}
.topic{background:#256B77;color:#fff;border-radius:21px;height:42px;line-height:42px;padding:0 24px;font-weight:700;font-size:19.2px;margin:28px 0 16px;display:inline-block;break-after:avoid}
.sub{color:#2B6F79;font-style:italic;font-weight:700;font-size:16.95px;margin:14px 0 10px 24px;display:block;break-after:avoid}.sub span{border-bottom:2px solid #3A93A0}.sub:before{content:"\\2756";color:#3A93A0;font-size:12px;font-style:normal;margin-right:7px}
ul{margin:2px 0 8px 24px;padding:0;list-style:none}li{margin:3px 0;break-inside:avoid;position:relative;padding-left:3px}li:before{content:"";position:absolute;left:-16px;top:.72em;width:6px;height:6px;border-radius:50%;background:#3A93A0}
.box{border-radius:10px;margin:14px 0 14px 24px;break-inside:avoid;overflow:hidden}.box h6{margin:0;padding:6px 14px 5px;font-size:13.6px;line-height:1.5;font-style:italic;letter-spacing:.04em;color:#fff}.box p{margin:0;padding:14px 14px 12px}
.mcq{background:#E9E7F6}.mcq h6{background:#4B45A3}.imp{background:#FBE5E3}.imp h6{background:#B0382F}
b{font-weight:700}.u{border-bottom:2.25px solid #3A93A0;padding-bottom:0}
.tt{font-weight:700;margin:12px 0 6px 24px;break-after:avoid}
table{border-collapse:collapse;width:calc(100% - 24px);margin:6px 0 12px 24px;break-inside:avoid}th{background:#D6E8EA;color:#2B6F79;font-weight:700}th,td{border:1px solid #C9DCDE;padding:9px 10px;text-align:left;font-size:14.88px;line-height:1.7;vertical-align:top}td:first-child{font-weight:700}
.pbrk{break-before:page;margin-top:0}
.leg{font-size:13.6px;color:#5D6C69;margin:0 0 8px}.leg i{display:inline-block;width:0;height:0;border-left:8px solid;border-top:5px solid transparent;border-bottom:5px solid transparent;margin-right:5px}
.row{border-radius:8px;padding:10px 14px 10px 40px;margin:0 0 6px;break-inside:avoid;position:relative}.row:before{content:"";position:absolute;left:12px;top:17px;border-left:9px solid;border-top:6px solid transparent;border-bottom:6px solid transparent}
.row.mcq{background:#E9E7F6}.row.mcq:before{border-left-color:#4B45A3}.row.imp{background:#FBE5E3}.row.imp:before{border-left-color:#B0382F}
.fig{margin:12px 0;text-align:center;break-inside:avoid}.fig img{max-width:78%;max-height:100mm}.cap{font-size:11.52px;color:#9AA0A6;margin-top:6px}
"""

_KIND = {"written": ("mcq", "MCQ POINT"), "mcq": ("mcq", "MCQ POINT"), "important": ("imp", "IMPORTANT"), "priority": ("imp", "IMPORTANT")}

def banner(title): return f"<div class=banner><div>{E(title)}</div></div>"
def section(n, title, star=False): return f"<div class='sec{' pbrk' if star else ''}'><div class=n>{'&#9733;' if star else f'{n:02d}'}</div><div class=t>{E(title)}</div></div>"
def pill(t): return f"<div class=topic>{E(t)}</div>"
def sub(t): return f"<div class=sub><span>{E(t)}</span></div>"
def bullets(items): return "<ul>" + "".join(f"<li>{emph(i)}</li>" for i in items if i) + "</ul>" if items else ""
def callout(kind, items):
    cls, lab = _KIND.get(kind, _KIND["important"])
    return "".join(f"<div class='box {cls}'><h6>{lab}</h6><p>{emph(i)}</p></div>" for i in items if i)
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
        h += section(0, "Important Notes", star=True) + "<div class=leg><i style='border-left-color:#4B45A3'></i>MCQ point &nbsp;&nbsp; <i style='border-left-color:#B0382F'></i>Important</div>"
        for k, it in doc["summary"]:
            cls = _KIND.get(k, _KIND["important"])[0]
            h += f"<div class='row {cls}'>{emph(it)}</div>"
    return f"<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><title>{E(doc['title'])}</title><style>{CSS}{css_extra}</style><body>{h}</body></html>"
