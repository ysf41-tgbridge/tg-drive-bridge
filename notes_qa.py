"""Automatic layout checks for the Flow-style note. qa_doc() runs before rendering and FIXES what it can; qa_html() validates the markup;
qa_pdf() inspects the finished PDF. Every finding prints a 'QA' line in the run log."""
import re, subprocess, html as _h

def _words(s): return {w for w in re.findall(r"[a-z]{4,}", (s or "").lower())}

def qa_doc(doc, generic=frozenset()):
    """doc = {title, chapters:[{title, blocks}], summary}. Returns (doc, findings)."""
    F = []
    seen_fig, seen_bul = set(), set()
    for ch in doc.get("chapters") or []:
        out, cur_sub, last_head = [], ch.get("title", ""), None
        for b in ch.get("blocks") or []:
            t = b.get("type")
            if t in ("pill", "sub"): cur_sub = b["text"]
            if t == "bullets":
                items = []
                for i in b.get("items") or []:
                    k = re.sub(r"\W+", " ", str(i).lower()).strip()
                    if not k: continue
                    if k in seen_bul: F.append("QA fix: duplicate bullet dropped: " + k[:50]); continue
                    seen_bul.add(k); items.append(i)
                b = dict(b, items=items)
                if not items: F.append("QA fix: empty bullet list dropped"); continue
            if t == "figure":
                key = b.get("title") or b.get("caption")
                if key in seen_fig: F.append("QA fix: figure used twice, second dropped: " + str(key)[:50]); continue
                seen_fig.add(key)
                cap = (b.get("caption") or "").strip(); n = len(cap.split())
                if not (2 <= n <= 5): F.append(f"QA warn: caption not 2-5 words: {cap!r}")
                topic = b.get("topic") or ""
                if topic and cur_sub and not (_words(topic) - set(generic)) & (_words(cur_sub) | _words(ch.get("title", ""))):
                    F.append(f"QA fix: figure '{cap}' under '{cur_sub}' does not match its topic '{topic}': dropped (a wrong figure is worse than none)"); continue
            out.append(b)
        late = [b for b in out if b.get("_late")]
        out = [b for b in out if not b.get("_late")] + late
        # a heading must be followed by content (not another heading / not the end)
        clean = []
        for i, b in enumerate(out):
            if b.get("type") in ("pill", "sub"):
                nxt = out[i + 1] if i + 1 < len(out) else None
                if nxt is None or (nxt.get("type") in ("pill", "sub") and b.get("type") == "sub"):
                    F.append("QA fix: heading without content dropped: " + b["text"][:40]); continue
            clean.append(b)
        ch["blocks"] = clean
    for k, it in doc.get("summary") or []:
        if not str(it).strip(): F.append("QA warn: empty boxed point")
    return doc, F

def qa_html(h):
    F = []
    # bold or underline markup must never start or end inside a word
    for m in re.finditer(r"(?<=[A-Za-z0-9])<b(?: class=u)?>|</b>(?=[A-Za-z0-9])", h):
        F.append("QA FAIL: markup splits a word near: " + re.sub(r"<[^>]+>", "|", h[max(0, m.start() - 20):m.end() + 20]))
    for tag in ("b", "ul", "li", "div", "table", "tr", "td", "th"):
        o = len(re.findall(rf"<{tag}[ >]", h)); c = len(re.findall(rf"</{tag}>", h))
        if o != c: F.append(f"QA FAIL: unbalanced <{tag}> {o}/{c}")
    return F

def fix_split_markup(h):
    """unwrap any bold that starts or ends inside a word"""
    h = re.sub(r"(?<=[A-Za-z0-9])<b(?: class=u)?>([^<]*)</b>", r"\1", h)
    h = re.sub(r"<b(?: class=u)?>([^<]*)</b>(?=[A-Za-z0-9])", r"\1", h)
    return h

def qa_pdf(path, expect_last="Important Notes"):
    F = []
    try:
        pages = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, text=True, timeout=60).stdout.split("\f")
    except Exception as e:
        return ["QA warn: pdf check unavailable: " + str(e)[:60]]
    pages = [p for p in pages if p.strip() or True][:-1] if pages and not pages[-1].strip() else pages
    if not pages: return ["QA FAIL: empty pdf"]
    if expect_last and expect_last not in pages[-1] and expect_last not in (pages[-2] if len(pages) > 1 else ""): F.append("QA warn: last page is not the Important Notes page")
    for i, p in enumerate(pages[:-1], 1):
        lines = [l.strip() for l in p.splitlines() if l.strip()]
        if len(lines) < 3 and len(pages) > 2: F.append(f"QA warn: page {i} is almost empty")
    return F
