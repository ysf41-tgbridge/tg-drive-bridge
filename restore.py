"""Glossary-only term restoration (lab). Replace-only: a span of 1-3 EXISTING tokens becomes one glossary term; never inserts a term where no span exists; every candidate and decision is logged.
Candidates are generated locally from phonetic skeleton similarity (repair2.skeleton); an optional LLM only SELECTS among the supplied candidates; Python decides."""
import re, json, repair2
STOP = set("the a an of and or to in is are was were be it its that this these those at on as by for with from but not no yes so if then than there here we you they i he she them his her our your my me do does did done have has had can could will would should may might must also very more most less much many some any all each every one two three four five six seven eight nine ten first second third just only like okay ok right well now how what when where which who whom why mean means said say says see look so just really actually basically".split())
TOK = re.compile(r"\S+")
def load_glossary(path):
    return [l.strip() for l in open(path, encoding="utf-8") if l.strip() and not l.startswith("#")]
def _core(tok): return re.sub(r"^[^\w]+|[^\w]+$", "", tok, flags=re.U)
def candidates(line, glossary, thr=0.7, min_skel=4, skel=None):
    skel = skel or {g: repair2.skeleton(g) for g in glossary}
    toks = [(m.start(), m.end(), m.group()) for m in TOK.finditer(line)]
    gl = {g.lower() for g in glossary}
    out = []
    for i in range(len(toks)):
        for k in (1, 2, 3):
            if i + k > len(toks): break
            seg = toks[i:i + k]; span = line[seg[0][0]:seg[-1][1]]
            core = " ".join(_core(t[2]) for t in seg)
            if not core or core.lower() in gl: continue
            if all(_core(t[2]).lower() in STOP for t in seg): continue
            if re.fullmatch(r"[\d\W]+", core): continue
            ss = repair2.skeleton(core)
            if len(ss) < min_skel: continue
            for g, gs in skel.items():
                if abs(len(gs) - len(ss)) > 3: continue
                sim = 1 - repair2._lev(ss, gs) / max(len(ss), len(gs))
                if sim >= thr and (k == len(g.split()) or abs(k - len(g.split())) == 1):
                    out.append({"start": seg[0][0], "end": seg[-1][1], "span": span, "core": core, "term": g, "sim": round(sim, 3)})
    return out
def pick(cands):
    """greedy, highest similarity first, no overlaps, one term per span"""
    chosen = []
    for c in sorted(cands, key=lambda c: (-c["sim"], -(c["end"] - c["start"]))):
        if all(c["end"] <= d["start"] or c["start"] >= d["end"] for d in chosen): chosen.append(c)
    return sorted(chosen, key=lambda c: c["start"])
def apply_line(line, chosen):
    out, pos = [], 0
    for c in chosen:
        out.append(line[pos:c["start"]]); tail = line[c["start"]:c["end"]]
        punct = re.search(r"[^\w]+$", tail, flags=re.U)
        out.append(c["term"] + (punct.group() if punct else "")); pos = c["end"]
    out.append(line[pos:]); return "".join(out)
def restore_deterministic(text, glossary, thr=0.8):
    skel = {g: repair2.skeleton(g) for g in glossary}; lines, log = [], []
    for ln in text.splitlines():
        m = re.match(r"(\[\d+:\d+\]\s*)(.*)", ln)
        if not m: lines.append(ln); continue
        body = m.group(2); ch = pick(candidates(body, glossary, thr, skel=skel))
        for c in ch: log.append({"line": m.group(1).strip(), **c, "applied": True})
        lines.append(m.group(1) + apply_line(body, ch))
    return "\n".join(lines), log
