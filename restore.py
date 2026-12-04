"""Glossary-only term restoration (lab). Replace-only: a span of 1-3 EXISTING tokens becomes one glossary term; never inserts a term where no span exists; every candidate and decision is logged.
Candidates are generated locally from phonetic skeleton similarity (repair2.skeleton); an optional LLM only SELECTS among the supplied candidates; Python decides."""
import re, json, repair2
STOP = set("the a an of and or to in is are was were be it its that this these those at on as by for with from but not no yes so if then than there here we you they i he she them his her our your my me do does did done have has had can could will would should may might must also very more most less much many some any all each every one two three four five six seven eight nine ten first second third just only like okay ok right well now how what when where which who whom why mean means said say says see look so just really actually basically".split())
ARSTOP = set("ال الـ و ب ف يا هو هي اللي في من ده دي دا ان إن على عن مع كده بقى يعني طب لا ايه ايش لو او أو ما كان كانت هنا هناك تمام الي اللى".split())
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
            if k > 1 and (_core(seg[0][2]).lower() in STOP or _core(seg[-1][2]).lower() in STOP): continue
            if any(_core(t[2]) in ARSTOP for t in seg): continue   # never swallow an Arabic function word or article
            if re.fullmatch(r"[\d\W]+", core): continue
            ss = repair2.skeleton(core)
            if len(ss) < min_skel: continue
            for g, gs in skel.items():
                if abs(len(gs) - len(ss)) > 3: continue
                sim = 1 - repair2._lev(ss, gs) / max(len(ss), len(gs))
                if sim >= thr and k == len(g.split()) and not (core.lower() in g.lower().split() and False):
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


def restore_with_selector(text, glossary, select, thr_cand=0.6, thr_apply=0.7, block=20):
    """select(prompt)->dict; the model only chooses among locally generated candidates. Returns (text, log)."""
    skel = {g: repair2.skeleton(g) for g in glossary}
    lines = text.splitlines(); parsed = []
    for i, ln in enumerate(lines):
        m = re.match(r"(\[\d+:\d+\]\s*)(.*)", ln)
        if m: parsed.append((i, m.group(1), m.group(2), pick(candidates(m.group(2), glossary, thr_cand, skel=skel))))
    log = []; accepted = {}
    for b in range(0, len(parsed), block):
        blk = [p for p in parsed[b:b + block] if p[3]]
        if not blk: continue
        items = []; cid = 0; idmap = {}
        for i, st, body, ch in blk:
            items.append(f"LINE {i}: {body}")
            for c in ch:
                cid += 1; idmap[cid] = (i, c); items.append(f"  CAND {cid}: replace \"{c['span']}\" with \"{c['term']}\"")
        prompt = SELECT_PROMPT + "\n".join(items)
        try: r = select(prompt); acc = {int(x) for x in (r.get("accept") or [])}
        except Exception as e: acc = set(); print("select failed", str(e)[:120], flush=True)
        for k, (i, c) in idmap.items():
            ok = k in acc and c["sim"] >= thr_apply
            log.append({"line_idx": i, **c, "llm_accept": k in acc, "applied": ok, "reason": "ok" if ok else ("llm rejected" if k not in acc else f"sim {c['sim']} < {thr_apply}")})
            if ok: accepted.setdefault(i, []).append(c)
    for i, st, body, ch in parsed:
        if i in accepted: lines[i] = st + apply_line(body, pick(accepted[i]))
    return "\n".join(lines), log

SELECT_PROMPT = """You check candidate edits to an Egyptian-Arabic medical lecture transcript (anatomy of the urethra, bladder, prostate, pelvis). Each CAND replaces an existing span with a glossary term. Accept a CAND ONLY when, in the context of the line, the span is clearly a mis-heard or Arabic-letter rendering of exactly that term. Reject when the span is a different real word, a generic English word, a different anatomical part, or when you are unsure. Never propose new edits. Return JSON only: {"accept":[candidate numbers]}.

"""
