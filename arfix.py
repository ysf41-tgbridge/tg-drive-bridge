"""Arabic-letter repair for the verbatim (audio-only, free, replace-only, logged). Layer 1: fixed library of common religious/greeting formulas (arphrases.txt), fuzzy window match on normalized letters; a garbled stretch is replaced by the standard wording only above a similarity threshold. Layer 2 (arproof): consensus Arabic proofreading."""
import re, os, json
import repair2
DIAC = re.compile(r"[\u064B-\u065F\u0670\u0640]")
def nrm(s):
    s = DIAC.sub("", s); s = re.sub("[أإآٱ]", "ا", s); s = s.replace("ة", "ه").replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    return s
ARTOK = re.compile(r"[\u0600-\u06FF]+")
def sim(a, b):
    if not a or not b: return 0.0
    return 1 - repair2._lev(a, b) / max(len(a), len(b))
def load_phrases(path="arphrases.txt"):
    return [l.strip() for l in open(path, encoding="utf-8") if l.strip() and not l.startswith("#")]
def apply_phrases(text, phrases, thr=0.62, thr3=0.78):
    toks = [(m.start(), m.end(), m.group()) for m in ARTOK.finditer(text)]
    norm = [nrm(t[2]) for t in toks]
    cands = []
    for p in phrases:
        pw = p.split(); k = len(pw); pn = "".join(nrm(w) for w in pw)
        th = thr3 if k <= 3 else thr
        for m in range(max(2, k - 2), k + 4):
            for i in range(0, len(toks) - m + 1):
                # window must be contiguous in the text (only whitespace/timestamps between tokens)
                seg = norm[i:i + m]; s = "".join(seg)
                if abs(len(s) - len(pn)) > max(4, len(pn) * 0.35): continue
                sc = sim(s, pn)
                if sc >= th:
                    gap = text[toks[i][0]:toks[i + m - 1][1]]
                    if len(re.sub(r"\[\d+:\d+\]", "", gap)) > len(s) * 3 + 40: continue   # tokens not near each other
                    cands.append((sc, i, m, p))
    cands.sort(key=lambda c: (-c[0], -c[2])); used = set(); chosen = []
    for sc, i, m, p in cands:
        if any(j in used for j in range(i, i + m)): continue
        orig = " ".join(t[2] for t in toks[i:i + m])
        if nrm(orig) == nrm(p): used.update(range(i, i + m)); continue   # already right
        used.update(range(i, i + m)); chosen.append((i, m, p, round(sc, 3), orig))
    out = text; log = []
    for i, m, p, sc, orig in sorted(chosen, key=lambda c: -c[0]):   # right to left keeps offsets valid
        a, b = toks[i][0], toks[i + m - 1][1]
        seg = text[a:b]; stamps = re.findall(r"\s*\[\d+:\d+\]\s*", seg)
        out = out[:a] + p + ("".join(stamps) and "".join(stamps)) + out[b:]
        log.append({"orig": orig, "new": p, "sim": sc})
    return out, log[::-1]
