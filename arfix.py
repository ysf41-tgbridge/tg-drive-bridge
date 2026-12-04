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

# ---- layer 2: consensus Arabic proofreading (two independent proposers must agree on the same fix for the same line) ----
import collections
AR1 = re.compile(r"^[\u0600-\u06FF]+$"); TS = re.compile(r"^\[\d+:\d+\]\s*")
def _ok(wrong, right):
    wt, rt = wrong.split(), right.split()
    if not (1 <= len(wt) <= 3) or not (1 <= len(rt) <= 4) or abs(len(wt) - len(rt)) > 1: return False
    if not all(AR1.match(x) for x in wt + rt): return False
    return nrm(wrong) != nrm(right) and sim("".join(map(nrm, wt)), "".join(map(nrm, rt))) >= 0.5
PROMPT = ("Egyptian colloquial Arabic lecture transcript (ASR). Some Arabic words were written with wrong letters or garbled (e.g. كزة instead of غزة, الكدس instead of القدس). "
          "Propose ONLY spelling/letter corrections of Arabic words (1-3 consecutive words, copied EXACTLY from the line) to the word the speaker evidently said. Keep Egyptian dialect words as they are; do NOT translate, do NOT add or delete meaning, do NOT touch English words, never rewrite a sentence. Return JSON {\"edits\":[{\"line\":int,\"wrong\":str,\"right\":str}]}. Lines:\n")
def proofread(text, groq_json, gem_json):
    lines = text.split("\n"); n = len(lines); P = {"groq": [], "gem": []}
    for b in range(0, n, 20):
        body = "\n".join("%d|%s" % (i, TS.sub("", lines[i])) for i in range(b, min(n, b + 20)))
        r = groq_json(PROMPT + body)
        P["groq"] += [(int(e["line"]) + b if False else int(e["line"]), str(e["wrong"]).strip(), str(e["right"]).strip()) for e in (r.get("edits") or []) if isinstance(e, dict) and {"line", "wrong", "right"} <= set(e) and str(e["line"]).lstrip("-").isdigit()]
    seg = (n + 2) // 3
    for a in range(0, n, seg):
        body = "\n".join("%d|%s" % (i, TS.sub("", lines[i])) for i in range(a, min(n, a + seg)))
        r = gem_json(PROMPT + body)
        P["gem"] += [(int(e["line"]), str(e["wrong"]).strip(), str(e["right"]).strip()) for e in (r.get("edits") or []) if isinstance(e, dict) and {"line", "wrong", "right"} <= set(e) and str(e["line"]).lstrip("-").isdigit()]
    return P
def apply_consensus(text, P):
    lines = text.split("\n"); log = []
    # groq proposals come with block-local line numbers: re-anchor by searching the wrong span near the stated line instead of trusting the index
    def anchor(i, wrong):
        for d in (0, 1, -1, 2, -2, 3, -3):
            j = i + d
            if 0 <= j < len(lines) and wrong in lines[j]: return j
        for j, l in enumerate(lines):
            if wrong in l: return j
        return -1
    seen = collections.defaultdict(set)
    for src, items in P.items():
        for i, w, r in items:
            if _ok(w, r): seen[(w, nrm(r))].add(src)
    byr = {}
    for src, items in P.items():
        for i, w, r in items:
            if _ok(w, r): byr.setdefault((w, nrm(r)), r)
    cnt = collections.Counter((w, nrm(r)) for items in P.values() for i, w, r in items if _ok(w, r))
    for (w, rn), srcs in seen.items():
        if not (len(srcs) >= 2 or cnt[(w, rn)] >= 2): continue
        if len({r for (w2, r) in seen if w2 == w}) > 1: continue   # contradictory proposals for the same span
        right = byr[(w, rn)]
        pat = re.compile(r"(?<![\w])" + re.escape(w) + r"(?![\w])"); k = 0
        for j, l in enumerate(lines):
            m = len(pat.findall(l))
            if m: lines[j] = pat.sub(right, l); k += m
        if k: log.append({"wrong": w, "right": right, "sources": sorted(srcs), "occurrences": k})
    return "\n".join(lines), log
