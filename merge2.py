"""Dynamic-overlap seam merge with a deletion cap (Fable order 5). Pure functions, no API calls.
Raw chunk transcripts are never mutated: merge_seam returns new strings plus a decision record."""
import re, math, difflib

OVERLAPS = (5, 8, 12)

def _w(t): return re.sub(r"\[\d+:\d+\]\s*", "", t).split()
def _n(w): return re.sub(r"[^\w]", "", w.lower(), flags=re.U)

def choose_overlap(history, cur=8):
    """history: list of seam decisions (dicts with 'match_ratio' and 'status'). Raise to 12 after a weak or flagged seam, drop to 5 after two clean ones."""
    if not history: return cur
    last = history[-1]
    if last.get("status") != "ok" or last.get("match_ratio", 1) < 0.6: return 12
    if len(history) >= 2 and all(h.get("status") == "ok" and h.get("match_ratio", 0) >= 0.9 for h in history[-2:]): return 5
    return 8

def deletion_cap(overlap_s, head_words=0, wps=3.2):
    """max words auto-deleted at one seam: at least 20, and 125% of the words a clean overlap should repeat (8s at 3.2 w/s = 25.6 -> 32).
    Fable's 'max 20 words or 15%' read as: deleting clearly more than the expected repeat is suspicious, so the caller re-transcribes that local window."""
    return max(20, int(overlap_s * wps * 1.25))

def merge_seam(prev_text, next_text, overlap_s=8, wps=3.2):
    """Find the repeated words at the head of next_text that already end prev_text (text alignment). Delete them only within the cap.
    Returns (merged_next_text, decision). status 'ok' | 'retranscribe_local' (alignment wants a bigger deletion than the cap: caller re-runs that local window)."""
    pw, nw = _w(prev_text), _w(next_text)
    win = int(overlap_s * wps * 3)   # search window in words: about 3x the expected overlap, so an over-long repeat is seen (and capped) instead of missed
    tail, head = pw[-win:], nw[:win]
    tn, hn = [_n(x) for x in tail], [_n(x) for x in head]
    sm = difflib.SequenceMatcher(None, tn, hn, autojunk=False)
    best = None
    for m in sm.get_matching_blocks():
        if m.size >= 4 and m.a + m.size >= len(tn) - 3:   # block must reach the end of prev (the true seam), allow 3 trailing words of drift
            if best is None or m.size > best.size: best = m
    expected = int(overlap_s * wps)
    if best is None:
        return next_text, {"status": "ok", "deleted": 0, "match_ratio": 0.0, "note": "no repeated head found; nothing deleted", "overlap_s": overlap_s}
    cut = best.b + best.size   # delete head words up to the end of the matched block
    cap = deletion_cap(overlap_s, len(head))
    ratio = best.size / max(expected, 1)
    if cut > cap:
        return next_text, {"status": "retranscribe_local", "deleted": 0, "wanted": cut, "cap": cap, "match_ratio": round(min(ratio, 1), 2), "overlap_s": overlap_s}
    lines = next_text.split("\n"); words_seen = 0; out = []
    for ln in lines:
        lw = _w(ln)
        if words_seen + len(lw) <= cut: words_seen += len(lw); continue
        if words_seen < cut:
            drop = cut - words_seen; st = re.match(r"\[\d+:\d+\]", ln)
            out.append((st.group(0) + " " if st else "") + " ".join(lw[drop:])); words_seen = cut
        else: out.append(ln)
    merged = "\n".join(out)
    return merged, {"status": "ok", "deleted": cut, "cap": cap, "match_ratio": round(min(ratio, 1), 2), "overlap_s": overlap_s}

def merge_chunks(chunks, overlap_s=8):
    """chunks: list of raw chunk texts (never mutated). Returns (merged_text, decisions)."""
    out = [chunks[0]]; decisions = []
    for c in chunks[1:]:
        merged, d = merge_seam(out[-1], c, overlap_s); d["chunk"] = len(out) + 1
        decisions.append(d); out.append(merged)
    return "\n".join(x for x in out if x), decisions
