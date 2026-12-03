import re, json, unittest, repair2, merge2, notes3
FIX = open("lab_transcript.txt", encoding="utf-8").read()

class Merge(unittest.TestCase):
    def mk(self, overlap_words):
        ws = re.sub(r"\[\d+:\d+\]\s*", "", FIX).split(); a = ws[:900]; b = ws[900 - overlap_words:1800]
        return " ".join(a), " ".join(b)
    def test_clean_seam_deleted_exactly(self):
        a, b = self.mk(24)
        m, d = merge2.merge_seam(a, b, 8)
        self.assertEqual(d["status"], "ok"); self.assertGreaterEqual(d["deleted"], 20); self.assertLessEqual(d["deleted"], 28)
        self.assertEqual(m.split()[0], re.sub(r"\[\d+:\d+\]\s*", "", FIX).split()[900])
    def test_no_overlap_nothing_deleted(self):
        ws = re.sub(r"\[\d+:\d+\]\s*", "", FIX).split(); m, d = merge2.merge_seam(" ".join(ws[:500]), " ".join(ws[900:1400]), 8)
        self.assertEqual(d["deleted"], 0); self.assertEqual(m, " ".join(ws[900:1400]))
    def test_cap_triggers_local_retranscribe(self):
        a, b = self.mk(60)   # 60 repeated words = more than the cap at 8s
        m, d = merge2.merge_seam(a, b, 8)
        self.assertEqual(d["status"], "retranscribe_local"); self.assertEqual(m, b)   # nothing auto-deleted
    def test_raw_chunks_immutable(self):
        a, b = self.mk(24); chunks = [a, b]; keep = list(chunks)
        merge2.merge_chunks(chunks, 8); self.assertEqual(chunks, keep)
    def test_stamp_kept_when_line_split(self):
        a = "[00:10] one two three four five six seven eight nine ten eleven twelve"
        b = "[00:14] seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen"
        m, d = merge2.merge_seam(a, b, 5)
        self.assertTrue(m.startswith("[00:14] thirteen"), m)
    def test_choose_overlap(self):
        self.assertEqual(merge2.choose_overlap([]), 8)
        self.assertEqual(merge2.choose_overlap([{"status": "retranscribe_local", "match_ratio": 0.9}]), 12)
        self.assertEqual(merge2.choose_overlap([{"status": "ok", "match_ratio": 0.95}] * 2), 5)

GLOSS = ["perineal membrane", "prostatic urethra", "corpus cavernosum", "UTI"]
class Repair(unittest.TestCase):
    def segs(self): return {"S0001": "[05:01] يبقى هنا الـ بيرينيال ممبرين وسط الـ prostatic urethra", "S0002": "[05:05] ال اق س مك ات اماكن ضيقه"}
    def test_term_applied_logged(self):
        e = [{"source_segment_id": "S0001", "original_span": "بيرينيال ممبرين", "replacement": "perineal membrane", "term_id": "g1", "confidence": 0.97}]
        out, log = repair2.apply_edits(self.segs(), e, GLOSS)
        self.assertIn("perineal membrane", out["S0001"]); self.assertTrue(log[0]["applied"]); self.assertEqual(log[0]["kind"], "term")
    def test_low_confidence_not_applied_but_logged(self):
        e = [{"source_segment_id": "S0001", "original_span": "بيرينيال ممبرين", "replacement": "perineal membrane", "term_id": "g1", "confidence": 0.8}]
        out, log = repair2.apply_edits(self.segs(), e, GLOSS)
        self.assertEqual(out, self.segs()); self.assertFalse(log[0]["applied"]); self.assertIn("confidence", log[0]["reason"])
    def test_non_glossary_replacement_rejected(self):
        e = [{"source_segment_id": "S0001", "original_span": "بيرينيال ممبرين", "replacement": "urethral stricture", "term_id": "x", "confidence": 0.99}]
        out, log = repair2.apply_edits(self.segs(), e, GLOSS); self.assertFalse(log[0]["applied"]); self.assertEqual(out, self.segs())
    def test_reword_and_filler_removal_rejected(self):
        e = [{"source_segment_id": "S0001", "original_span": "يبقى هنا", "replacement": "", "term_id": "x", "confidence": 0.99},
             {"source_segment_id": "S0001", "original_span": "وسط", "replacement": "in the middle of", "term_id": "x", "confidence": 0.99}]
        out, log = repair2.apply_edits(self.segs(), e, GLOSS); self.assertTrue(all(not r["applied"] for r in log)); self.assertEqual(out, self.segs())
    def test_span_must_be_verbatim(self):
        e = [{"source_segment_id": "S0001", "original_span": "ممبرين بيرينيال", "replacement": "perineal membrane", "term_id": "g", "confidence": 1}]
        out, log = repair2.apply_edits(self.segs(), e, GLOSS); self.assertFalse(log[0]["applied"])
    def test_spacing_fix(self):
        e = [{"source_segment_id": "S0002", "original_span": "ال اق س مك ات", "replacement": "الاقسمكات", "term_id": "sp", "confidence": 0.96}]
        out, log = repair2.apply_edits(self.segs(), e, GLOSS); self.assertEqual(log[0]["kind"], "spacing"); self.assertTrue(log[0]["applied"])
    def test_raw_segments_immutable(self):
        s = self.segs(); keep = dict(s)
        repair2.apply_edits(s, [{"source_segment_id": "S0001", "original_span": "بيرينيال ممبرين", "replacement": "perineal membrane", "confidence": 1}], GLOSS)
        self.assertEqual(s, keep)
    def test_repair_end_to_end_fake_llm(self):
        text = "\n".join(self.segs().values())
        def llm(p): return {"edits": [{"segment_id": "S0001", "original_span": "بيرينيال ممبرين", "replacement": "perineal membrane", "term_id": "g1", "confidence": 0.98}]}
        t, log = repair2.repair(text, GLOSS, llm); self.assertIn("perineal membrane", t); self.assertEqual(len(log), 1)

class Notes(unittest.TestCase):
    def test_three_stage_with_fake_llm(self):
        text = "\n".join(f"[00:{i:02d}] segment {i} prostatic urethra and membranous urethra detail {i}" for i in range(1, 41))
        calls = {"map": 0, "write": 0, "audit": 0}
        def llm(p):
            if p.startswith("Build a COVERAGE MAP"):
                calls["map"] += 1; ids = re.findall(r"^(S\d{4}):", p, re.M)
                return {"topics": [{"chapter": "Male Urethra", "topic": "Prostatic Part", "segment_ids": ids[:9]}, {"chapter": "Male Urethra", "topic": "Membranous Part", "segment_ids": ids[9:17]}]}   # drops the last ids on purpose
            if p.startswith("Write study-note"):
                calls["write"] += 1; n = int(re.search(r"About (\d+) words", p).group(1))
                return {"bullets": ["The prostatic urethra passes through the prostate and the membranous urethra follows it " + "detail " * (n // 3)] * 3}
            calls["audit"] += 1; return {"adds": [{"topic": "Prostatic Part", "bullet": "Extra fact about the prostatic urethra from the transcript"}]}
        d, rep = notes3.build(text, llm, target_words=400)
        self.assertEqual(rep["segments"], 40); self.assertTrue(any(t for t in d["chapters"]))
        titles = [c["title"] for c in d["chapters"]]; self.assertIn("Male Urethra", titles); self.assertIn("Lecture", titles)   # orphan segments land in an explicit catch-all chapter
        self.assertGreater(calls["map"], 1); self.assertGreater(calls["write"], 2)
        self.assertFalse(any(re.search("[\u0600-\u06FF]", b) for c in d["chapters"] for s in c["sections"] for t in s["subsections"] for b in t["bullets"]))
    def test_arabic_bullets_rejected(self):
        topics = [{"chapter": "A", "topic": "T", "segment_ids": ["S0001"]}]; segs = {"S0001": "the prostatic urethra is wide"}
        out = notes3.stage_b(topics, segs, lambda p: {"bullets": ["هذا عربي prostatic urethra"]})
        self.assertEqual(out[0]["bullets"], [])

if __name__ == "__main__": unittest.main(verbosity=1)

def test_evidence_gate():
    import repair2 as r
    assert r.phon_sim("البلدر نيك", "bladder neck") >= r.PHON_MIN
    assert r.phon_sim("البلدر نيك", "urinary bladder") < r.PHON_MIN
    assert r.phon_sim("البرينيم", "brineal membrane") < r.PHON_MIN
    ok, _ = r.evidence_ok("الفاس ديفرنس", "vas deferens"); assert ok
    ok, why = r.evidence_ok("الفاس ديفرنس", "vas deferens", supports=["no term here"]); assert not ok
    r.EVIDENCE = True
    try:
        segs = {"s1": "ده البلدر نيك مهم"}
        e = {"source_segment_id": "s1", "original_span": "البلدر نيك", "replacement": "urinary bladder", "confidence": 0.99}
        out, log = r.apply_edits(segs, [e], ["urinary bladder", "bladder neck"])
        assert not log[0]["applied"] and out["s1"] == segs["s1"]
        e["replacement"] = "bladder neck"; out, log = r.apply_edits(segs, [e], ["urinary bladder", "bladder neck"])
        assert log[0]["applied"] and "bladder neck" in out["s1"]
    finally: r.EVIDENCE = False
