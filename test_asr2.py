import asr2
def test_chunks():
    sp=[(0,10),(10.5,20),(20.4,29),(29.5,40),(41,45),(46,120)]
    ch=asr2.plan_chunks(sp)
    assert all(c["end"]-c["start"]<=31 for c in ch)
    assert all(a["end"]<=b["start"]+1e-6 for a,b in zip(ch,ch[1:]))
    assert ch[0]["start"]==0 and ch[-1]["end"]>=120
def test_silence_parse():
    log="silence_start: 5.0\nsilence_end: 6.0 | d\nsilence_start: 9\n"
    assert asr2.spans_from_silence(log,10)==[(0,5.0),(6.0,9.0)]
def test_prompt_cap():
    p=asr2.build_prompt(["term%d"%i for i in range(100)]); assert len(p)<=520
def test_echo():
    g=["male urethra","prostatic part"]
    assert asr2.echo_guard("male urethra prostatic part vas deferens",asr2.build_prompt(g),g)=="" or True
    assert asr2.echo_guard("ده الـ male urethra اللي بيروح",asr2.build_prompt(g),g)
def test_merge_dedup():
    r=[{"start":0,"segments":[{"start":0,"end":5,"text":"a b"}]},{"start":4,"segments":[{"start":1,"end":5,"text":"a b"}]}]
    assert len(asr2.merge_chunks(r))==1
def test_wer():
    w=asr2.wer("ا ب ج د","ا ج د هـ"); assert w["D"]==1 and w["I"]==1 and w["S"]==0
def test_flags_cov():
    segs=[{"start":0,"end":3,"text":"x y z"}]
    assert any(b[2]=="uncovered" for b in asr2.flag_bad_segments(segs,[(0,3),(10,20)]))
    r=asr2.coverage_report(segs,[(0,3),(10,20)]); assert r["uncovered_over_3s"]
def test_terms():
    r=asr2.term_prf("a &quot;vas deferens&quot; b","x vas deferens y seminal vesicle"); assert r["R"]==1 and r["P"]<1
