import lecture
def test_terms():
    r=lecture.t1_terms("ده male urethra و male urethra و vas deferens مرة واحدة", seed=["Renal"])
    assert r==["Renal","male urethra"], r
def test_flag_default_off():
    import os; assert not os.environ.get("ASR_T1")
