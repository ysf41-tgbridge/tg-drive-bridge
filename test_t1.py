import lecture
def test_terms():
    t=" و ".join(["ده male urethra"]*4+["vas deferens"]*2+["neck"]*5)
    r=lecture.t1_terms(t, seed=["Renal"])
    assert r==["Renal","male urethra"], r
def test_flag_default_off():
    import os; assert not os.environ.get("ASR_T1")
def test_ghm_disabled_by_default():
    import os
    os.environ.pop("GHM",None); os.environ["GITHUB_MODELS_TOKEN"]="x"
    try: lecture.ghmodels_chat("hi"); assert False
    except RuntimeError as e: assert "disabled" in str(e)
