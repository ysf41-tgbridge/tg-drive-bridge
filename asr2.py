"""asr2: offline pieces for VAD-chunked ASR (not imported by the bridge; nothing here calls an API)."""
import re, json, hashlib, subprocess, unicodedata

def speech_spans(path, noise="-35dB", min_sil=0.35, dur=None):
    """Local VAD stand-in: ffmpeg silencedetect. Returns [(start,end)] of non-silent speech."""
    out = subprocess.run(["ffmpeg","-v","info","-i",path,"-af",f"silencedetect=noise={noise}:d={min_sil}","-f","null","-"],
                         capture_output=True, text=True).stderr
    return spans_from_silence(out, dur or _dur(out))

def _dur(log):
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", log)
    return int(m[1])*3600+int(m[2])*60+float(m[3]) if m else 0.0

def spans_from_silence(log, dur):
    sil=[]; st=None
    for m in re.finditer(r"silence_(start|end): (-?[\d.]+)", log):
        v=float(m[2])
        if m[1]=="start": st=max(v,0)
        elif st is not None: sil.append((st,v)); st=None
    if st is not None: sil.append((st,dur))
    sp=[]; t=0.0
    for a,b in sil:
        if a-t>0.05: sp.append((t,a))
        t=b
    if dur-t>0.05: sp.append((t,dur))
    return sp

def plan_chunks(spans, target=27.0, cap=30.0, min_gap=0.3, pad=0.2):
    """Group speech spans into chunks of ~target s, hard cap, cut only in silences. Zero overlap.
    A single span longer than cap is split at its midpoint-ish (flagged forced=True)."""
    chunks=[]; cur=None
    def flush():
        nonlocal cur
        if cur: chunks.append(cur); cur=None
    for a,b in spans:
        while b-a>cap:
            flush(); chunks.append({"start":a,"end":a+target,"forced":True}); a+=target
        if cur is None: cur={"start":a,"end":b,"forced":False}; continue
        if b-cur["start"]<=target or (b-cur["start"]<=cap and cur["end"]-cur["start"]<target*0.6):
            cur["end"]=b
        else:
            flush(); cur={"start":a,"end":b,"forced":False}
    flush()
    for c in chunks:
        c["start"]=round(max(c["start"]-pad,0),3); c["end"]=round(c["end"]+pad,3)
    for i in range(1,len(chunks)):  # padding must not overlap the previous chunk
        if chunks[i]["start"]<chunks[i-1]["end"]:
            mid=(chunks[i]["start"]+chunks[i-1]["end"])/2
            chunks[i-1]["end"]=chunks[i]["start"]=round(mid,3)
    return chunks

def norm(s):
    s=unicodedata.normalize("NFKC",s.replace("&quot;",'"'))
    s=re.sub(r"[\u064B-\u065F\u0670\u0640]","",s)
    s=re.sub("[أإآ]","ا",s).replace("ة","ه").replace("ى","ي")
    s=re.sub(r"[^\w\s]"," ",s.lower())
    return s.split()

def build_prompt(region_terms, prior_terms=(), style="محاضرة طب باللهجة المصرية. المصطلحات الإنجليزية تُكتب بالحروف اللاتينية:", max_terms=40, max_chars=520):
    """Style sentence + 20-40 Latin terms (region terms first, then recent emitted). Whisper keeps the last 224 tokens."""
    seen=[]; 
    for t in list(region_terms)+list(prior_terms):
        if t and t.lower() not in [x.lower() for x in seen]: seen.append(t)
    seen=seen[:max_terms]
    p=style+" "+", ".join(seen)
    while len(p)>max_chars and len(seen)>1:
        seen.pop(); p=style+" "+", ".join(seen)
    return p

def echo_guard(text, prompt, glossary):
    """Drop output that is the prompt echoed back, or a glossary term list with no other speech."""
    toks=norm(text); ptoks=set(norm(prompt))
    if not toks: return ""
    gl=set(w for g in glossary for w in norm(g))
    if len(toks)>=6 and sum(t in ptoks for t in toks)/len(toks)>0.85: return ""
    if len(toks)>=4 and sum(t in gl for t in toks)/len(toks)==1.0 and len(set(toks))==len(toks): return ""
    return text

def flag_bad_segments(segs, vad_spans, min_cov=3.0):
    """Return time spans to retry: VAD speech >=min_cov s with no word, low logprob, high no_speech, repetition, or 1-2 word line before a gap."""
    bad=[]
    for s in segs:
        if s.get("avg_logprob",0)<-0.9 or s.get("no_speech_prob",0)>0.6 or s.get("compression_ratio",0)>2.4:
            bad.append((s["start"],s["end"],"lowconf"))
    for a,b in vad_spans:
        cov=sum(max(0,min(b,s["end"])-max(a,s["start"])) for s in segs if s["text"].strip())
        if (b-a)-cov>=min_cov: bad.append((a,b,"uncovered"))
    for i,s in enumerate(segs[:-1]):
        if len(s["text"].split())<=2 and segs[i+1]["start"]-s["end"]>5: bad.append((s["start"],segs[i+1]["start"],"short_before_gap"))
    return sorted(set(bad))

def merge_chunks(results):
    """results: [{start, segments:[{start,end,text}]}] in chunk-local time. Deterministic, text-model free.
    Offsets, sorts, drops exact boundary duplicates (same normalized text overlapping in time)."""
    segs=[]
    for r in sorted(results,key=lambda r:r["start"]):
        for s in r["segments"]:
            segs.append({"start":round(r["start"]+s["start"],2),"end":round(r["start"]+s["end"],2),"text":s["text"].strip()})
    segs.sort(key=lambda s:(s["start"],s["end"]))
    out=[]
    for s in segs:
        if out and norm(out[-1]["text"])==norm(s["text"]) and s["start"]<out[-1]["end"]: continue
        out.append(s)
    return out

def pick_hypothesis(hyps):
    """hyps: [{engine,text,coverage,avg_logprob}] -> best by coverage then logprob."""
    return max(hyps,key=lambda h:(round(h.get("coverage",0),2),h.get("avg_logprob",-9)))

def coverage_report(segs, vad_spans):
    sp=sum(b-a for a,b in vad_spans) or 1
    cov=0; unc=[]
    for a,b in vad_spans:
        c=sum(max(0,min(b,s["end"])-max(a,s["start"])) for s in segs if s["text"].strip())
        c=min(c,b-a); cov+=c
        if b-a-c>3: unc.append((round(a,1),round(b-c-a,1)))
    # longest stamped gap
    st=sorted(s["start"] for s in segs)
    gaps=[b-a for a,b in zip(st,st[1:])]
    dup=sum(1 for x,y in zip(segs,segs[1:]) if norm(x["text"])==norm(y["text"]) and x["text"].strip())
    return {"speech_coverage":round(cov/sp,4),"uncovered_over_3s":unc,"stamp_gaps_over_5s":sum(g>5 for g in gaps),
            "stamp_gaps_over_10s":sum(g>10 for g in gaps),"max_gap":round(max(gaps),1) if gaps else 0,"duplicates":dup}

def wer(ref, hyp):
    """Word-level edit distance on normalized tokens -> (S,D,I,N,wer)."""
    r,h=norm(ref),norm(hyp); n,m=len(r),len(h)
    d=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): d[i][0]=i
    for j in range(m+1): d[0][j]=j
    for i in range(1,n+1):
        for j in range(1,m+1):
            d[i][j]=min(d[i-1][j-1]+(r[i-1]!=h[j-1]),d[i-1][j]+1,d[i][j-1]+1)
    i,j=n,m; S=D=I=0
    while i or j:
        if i and j and d[i][j]==d[i-1][j-1]+(r[i-1]!=h[j-1]):
            S+=r[i-1]!=h[j-1]; i-=1; j-=1
        elif i and d[i][j]==d[i-1][j]+1: D+=1; i-=1
        else: I+=1; j-=1
    return {"S":S,"D":D,"I":I,"N":n,"wer":round((S+D+I)/max(n,1),4)}

def latin_terms(text):
    t=text.replace("&quot;",'"')
    return [m.lower() for m in re.findall(r"[A-Za-z][A-Za-z\-']+(?: [A-Za-z][A-Za-z\-']+)*",t)]

def term_prf(ref, hyp):
    R=set(latin_terms(ref)); H=set(latin_terms(hyp)); tp=len(R&H)
    p=tp/len(H) if H else 0; r=tp/len(R) if R else 0
    return {"P":round(p,3),"R":round(r,3),"F1":round(2*p*r/(p+r),3) if p+r else 0,"ref_terms":len(R),"hyp_terms":len(H)}

def manifest(audio_path, chunks, cfg, prompts, timings=None):
    h=hashlib.sha256(open(audio_path,"rb").read()).hexdigest()
    return {"audio_sha256":h,"chunks":chunks,"config":cfg,"config_hash":hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:12],
            "prompt_hashes":[hashlib.sha256(p.encode()).hexdigest()[:12] for p in prompts],"timings":timings or []}

def pick_probe_windows(spans, starts=(180,315,665,1130,900,1350), length=90):
    """Six 90 s windows (540 s) snapped to the nearest silence boundary at or before each start."""
    ends=[b for a,b in spans]; out=[]
    for s in starts:
        c=[e for e in ends if e<=s]; s0=max(c) if c else s
        out.append((round(s0,1),round(min(s0+length,spans[-1][1]),1)))
    return out
