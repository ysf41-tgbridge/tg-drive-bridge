#!/usr/bin/env python3
"""Flow-match score (lab only). FLOW_TXT = text extracted from the Flow verbatim PDF (pdftotext). usage: flowscore.py DIR_or_transcript.txt ...
4-gram recall/precision on normalized Arabic letters (NFKC, no diacritics/spaces) + English-term overlap. Flow is the target, not ground truth."""
import os
import re,sys,glob,collections
import unicodedata
def norm(s):
    s=unicodedata.normalize('NFKC',s)
    s=re.sub(r'[\u202a-\u202e\u200e\u200f\u2066-\u2069]','',s)
    s=re.sub(r'\[\d+:\d+\]','',s); s=re.sub(r'\b\d{1,2}:\d{2}\b','',s)
    s=re.sub(r'[\u064B-\u0652\u0670\u0640]','',s)
    for a,b in (("أ","ا"),("إ","ا"),("آ","ا"),("ى","ي"),("ة","ه"),("ؤ","و"),("ئ","ي")): s=s.replace(a,b)
    s=re.sub(r'[^\w]','',s,flags=re.U).lower(); return s
def ngrams(s,n=4): return collections.Counter(s[i:i+n] for i in range(len(s)-n+1))
def terms(t): return {w.lower() for w in re.findall(r'[A-Za-z][A-Za-z\-]{3,}',t)}
flow=open(os.environ.get('FLOW_TXT','/tmp/flow_verb.txt'),encoding='utf-8').read().replace('&quot;',' ').replace('&amp;',' ').replace('&#39;',"'")
fn=norm(flow); fg=ngrams(fn); ft=terms(flow)
print('flow chars',len(fn),'EN terms',len(ft))
for name,p in [(a,a) for a in sys.argv[1:]]:
    t=open(glob.glob(p+'/*transcript.txt')[0] if not p.endswith('.txt') else p,encoding='utf-8').read()
    n=norm(t); g=ngrams(n)
    inter=sum((fg&g).values())
    rec=inter/max(sum(fg.values()),1); prec=inter/max(sum(g.values()),1)
    tt=terms(t)
    print(name,'chars',len(n),'4gram recall vs Flow %.2f precision %.2f'%(rec,prec),'EN terms',len(tt),'EN∩Flow',len(tt&ft),'Flow EN missed',len(ft-tt))
