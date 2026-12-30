"""Turns broadcast talk into football facts, and broadcast sound into text (on this computer, no account needed)."""
import difflib,os,queue,re,sys,tarfile,threading,urllib.request
H=os.path.dirname(os.path.abspath(__file__));MD=os.path.join(H,'speech');ASR='sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8';REL='https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/'
nk=lambda s:re.sub(r'[^a-z]','',re.sub(r'\b(jr|sr|ii|iii|iv)\b\.?','',s.lower()))
CUE=[(r'\bshot ?gun\b',dict(shotgun=1,under=0)),(r'\bpistol\b',dict(shotgun=1,under=0)),(r'\bunder center\b',dict(shotgun=0,under=1)),(r'\bempty (backfield|set|formation)\b|\bempties the backfield\b|\bfive wide\b',dict(shotgun=1,under=0,bf=0)),(r'\bno[- ]huddle\b|\bhurry[- ]?up\b',dict(no_huddle=1)),(r'\b(in motion|motions?|motioning)\b',dict(mot=1)),(r'\bi[- ]formation\b',dict(shotgun=0,under=1,bf=2)),(r'\b(stacked|loaded) box\b',dict(box=8))]
NUM={'five':5,'six':6,'seven':7,'eight':8,'nine':9}
HURT=r'\b(injur\w*|hurt|shaken up|down on the (field|turf|play)|helped off|carted|limping|medical tent|locker room|questionable to return|doubtful to return|out for the (game|rest))\b'
MAN=r'\bman[- ]to[- ]man\b|\bman coverage\b|\bpress[- ]man\b|\bin man\b|\bcover[- ](zero|one|0|1)\b|\bman[- ]under\b'
ZONE=r'(?<!inside )(?<!outside )(?<!split )(?<!wide )(?<!mid )(?<!end )(?<!red )\bzone (coverage|look|defense)\b|\b(in|playing|to) (a )?(soft )?zone\b|\bcover[- ](two|three|four|six|2|3|4|6)\b|\btampa[- ](two|2)\b|\bquarters coverage\b'
# words between a defender and a receiver that mean one is on the other
LINK=re.compile(r"^(is |are |'s |has |will |gonna |going to |be |been |lined up |line up |lines up |right |out |there |again |it's |man to man |one on one |one-on-one |the |job |of |matchup )*(on|over|across from|covering|covers|guarding|guards|guarded by|covered by|shadowing|shadows|shadowed by|match(ed)? up (with|against|on)|matches up (with|against)|line[ds]? up (against|across from|over|on)|working against|one[- ]on[- ]one (with|against)|man[- ]to[- ]man (with|on|against)|against|traveling with|following|draws|gets|versus|vs)( the| rookie| veteran| cornerback| corner| safety| linebacker| receiver| wide receiver| tight end| running back)*$")
class Names:
    """players: [{n,team,u,g}]. Finds the ones a sentence mentions, forgiving small speech-to-text slips."""
    def __init__(s,players):
        s.by={}
        for p in players:
            w=[nk(x) for x in re.sub(r'\b(Jr|Sr|II|III|IV)\b\.?','',p['n']).split()];w=[x for x in w if x]
            if len(w)>1:s.by.setdefault(tuple(w[1:]),[]).append(dict(p,first=w[0]))
        s.big=max(map(len,s.by),default=1)
    def pick(s,c,first):
        f=[p for p in c if first and (p['first']==first or (len(first)>3 and difflib.SequenceMatcher(None,first,p['first']).ratio()>.8))]
        if f:c=f
        out=[]
        for t in {p['team'] for p in c}:   # same surname twice on a team: only the clear regular
            k=sorted((p for p in c if p['team']==t),key=lambda p:-p['u'])
            if len(k)==1 or k[0]['u']>2*k[1]['u']+.1:out.append(k[0])
        return out
    def find(s,text):
        T=[(m[0],m.start(),m.end()) for m in re.finditer(r"[A-Za-z][A-Za-z'’.\-]*",text)];W=[nk(re.sub(r"['’]s$",'',t[0])) for t in T];W=['st' if w=='saint' else w for w in W];cased=text!=text.lower() and text!=text.upper();hit=[];i=0
        while i<len(T):
            best=None
            for k in range(min(s.big,len(T)-i),0,-1):
                g=tuple(W[i:i+k])
                if g in s.by and (not cased or T[i+k-1][0][0].isupper()):best=(k,s.by[g]);break
            if best is None and (not cased or T[i][0][0].isupper()):
                for k in(2,1):   # "La Porta", "Ya Sin", "Gibs"
                    g=''.join(W[i:i+k])
                    if len(T)-i<k or len(g)<4 or (k==2 and cased and not T[i+1][0][0].isupper()):continue
                    z=[(1. if g==''.join(q) else difflib.SequenceMatcher(None,g,''.join(q)).ratio(),q) for q in s.by if abs(len(''.join(q))-len(g))<3 and q[0][0]==g[0]];z=max(z,default=(0,))
                    if z[0]>=(.99 if not cased else .82):best=(k,s.by[z[1]]);break
            if best:
                c=s.pick(best[1],W[i-1] if i else '')
                st=T[i-1][1] if i and any(W[i-1]==p['first'] for p in c) else T[i][1]
                if c:hit.append((st,T[i+best[0]-1][2],c))
                i+=best[0]
            else:i+=1
        return hit
def hear(text,names,off=None):
    """-> cues, hurt [(team,name)], pairs [(receiver,defender)], coverage"""
    t=text.lower();c={}
    for k,v in CUE:
        if re.search(k,t):c.update(v)
    m=re.search(r'\b(five|six|seven|eight|nine|[5-9])[- ]?(men|man|guys|defenders)? ?in the box\b|\b(five|six|seven|eight|nine)[- ]man box\b',t)
    if m:w=m[1] or m[3];c['box']=NUM.get(w) or int(w)
    hurt=[];pairs=[];H=names.find(text)
    if re.search(HURT,t) and not re.search(r"\b(not|no|isn.t|wasn.t) (injured|hurt)\b",t):
        for a,b,p in H:
            e=re.search(r'[.!?](\s|$)',text[b:]);z=re.search(HURT,t[b:b+(e.start() if e else 999)])
            if len(p)==1 and z:hurt.append((p[0]['team'],p[0]['n']))
    if off:
        for x,y in zip(H,H[1:]):
            q=text[x[1]:y[0]];q=re.sub(r"[^a-z' \-]",' ',q.lower()) if not re.search(r'[.!?;]\s',q) else '#';q=re.sub(r'\s+',' ',q).strip()
            q=re.sub(r"^'s ",'is ',q)
            if not LINK.match(q):continue
            A=lambda h:next((p for p in h[2] if p['team']==off and p['g'] in('rec','rb')),None);B=lambda h:next((p for p in h[2] if p['team']!=off and p['g'] in('db','lb')),None)
            r,d=(A(y),B(x)) if B(x) and A(y) else (A(x),B(y))
            if r and d and not(q=='on' and d is B(y)):pairs.append((r['n'],d['n']))
    cov='man' if re.search(MAN,t) else 'zone' if re.search(ZONE,t) else None
    return c,hurt,pairs,cov
def have():return os.path.isdir(os.path.join(MD,ASR)) and os.path.isfile(os.path.join(MD,'silero_vad.onnx'))
def fetch():
    os.makedirs(MD,exist_ok=True)
    def get(n):
        o=os.path.join(MD,n);seen=[-1]
        def show(b,s,t):
            k=int(b*s*10/max(t,1))
            if k!=seen[0]:seen[0]=k;print(f'\r{n}: {min(100,k*10)}%',end='',flush=True)
        urllib.request.urlretrieve(REL+n,o,show);print();return o
    get('silero_vad.onnx');a=get(ASR+'.tar.bz2')
    with tarfile.open(a) as z:z.extractall(MD,filter='data')
    os.remove(a);print('Speech model ready.')
class Ear:
    """Feed it 16 kHz mono samples; it calls say(sentence) for each stretch of speech."""
    def __init__(s,say,threads=3):
        import sherpa_onnx as so;d=os.path.join(MD,ASR)
        s.rec=so.OfflineRecognizer.from_transducer(encoder=d+'/encoder.int8.onnx',decoder=d+'/decoder.int8.onnx',joiner=d+'/joiner.int8.onnx',tokens=d+'/tokens.txt',model_type='nemo_transducer',num_threads=threads)
        c=so.VadModelConfig();c.silero_vad.model=os.path.join(MD,'silero_vad.onnx');c.silero_vad.threshold=.4;c.silero_vad.min_silence_duration=.35;c.silero_vad.min_speech_duration=.4;c.silero_vad.max_speech_duration=9;c.sample_rate=16000
        s.vad=so.VoiceActivityDetector(c,buffer_size_in_seconds=60);s.w=c.silero_vad.window_size;s.q=queue.Queue(200);s.say=say;s.buf=None;s.err='';threading.Thread(target=s.loop,daemon=True).start()
    def add(s,pcm):
        try:s.q.put_nowait(pcm)
        except queue.Full:pass
    def loop(s):
        import numpy as np;b=np.zeros(0,np.float32)
        while True:
            x=s.q.get()
            try:
                if x is None:s.vad.flush()
                else:
                    b=np.r_[b,np.frombuffer(x,np.int16).astype(np.float32)/32768]
                    while len(b)>=s.w:s.vad.accept_waveform(b[:s.w]);b=b[s.w:]
                while not s.vad.empty():
                    a=s.vad.front.samples;s.vad.pop();st=s.rec.create_stream();st.accept_waveform(16000,a);s.rec.decode_stream(st);t=st.result.text.strip()
                    if t:s.say(t)
            except Exception as e:s.err=f'{type(e).__name__}: {e}'
