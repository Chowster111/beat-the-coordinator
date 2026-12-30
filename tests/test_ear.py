"""Synthetic announcer over synthetic crowd noise, through the same path the page uses."""
import sys,json,time,numpy as np;sys.path.insert(0,'app')
import sherpa_onnx as so
from listen import *
L=json.load(open('app/lineups.json'))['teams'];N=Names([dict(n=z['n'],team=t,u=z['u'],g=z['g']) for t in('NYG','DET') for z in L[t]])
S=["Third and one for Detroit. Goff in the shotgun, Gibbs to his left.","Eight in the box for the Giants, and they are showing zone coverage.","Phillips on Saint Brown out wide, man to man.","Andru Phillips lined up across from Jameson Williams.","LaPorta covered by Reese on the near side.","Amon-Ra Saint Brown is shaken up on the play.","Detroit goes no huddle, Goff under center."]
rng=np.random.default_rng(0)
def rs(x,r):n=int(len(x)*16000/r);return np.interp(np.arange(n)*r/16000,np.arange(len(x)),x)
z=np.load('data/clips.npz');clip=[z[k] for k in z.files]
want=[hear(s,N,'DET') for s in S]
for db in(99,10,3):
    out=[];ear=Ear(lambda t:out.append(t));x=np.concatenate([np.r_[k,np.zeros(11000)] for k in clip]);n=rng.standard_normal(len(x)+16000);f=np.fft.rfft(n);h=np.fft.rfftfreq(len(n),1/16000);f*=np.where(h<80,0,1/np.sqrt(np.maximum(h,80)));n=np.fft.irfft(f,len(n))[:len(x)]*(1+.4*np.sin(np.arange(len(x))/16000*1.3))
    n*=np.sqrt(np.mean(np.concatenate(clip)**2)/np.mean(n**2))*10**(-db/20);y=(np.clip((x+n)*.7,-1,1)*32767).astype(np.int16);t=time.time()
    for i in range(0,len(y),4096):ear.q.put(y[i:i+4096].tobytes())
    ear.q.put(None)
    while not ear.q.empty():time.sleep(.2)
    time.sleep(2.5);got=[hear(o,N,'DET') for o in out];m=lambda R:(sorted({k for r in R for k in r[0].items()}),sorted({n for r in R for n in r[1]}),sorted({p for r in R for p in r[2]}),sorted({r[3] for r in R if r[3]}))
    A,B=m(want),m(got);w=sum(map(len,A));g=sum(len(set(a)&set(b)) for a,b in zip(A,B));print('noise',db,'dB below: facts kept',g,'of',w,'| extra',sum(len(set(b)-set(a)) for a,b in zip(A,B)),'| audio',round(len(y)/16000),'s, took',round(time.time()-t,1),ear.err);print('  ',' / '.join(out))
