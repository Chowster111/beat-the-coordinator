import sys,json;sys.path.insert(0,'app')
import live,time,numpy as np
from live import *
d=json.load(open('data/espn_401873155.json'));t=time.time();g=Game(Brain(),d,True);print('init',round(time.time()-t,1),g.home,g.spread,g.total,g.dome,{k:sorted(v) for k,v in g.out.items()})
n=sum(len(x['plays']) for x in d['drives']['previous']);t=time.time()
for k in range(1,n+1):
    g.feed(d,k)
print('steps',n,'sec/step',round((time.time()-t)/n,3),g.qb)
L=g.log;r=[x for x in L if x['kind'] not in('Field goal','Punt')];print('calls',len(L),'final',L[-1]['s'],'exact-ish',np.mean([x['hit'] for x in L]).round(3),'run/pass',np.mean([(x['xp']>.5)==isp(x['kind']) for x in r]).round(3))
ref=[p for p in json.load(open('replay/game.json'))['plays']];key=lambda p:(p['o'],p['q'],p['dn'],p['yd'],p['y'],p['t'].lstrip('0'));R={key(p):p for p in ref};M=[(R[key(x)],x) for x in L if key(x) in R];print('matched to nflverse',len(M),'of',len(ref));print('epa corr',np.corrcoef([a['e'] for a,_ in M],[b['e'] for _,b in M])[0,1].round(3),'same call grouping',np.mean([(2<=a['a']<=4)==isp(b['kind']) for a,b in M]).round(3),'pred prob corr',np.corrcoef([sum(a['p'][2:5]) for a,_ in M],[sum(b['p'][2:5]) for _,b in M])[0,1].round(3))
print([ (x['x'][:90]) for x in L if key(x) not in R][:6]);print('missing',[(key(p),p['x'][:80]) for p in ref if key(p) not in {key(x) for x in L}][:8])
