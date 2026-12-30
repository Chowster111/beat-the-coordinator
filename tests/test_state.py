import sys,json;sys.path.insert(0,'app')
from live import *
d=json.load(open('data/espn_401873155.json'));g=Game(Brain(),d,True);n=sum(len(x['plays']) for x in d['drives']['previous']);k=1
while not(g.now and g.now['o']=='DET' and g.now['dn']<4):g.feed(d,k);k+=1
j={(t,p['n']):p['j'] for t in g.id.values() for p in g.b.L[t]};st=g.pend[0];p0=g.now['xp']
L=dict(view='presnap',down=st['down'],distance=st['distance'],quarterback='shotgun',backs=1,box=6,pairs=[dict(receiver=j['DET','Amon-Ra St. Brown'],defender=j['NYG','Andru Phillips']),dict(receiver=99,defender=98)],coverage='man')
print(g.saw(L,g.last),g.eye,'| pass',round(p0,2),'->',round(g.now['xp'],2));v=g.view();assert v['guard']['Amon-Ra St. Brown']==['Andru Phillips','video'];assert len({x[0] for x in v['guard'].values()})==len(v['guard'])
g.say('Man coverage, eight in the box','typed');g.say('looks like zone coverage, six in the box');assert g.cov=='man' and g.cue['box']==8;print('typed entry kept')
g.take({},None,[('Amon-Ra St. Brown','Nic Jones')],'you');g.say('Phillips on St. Brown');assert g.view()['guard']['Amon-Ra St. Brown'][0]=='Nic Jones'
# frame ahead of the feed: held, then applied when the feed reaches that down and distance
kk=k
while True:
    nx=g.pend;g.feed(d,kk);kk+=1
    if g.pend and g.pend[1]=='DET' and g.pend[0]!=nx[0] and g.pend[0]['down']<4:break
goal=dict(down=g.pend[0]['down'],distance=g.pend[0]['distance']);g.done={};g.feed(d,k-1)
assert g.pend[0]['down']!=goal['down'] or g.pend[0]['distance']!=goal['distance'];g.saw(dict(L,**goal,pairs=[]),g.last);assert g.held and 'bf' not in g.cue;print(g.eye)
for q in range(k,kk):g.feed(d,q)
assert g.cue.get('bf')==1 and g.held is None;print('held frame applied',g.cue)
g.manual.add(('DET','Jameson Williams'));v=g.view();assert 'Jameson Williams' not in [z[0] for z in v['L']['DET']['wr']];assert all(len(v['L'][t][c])==m for t in v['L'] for c,m in dict(ol=5,qb=1,rb=1,te=1,wr=3,cb=3,s=2,dl=4,lb=2).items());b=g.b
bad=[(t,c) for t in b.L for o in[next(x for x in b.L if x!=t)] for c,m in dict(ol=5,qb=1,rb=1,te=1,wr=3,cb=3,s=2,dl=4,lb=2).items() if len(b.lineup(t,o,set())[c])!=m];print('teams with short lineups',bad)
