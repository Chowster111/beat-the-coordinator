#!/usr/bin/env python3
"""Beat the coordinator, live.

  python live.py                     lists today's games
  python live.py BAL                 follows that team's game
  python live.py --replay 401873155  replays a finished game (add --speed 2 for seconds per play)
  python live.py --get-speech        downloads the speech model once (about 480 MB) so it can listen

Then open http://localhost:8765. Runs only on this computer."""
import argparse,json,math,os,pickle,re,threading,time,urllib.request
from datetime import datetime,timedelta
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import numpy as np,lightgbm as lgb
import listen
from listen import nk,hear,Names
H=os.path.dirname(os.path.abspath(__file__));API='https://site.api.espn.com/apis/site/v2/sports/football/nfl/'
CALLS=['Inside run','Outside run','Screen','Play-action pass','Dropback pass','Field goal','Punt']
AB={'WSH':'WAS','LAR':'LA','JAC':'JAX'}
fix=lambda a:AB.get(a,a)
def get(u):
    with urllib.request.urlopen(urllib.request.Request(API+u,headers={'User-Agent':'Mozilla/5.0'}),timeout=15) as r:return json.load(r)

class Brain:
    def __init__(s):
        m=pickle.load(open(os.path.join(H,'models.pkl'),'rb'));s.m=m;s.pred=lgb.Booster(model_str=m['pred']);s.epm=lgb.Booster(model_str=m['ep']);s.T=json.load(open(os.path.join(H,'teams.json')));l=json.load(open(os.path.join(H,'lineups.json')));s.L=l['teams'];s.routes=l['routes']
        z=np.load(os.path.join(H,'pool.npz'));a=z['ai'];s.pool={i:(np.c_[z['down'],np.log(z['ydstogo'].clip(1,25)),z['yardline_100']][a==i].astype(float),np.c_[z['gain'],z['air'],z['side'],z['r']][a==i].astype(int)) for i in range(5)};s.rng=np.random.default_rng()
    def ep(s,dn,yd,y,half):return float(s.epm.predict(np.array([[dn,yd,y,half]],float))[0])
    def value(s,f):
        z=[float(f[c]) for c in s.m['SIT']+s.m['STR']];ly=math.log(min(max(f['ydstogo'],1),25));z.append(ly);dn=f['down'];y=f['yardline_100'];yd=f['ydstogo']
        for d in(1,2,3,4):z+=[float(dn==d),ly*(dn==d)]
        z+=[float(y<=20),float(y<=4),(y/50)**2,float(yd<=2),float(yd<=2 and dn>=3)];z=np.array(z)
        return [float(((z-np.array(a))/np.array(b))@np.array(c)+i) for a,b,c,i in s.m['ridge']]
    def sim(s,a,dn,yd,y,k=300,n=36):
        X,V=s.pool[a];q=np.abs(X[:,0]-dn)*np.where((dn<3)&(X[:,0]<3),.5,1.2)+np.abs(X[:,1]-np.log(max(1,min(yd,25))))*1.1+np.abs(X[:,2]-y)/np.where(y<=20,8,35)
        V=V[np.argpartition(q,k)[:k]].copy();V[:,0]=np.minimum(V[:,0],y);ok=~np.isin(V[:,3],[2,6]);pc=lambda m:round(100*float(m.mean()))
        return dict(m=round(float(np.where(ok,V[:,0],0).mean()),1),f=pc((V[:,0]>=yd)&ok),t=pc((V[:,0]>=y)&ok),x=pc(~ok),s=V[s.rng.permutation(k)[:n]].reshape(-1).tolist())
    def lineup(s,t,opp,gone,need=()):
        """Likely 11 on each side by recent snaps, minus anyone out, always keeping players just named on the broadcast."""
        q=sorted((z for z in s.L[t] if nk(z['n']) not in gone),key=lambda z:(z['n'] not in need,-z['u']));use=set()
        def x(z):return dict(r=z['r'],b=z['b'],e=z['e'].get(opp,0)) if 'r' in z else z.get('c')
        def take(f,n):
            o=[z for z in q if f(z) and z['n'] not in use][:n];use.update(z['n'] for z in o);return [[z['n'],z['j'],z['p'],z['u'],x(z)] for z in o]
        g=lambda *k:lambda z:z['g'] in k;p=lambda *k:lambda z:z['p'] in k
        o=dict(ol=take(g('ol'),5),qb=take(g('qb'),1),rb=take(g('rb'),1),te=take(p('TE'),1),wr=take(p('WR'),3));o['te2']=[]
        o['cb']=take(p('CB','DB'),3);o['s']=take(p('S','FS','SS','SAF'),2);o['dl']=take(g('dl'),4);o['lb']=take(g('lb'),2)
        for k,n,f in(('dl',4,g('lb')),('cb',3,g('db')),('s',2,g('db')),('lb',2,g('db','dl')),('wr',3,g('rec')),('te',1,g('rec','ol')),('rb',1,g('rec'))):
            if len(o[k])<n:o[k]+=take(f,n-len(o[k]))
        for k in('wr','te','rb'):
            for z in o[k]:z[4]=z[4] if z[4] and 'r' in z[4] else dict(r=[1/13]*13,b=0,e=0)
        for k in('cb','s','lb'):
            for z in o[k]:z[4]=z[4] if z[4] and 'n' in z[4] else dict(e=0,a=None,n=0)
        return o
    def call(s,f,cue):
        x=[float(f[c]) for c in s.m['F']]+[cue.get(c,np.nan) for c in s.m['VIS']];p=s.pred.predict(np.array([x],float))[0];v=s.value(f)
        d4=f['down']==4;late=f['half_seconds_remaining']<45;ok=[True]*5+[(d4 or late) and f['yardline_100']<=45,d4 and f['yardline_100']>=33]
        ok=[bool(o and q>=.04) for o,q in zip(ok,p)];op=max((i for i in range(7) if ok[i]),key=lambda i:v[i]);return p,v,ok,op

def kind(p):
    """Best reading of the call from ESPN's text. Play-action isn't marked, so passes stay grouped."""
    ty=p.get('type',{}).get('text','');x=p.get('text','')
    if 'Field Goal' in ty:return 'Field goal'
    if 'Punt' in ty or re.search(r'\bpunts\b',x):return 'Punt'
    if re.search(r'kneels|spiked|TWO-POINT|kicks \d+ yards|extra point',x) and not re.search(r'\bpass\b.*\byards?\b',x):return None
    if re.search(r'\bNo Play\b',x,re.I) or ty=='Penalty':return None
    if re.search(r'\bpass(es)?\b|\bsacked\b|\bscrambles\b',x):return 'Pass'
    if re.search(r'\b(left|right) (end|tackle)\b',x):return 'Outside run'
    if re.search(r'\b(up the middle|(left|right) guard)\b',x) or ty in('Rush','Rushing Touchdown'):return 'Inside run'
    return None
isp=lambda k:k=='Pass'

LAB=dict(shotgun=lambda v:'Shotgun' if v else '',under=lambda v:'Under center' if v else '',no_huddle=lambda v:'No huddle' if v else '',mot=lambda v:'Motion' if v else '',box=lambda v:f'{int(v)} in the box',bf=lambda v:'Empty backfield' if v==0 else f'{int(v)} back'+('s' if v>1 else ''))
class Game:
    def __init__(s,brain,data,replay=False):
        s.b=brain;s.lock=threading.RLock();c=data['header']['competitions'][0]['competitors'];s.id={x['team']['id']:fix(x['team']['abbreviation']) for x in c};s.home=next(fix(x['team']['abbreviation']) for x in c if x['homeAway']=='home');s.away=next(t for t in s.id.values() if t!=s.home)
        o=(data.get('pickcenter') or [{}])[0];s.spread=-float(o.get('spread') or 0);s.total=float(o.get('overUnder') or 44.5)
        v=data.get('gameInfo',{});w=v.get('weather') or {};s.dome=int(bool(v.get('venue',{}).get('indoor')) or not w);s.wind=0 if s.dome else float(w.get('gust') or 0)*.6
        s.out={t:{q[0] for q in brain.T['players'][t]['line'] if q[3]} for t in s.id.values()};s.manual=set();s.maybe=[];s.heard=[];s.cue={};s.log=[];s.done={};s.qb={};s.now=None
        s.src={};s.cov=None;s.pairs={t:{} for t in s.id.values()};s.held=None;s.simc={};s.eye='';s.cost=0.;s.replay=replay
        s.names=Names([dict(n=z['n'],team=t,u=z['u'],g=z['g']) for t in s.id.values() for z in brain.L[t]])
        if not replay:s.injuries(data)   # ESPN's injury list is today's, so it would be wrong for an old game
    def injuries(s,data):
        bad={}
        for g in data.get('injuries') or []:
            t=fix(g['team']['abbreviation'])
            for q in g.get('injuries',[]):
                if re.search(r'\bout\b|doubtful|reserve',str(q.get('status','')),re.I):bad.setdefault(t,set()).add(nk(q['athlete']['displayName']))
        for t in s.id.values():
            for q in s.b.T['players'][t]['line']+[[r[0]] for r in s.b.T['players'][t]['rec']+s.b.T['players'][t]['run']]+[[z['n']] for z in s.b.L[t]]:
                if nk(q[0]) in bad.get(t,()):s.out[t].add(q[0])
    def gone(s,t):return s.out[t]|{n for a,n in s.manual if a==t}
    def situ(s,off,st,qtr,clock,scores,to):
        de=s.away if off==s.home else s.home;T=s.b.T['teams'];m,sec=(clock.split(':')+['0'])[:2];left=int(m or 0)*60+float(sec);half=left+(900 if qtr in(1,3) else 0);game=left+max(0,4-qtr)*900 if qtr<=4 else left
        P=s.b.T['players'];miss=lambda t,g:sum(q[2] for q in P[t]['line'] if q[1]==g and q[0] in s.gone(t))
        mine=[p for p in s.log if p['o']==off];sc=[p for p in mine if p['kind'] not in('Field goal','Punt')];pa=[p for p in sc if isp(p['kind'])];ru=[p for p in sc if not isp(p['kind'])];last=mine[-1] if mine else None
        d=st['down'];y=st['yardsToEndzone'];yd=st['distance'];qb=s.qb.get(off)
        f=dict(down=d,ydstogo=yd,yardline_100=y,goal_to_go=int(yd>=y),game_seconds_remaining=game,half_seconds_remaining=half,score_differential=scores[off]-scores[de],posteam_timeouts_remaining=to[off],defteam_timeouts_remaining=to[de],half=1 if qtr<=2 else 2,spread=s.spread if off==s.home else -s.spread,total_line=s.total,home=int(off==s.home),dome=s.dome,wind=s.wind,
          off_poe=T[off]['off_poe'],def_poe=T[de]['def_poe'],off_deep=T[off]['off_deep'],off_short=T[off]['off_short'],off_ins=T[off]['off_ins'],def_deep=T[de]['def_deep'],off_pass=T[off]['off_pass'],def_pass=T[de]['def_pass'],off_run=T[off]['off_run'],def_run=T[de]['def_run'],qb_epa=s.b.T['qb'].get(qb,s.b.T['qb_new']) if qb else T[off]['off_pass'],
          g_poe=sum(isp(p['kind'])-p['xp'] for p in sc)/(len(sc)+12),g_pass=sum(p['e'] for p in pa)/(len(pa)+12),g_run=sum(p['e'] for p in ru)/(len(ru)+12),prev_pass=float(isp(last['kind'])) if last else .5,prev2=float(isp(mine[-2]['kind'])) if len(mine)>1 else .5,prev_epa=max(-4,min(4,last['e'])) if last else 0.,
          miss_ol=miss(off,'ol'),miss_rec=miss(off,'rec'),miss_rb=miss(off,'rb'),miss_dl=miss(de,'dl'),miss_lb=miss(de,'lb'),miss_db=miss(de,'db'))
        return f,de
    def predict(s,st,off,qtr,clock,scores,to,cue):
        f,de=s.situ(off,st,qtr,clock,scores,to);p,v,ok,op=s.b.call(f,cue);sc=sum(p[:5])
        return dict(o=off,d=de,q=qtr,t=clock,dn=st['down'],yd=st['distance'],y=st['yardsToEndzone'],s=[scores[off],scores[de]],p=[round(100*float(x),1) for x in p],v=[round(x,2) for x in v],k=[int(x) for x in ok],pr=int(np.argmax(p)),op=op,xp=float(sum(p[2:5])/sc) if sc else .5,late=int(f['game_seconds_remaining']<300),f=f)
    def feed(s,data,upto=None):
        """Re-reads the whole feed each time, because ESPN edits plays after the fact."""
        with s.lock:
            dr=data.get('drives') or {};D=list(dr.get('previous') or []);cu=dr.get('current')
            if cu and cu.get('id') not in {x.get('id') for x in D}:D.append(cu)
            pl=[p for x in D for p in x.get('plays',[])]
            seen=set();pl=[p for p in pl if not(p['id'] in seen or seen.add(p['id']))]
            if upto is not None:pl=pl[:upto]
            n0=len(s.log);s.log=[];to={s.home:3,s.away:3};half=1;scores={s.home:0,s.away:0};nxt=None
            for p in pl:
                q=p['period']['number'];h=1 if q<=2 else 2 if q<=4 else 3
                if h!=half:to={s.home:3 if h==2 else 2,s.away:3 if h==2 else 2};half=h
                m=re.search(r'Timeout #(\d) by (\w+)',p.get('text',''))
                if m and fix(m[2]) in to:to[fix(m[2])]=max(0,(3 if h<3 else 2)-int(m[1]))
                st=p.get('start') or {};off=s.id.get(str((st.get('team') or {}).get('id')));k=kind(p)
                if k and off and st.get('down') in(1,2,3,4) and st.get('yardsToEndzone'):
                    q1=re.search(r'([A-Z][\w\'.-]*\.[A-Z][\w\'-]+(?: [A-Z][a-z]+)?) (?:pass|sacked|scrambles)',p['text'])
                    if q1 and off not in s.qb:
                        l=q1[1].split('.');c=[n for n in s.b.T['qb'] if n[0]==l[0][0] and n.split()[-1].lower()==l[-1].split()[-1].lower()];
                        if c:s.qb[off]=c[0]
                    old=s.done.get(p['id']);clock=p['clock']['displayValue']
                    if old and old['key']==(st['down'],st['distance'],st['yardsToEndzone'],off):r=dict(old)
                    else:
                        r=s.predict(st,off,q,clock,scores,to,s.cue if nxt is None or p is pl[-1] else {});r['key']=(st['down'],st['distance'],st['yardsToEndzone'],off)
                    en=p.get('end') or {};e0=s.b.ep(st['down'],st['distance'],st['yardsToEndzone'],r['f']['half_seconds_remaining']);pts=(p['homeScore']-scores[s.home])-(p['awayScore']-scores[s.away]);pts*=1 if off==s.home else -1
                    if pts:e1=pts+(-.9 if pts>0 else .9)+(1 if pts==6 else -1 if pts==-6 else 0)
                    elif en.get('down') in(1,2,3,4) and en.get('yardsToEndzone'):e1=s.b.ep(en['down'],en['distance'],en['yardsToEndzone'],r['f']['half_seconds_remaining'])*(1 if s.id.get(str((en.get('team') or {}).get('id')))==off else -1)
                    else:e1=e0
                    r.update(kind=k,e=round(e1-e0,2),x=p['text']);w=re.search(r'(?:to|for|intended for) ([A-Z][\w\'-]*\.(?:St\. )?[A-Z][\w\'-]+)',p['text']) if k=='Pass' else re.search(r'([A-Z][\w\'-]*\.(?:St\. )?[A-Z][\w\'-]+)',p['text']);r['w']=w[1] if w else ''
                    r['hit']=CALLS[r['pr']]==k or (k=='Pass' and 2<=r['pr']<=4);s.done[p['id']]=r;s.log.append(r)
                scores={s.home:p['homeScore'],s.away:p['awayScore']}
                en=p.get('end') or {};off2=s.id.get(str((en.get('team') or {}).get('id')))
                nxt=(en,off2,q,p['clock']['displayValue'],dict(scores),dict(to)) if en.get('down') in(1,2,3,4) and off2 and en.get('yardsToEndzone') else None
            s.pend=nxt;key=(len(pl),pl[-1]['id'] if pl else 0)
            if key!=getattr(s,'last',None):
                s.cue={};s.src={};s.cov=None;s.last=key
                h=s.held
                if h and nxt and time.time()-h['at']<75 and nxt[1]==h['off'] and s.same(h,nxt[0]):s.take(h['cue'],h['cov'],[],'video');s.held=None
            s.ask()
    def ask(s):
        with s.lock:
            n=getattr(s,'pend',None);s.now=s.predict(n[0],n[1],n[2],n[3],n[4],n[5],s.cue) if n else None
    def same(s,k,st):return (k.get('down') is None or k['down']==st['down']) and (k.get('distance') is None or k['distance']==st['distance'])
    def off(s):n=getattr(s,'pend',None);return n[1] if n else None
    def take(s,cue,cov,pairs,src):
        o=s.off();mine=('you','typed')   # what you enter beats the commentary and the picture
        if src not in mine:cue={k:v for k,v in cue.items() if s.src.get(k) not in mine};cov=None if s.src.get('cov') in mine else cov;pairs=[(r,d) for r,d in pairs if o and s.pairs[o].get(r,('',''))[1] not in mine and not any(b==d and w in mine for b,w in s.pairs[o].values())]
        s.cue.update(cue);s.src.update({k:src for k in cue})
        if cov:s.cov=cov;s.src['cov']=src
        for r,d in pairs:
            if o:s.pairs[o]={a:b for a,b in s.pairs[o].items() if b[0]!=d};s.pairs[o][r]=(d,src)
        if cue:s.ask()
    def say(s,text,src='sound'):
        with s.lock:
            c,hurt,pairs,cov=hear(text,s.names,s.off());s.take(c,cov,pairs,src)
            for k in hurt:
                if k not in s.maybe and nk(k[1]) not in s.gone_k(k[0]):s.maybe.append(k)
            got=[LAB[k](v) for k,v in c.items() if k in LAB and LAB[k](v)]+([cov.capitalize()+' coverage'] if cov else [])+[f'{d} on {r}' for r,d in pairs]+[f'{n} may be hurt' for _,n in hurt]
            s.heard=(s.heard+[[text,got]])[-8:];return got
    def saw(s,k,at):
        """k: one frame's reading. at: the feed position when the frame was taken."""
        import eyes
        with s.lock:
            o=s.off()
            if k['view']!='presnap' or not o:s.eye='Last frame was not a pre-snap view';return []
            de=s.away if o==s.home else s.home;c,P,cov,drop=eyes.sort_out(k,s.b.L[o],s.b.L[de])
            if s.last==at and s.same(k,s.pend[0]):s.take(c,cov,P,'video');s.eye='Formation read'
            else:
                s.take({},None,P,'video');s.held=dict(k,cue=c,cov=cov,off=o,at=time.time());s.eye='Formation read, waiting for the play feed to catch up'
            got=[LAB[a](v) for a,v in c.items() if a in LAB and LAB[a](v)]+([cov.capitalize()+' coverage'] if cov else [])+[f'{d} on {r}' for r,d in P]
            s.heard=(s.heard+[['Frame read'+(f', {drop} jersey pair{"s" if drop>1 else ""} not matched' if drop else ''),got]])[-8:];return got
    def gone_k(s,t):return {nk(n) for n in s.gone(t)}
    def guards(s,o,L,de):
        """Assumed alignment, overridden by whatever was heard, seen or set by hand."""
        el=[z[0] for k in('wr','te','rb') for z in L[o][k]];D=[z[0] for k in('cb','lb','s') for z in L[de][k]];g=dict(zip(el,D))
        for r,(d,_) in s.pairs[o].items():
            if r in g and d in D:
                x=next((a for a,b in g.items() if b==d),None)
                if x:g[x]=g[r]
                g[r]=d
        return {r:[d,s.pairs[o][r][1] if s.pairs[o].get(r,('',))[0]==d else 'assumed'] for r,d in g.items()}
    def view(s):
        with s.lock:
            strip=lambda r:r and {k:v for k,v in r.items() if k not in('f','key')};P={}
            for t in s.id.values():
                g=s.gone(t);q=s.b.T['players'][t]
                def tab(rows):
                    tot=sum(r[2] for r in rows if r[0] not in g and r[5]) or 1;return [[r[1],None if r[0] in g or not r[5] else round(100*r[2]/tot),r[3],r[4]] for r in rows]
                P[t]=dict(rec=tab(q['rec'])[:7],run=tab(q['run'])[:4],out=[[r[0],r[1]] for r in q['line'] if r[0] in g],qb=s.qb.get(t))
            n=s.now;L={};g={};sim={}
            for t in s.id.values():
                o=s.away if t==s.home else s.home;L[t]=s.b.lineup(t,o,s.gone_k(t),{n_ for r,(d,_) in s.pairs[t].items() for n_ in [r]}|{d for d,_ in s.pairs[o].values()})
            if n:
                g=s.guards(n['o'],L,n['d']);k=(n['dn'],n['yd'],n['y'],tuple(n['k']))
                if k not in s.simc:s.simc={k:{i:s.b.sim(i,n['dn'],n['yd'],n['y']) for i in range(5) if n['k'][i]}}
                sim=s.simc[k]
            return dict(L=L,guard=g,cov=s.cov,src=s.src,sim=sim,routes=s.b.routes,eye=s.eye,cost=round(s.cost,2),delay=getattr(s,'delay',0),speech=listen.have(),ear=getattr(s,'ear',''),replay=s.replay,calls=CALLS,home=s.home,away=s.away,now=strip(s.now),log=[strip(r) for r in s.log],P=P,cue=s.cue,heard=s.heard,maybe=[list(x) for x in s.maybe],err=getattr(s,'err',''),at=getattr(s,'at',''))
def find(team):
    d=datetime.now();ev=[]
    for k in(-1,0,1):ev+=get('scoreboard?dates='+(d+timedelta(k)).strftime('%Y%m%d'))['events']
    if not team:
        for e in ev:print(e['shortName'],e['date'],e['status']['type']['description'],e['id'])
        return
    c=[e for e in ev if any(fix(x['team']['abbreviation'])==fix(team.upper()) for x in e['competitions'][0]['competitors'])]
    c.sort(key=lambda e:e['status']['type']['state']!='in');c=[e for e in c if e['status']['type']['state']!='post'] or c
    return c and c[0]['id']
def main():
    a=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter);a.add_argument('team',nargs='?');a.add_argument('--replay');a.add_argument('--speed',type=float,default=6);a.add_argument('--port',type=int,default=8765);a.add_argument('--get-speech',action='store_true');a=a.parse_args()
    if a.get_speech:return listen.fetch()
    gid=a.replay or find(a.team)
    if not gid:return
    g=Game(Brain(),get('summary?event='+gid),bool(a.replay));ear=[None];eye=[None];busy=threading.Lock()
    def loop():
        n=1;data=None;Q=[]
        while True:
            try:
                if data is None or not a.replay:data=get('summary?event='+gid)
                Q.append((time.time(),data));d=max(0,min(120,getattr(g,'delay',0)))
                while len(Q)>1 and Q[1][0]<=time.time()-d:Q.pop(0)
                if a.replay:Q=Q[-1:]
                if a.replay or Q[0][0]<=time.time()-d:
                    if not a.replay:g.injuries(Q[0][1])
                    g.feed(Q[0][1],n if a.replay else None)
                g.err='';g.at=datetime.now().strftime('%H:%M:%S');n+=1
            except Exception as e:g.err=f'Feed problem: {type(e).__name__}: {e}'
            time.sleep(a.speed if a.replay else 5)
    threading.Thread(target=loop,daemon=True).start()
    def look(jpg):
        try:
            import eyes
            if eye[0] is None:eye[0]=eyes.Eye()
            with g.lock:o=g.off();at=g.last
            if not o:g.eye='No situation to match yet';return
            g.eye='Reading a frame';k,m=eye[0].look(jpg,o,g.away if o==g.home else g.home);g.cost=eye[0].cost
            if k:g.saw(k,at)
            else:g.eye=m
        except ImportError:g.eye='Run "pip install anthropic" to read frames'
        except Exception as e:g.eye=f'Could not read that frame: {type(e).__name__}'
        finally:busy.release()
    class Q(BaseHTTPRequestHandler):
        def log_message(s,*x):pass
        def out(s,b,t='application/json'):s.send_response(200);s.send_header('Content-Type',t);s.send_header('Cache-Control','no-store');s.send_header('Content-Length',str(len(b)));s.end_headers();s.wfile.write(b)
        def mine(s):return s.headers.get('Host','').split(':')[0] in('localhost','127.0.0.1')
        def do_GET(s):
            if not s.mine():return s.send_error(403)
            if s.path=='/state':return s.out(json.dumps(g.view()).encode())
            f={'/':('index.html','text/html; charset=utf-8'),'/field.js':('field.js','text/javascript'),'/three.min.js':('three.min.js','text/javascript')}.get(s.path)
            if not f:return s.send_error(404)
            with open(os.path.join(H,f[0]),'rb') as h:s.out(h.read(),f[1])
        def do_POST(s):
            # these content types can't be sent here by another website without permission
            ty=s.headers.get('Content-Type','');n=int(s.headers.get('Content-Length',0))
            if not s.mine():return s.send_error(403)
            if ty not in('application/json','application/octet-stream'):return s.send_error(415)
            if n>4_000_000:return s.send_error(413)
            b=s.rfile.read(n)
            if s.path=='/audio':
                if ear[0] is None:
                    if not listen.have():g.ear='Run "python live.py --get-speech" once to turn on listening';return s.out(b'{}')
                    g.ear='Loading the speech model';ear[0]=False
                    try:ear[0]=listen.Ear(lambda t:g.say(t));g.ear='Listening'
                    except ImportError:ear[0]=None;g.ear='Run "pip install sherpa-onnx" to turn on listening'
                if ear[0]:ear[0].add(b);g.ear=ear[0].err or 'Listening'
                return s.out(b'{}')
            if s.path=='/frame':
                if b[:2]!=b'\xff\xd8':return s.send_error(415)
                ok=busy.acquire(blocking=False)
                if ok:threading.Thread(target=look,args=(b,),daemon=True).start()
                return s.out(json.dumps(dict(ok=ok)).encode())
            d=json.loads(b)
            with g.lock:
                if s.path=='/say':return s.out(json.dumps(g.say(str(d['text'])[:2000],'typed')).encode())
                if s.path=='/cue':
                    for k,v in d.items():
                        if k in g.b.m['VIS']:
                            if v is None:g.cue.pop(k,None);g.src.pop(k,None)
                            else:g.cue[k]=float(v);g.src[k]='you'
                    g.ask()
                elif s.path=='/cov':g.cov=d.get('v') if d.get('v') in('man','zone') else None;g.src['cov']='you'
                elif s.path=='/guard':g.take({},None,[(str(d['r']),str(d['d']))],'you')
                elif s.path=='/delay':g.delay=float(d['s'])
                elif s.path=='/player':
                    k=(d['team'],d['name']);g.maybe=[x for x in g.maybe if x!=k]
                    if d.get('out'):g.manual.add(k)
                    else:g.manual.discard(k)
                    g.ask()
                else:return s.send_error(404)
            s.out(b'{}')
    print(f'{g.away} at {g.home}: open http://localhost:{a.port}');ThreadingHTTPServer(('127.0.0.1',a.port),Q).serve_forever()
if __name__=='__main__':main()
