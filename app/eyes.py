"""Reads one broadcast frame before the snap with Claude. Needs your own Claude API sign-in; each frame is billed to it."""
import base64
from typing import List,Literal,Optional
MODEL='claude-opus-5-6'
PROMPT='''This is one frame of an NFL broadcast. {off} is on offense and {de} is on defense.
Report only what you can see. Use null for any jersey number you cannot read with confidence: do not guess from who usually plays.

- view: "presnap" only if both teams are lined up before a snap in a normal game camera angle. Otherwise "other", and leave the rest null or empty.
- down and distance: from the on-screen score graphic, else null. For goal to go, distance is null.
- quarterback: shotgun, pistol, under_center or unclear.
- backs: running backs behind or beside the quarterback.
- box: defenders within about five yards of the line and between the tackles or just outside them.
- pairs: for each wide receiver, tight end or back lined up as a receiver, his jersey number and the jersey number of the defender lined up across from him. Skip a pair unless you can read both.
- coverage: man or zone only if the alignment shows it clearly, for example corners pressed and facing their receivers, or a defender following motion. Otherwise unclear.'''
class Eye:
    def __init__(s):
        import anthropic
        from pydantic import BaseModel
        class Pair(BaseModel):
            receiver:int
            defender:int
        class Look(BaseModel):
            view:Literal['presnap','other']
            down:Optional[int]
            distance:Optional[int]
            quarterback:Literal['shotgun','pistol','under_center','unclear']
            backs:Optional[int]
            box:Optional[int]
            pairs:List[Pair]
            coverage:Literal['man','zone','unclear']
        s.a=anthropic;s.c=anthropic.Anthropic(timeout=30,max_retries=1);s.Look=Look;s.cost=0.;s.n=0
    def look(s,jpg,off,de):
        """-> (dict or None, message)"""
        try:
            r=s.c.beta.messages.parse(model=MODEL,max_tokens=16000,betas=['server-side-fallback-2026-07-01'],fallbacks='default',output_config={'effort':'low'},output_format=s.Look,
                messages=[{'role':'user','content':[{'type':'image','source':{'type':'base64','media_type':'image/jpeg','data':base64.standard_b64encode(jpg).decode()}},{'type':'text','text':PROMPT.format(off=off,de=de)}]}])
        except s.a.AuthenticationError:return None,'Claude API sign-in was refused'
        except s.a.APIStatusError as e:return None,f'Claude API error {e.status_code}'
        except s.a.APIConnectionError:return None,'Could not reach the Claude API'
        except s.a.AnthropicError as e:return None,f'Claude API problem: {e}'
        except (ValueError,TypeError) as e:return None,('No Claude API sign-in found' if 'auth' in str(e).lower() else 'The frame reading came back incomplete')
        s.n+=1;s.cost+=(r.usage.input_tokens*4+r.usage.output_tokens*20)/1e6
        if r.stop_reason!='end_turn' or r.parsed_output is None:return None,f'No reading for that frame ({r.stop_reason})'
        return r.parsed_output.model_dump(),''
def sort_out(k,off_players,def_players):
    """Jersey numbers to names. Numbers that fit nobody eligible are dropped rather than guessed."""
    O={p['j']:p for p in off_players if p['g'] in('rec','rb')};D={p['j']:p for p in def_players if p['g'] in('db','lb')}
    c={}
    if k['quarterback']!='unclear':c.update(shotgun=int(k['quarterback']!='under_center'),under=int(k['quarterback']=='under_center'))
    if k['backs'] is not None and 0<=k['backs']<=3:c['bf']=k['backs']
    if k['box'] is not None and 3<=k['box']<=11:c['box']=k['box']
    P=[];used=set();drop=0
    for q in k['pairs']:
        r,d=O.get(q['receiver']),D.get(q['defender'])
        if r and d and r['n'] not in used and d['n'] not in used:P.append((r['n'],d['n']));used|={r['n'],d['n']}
        else:drop+=1
    return c,P,k['coverage'] if k['coverage']!='unclear' else None,drop
