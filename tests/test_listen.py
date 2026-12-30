import sys,json;sys.path.insert(0,'app')
from listen import *
L=json.load(open('app/lineups.json'))['teams'];N=Names([dict(n=z['n'],team=t,u=z['u'],g=z['g']) for t in('NYG','DET') for z in L[t]])
T=[("Goff in the shotgun, Gibbs to his left.",dict(shotgun=1,under=0),[],[],None),("They go no huddle here, under center.",dict(no_huddle=1,shotgun=0,under=1),[],[],None),("Eight in the box for the Giants.",dict(box=8),[],[],None),
("Amon-Ra St. Brown is shaken up on the play.",{},['Amon-Ra St. Brown'],[],None),("Saint Brown is limping off.",{},['Amon-Ra St. Brown'],[],None),("Penei Sewell is not injured.",{},[],[],None),
("Andru Phillips is lined up across from Jameson Williams.",{},[],[('Jameson Williams','Andru Phillips')],None),("Phillips on St. Brown, man to man.",{},[],[('Amon-Ra St. Brown','Andru Phillips')],'man'),("LaPorta covered by Reese.",{},[],[('Sam LaPorta','Arvell Reese')],None),("La Porta matched up with Holland out there.",{},[],[('Sam LaPorta','Jevon Holland')],None),("And it's Colton Hood one on one with Jameson Williams.",{},[],[('Jameson Williams','Colton Hood')],None),
("Goff throws to Williams, tackled by Phillips.",{},[],[],None),("Pass broken up by Hood. Williams wanted a flag.",{},[],[],None),("They like the inside zone run from here.",{},[],[],None),("The Giants drop into zone coverage.",{},[],[],'zone'),("Looks like cover two.",{},[],[],'zone'),("Gibbs gets to the end zone.",{},[],[],None),("under the hood for the review, a new branch of the family",{},[],[],None),("Gibs in the backfield, he's hurt.",{},['Jahmyr Gibbs'],[],None)]
bad=0
for t,c,h,p,v in T:
    r=hear(t,N,'DET');g=(r[0],[n for _,n in r[1]],r[2],r[3])
    if g!=(c,h,p,v):bad+=1;print('MISS',t,g)
print(len(T)-bad,'of',len(T),'right')
