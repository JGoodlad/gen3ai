"""What the control gains over the extra steps an equal GPU hour buys (PREREG §2, §5.3): a rating curve per control run, fitted to the games its
own training ladder banked (snapshot against snapshot of one run, pool teams, 100 to 200 games a pair), and the lead at m over 0.54 x m.
python control_gain.py > control_gain.log"""
import json,math,numpy as np
M='/home/goodlad/dev/gen3ai/models/'
tot=[]
KN=[1,2,4,8,12,17,22,27,32,40,50,70,100,140,200,300]
P=((30,17),(40,22),(50,27),(100,54),(150,81),(200,108),(300,162))
for s in (5101,5102,5110):
    R=[json.loads(l) for l in open(M+f'rb_b1c_s{s}/snapshot_ladder/games.jsonl')]
    k=np.log2(np.array(KN)*1e6)
    B=lambda st:np.array([np.interp(np.log2(st),k,np.eye(len(k))[i]) for i in range(len(k))])
    X=np.array([B(r['a'])-B(r['b']) for r in R]);w=np.array([r['wins_a']+.5*r['draws'] for r in R]);n=np.array([r['games'] for r in R])
    c=np.zeros(len(k));lam=1e-6
    for _ in range(50):
        p=1/(1+np.exp(-X@c));H=(X*(n*p*(1-p))[:,None]).T@X+lam*np.eye(len(k));c=c+np.linalg.solve(H,X.T@(w-n*p)-lam*c)
    cov=np.linalg.inv(H);out=[]
    for hi,lo in P:
        d=B(hi*1e6)-B(lo*1e6);e=d@c;se=math.sqrt(d@cov@d);out.append(100/(1+math.exp(-e))-50)
    print(s,len(R),[round(float(x),2) for x in out],'se last',round(25*se,2)); tot.append(out)
print(P);print('mean',np.round(np.mean(tot,0),2))
