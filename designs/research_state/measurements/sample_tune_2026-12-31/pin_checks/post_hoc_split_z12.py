import json,glob,os,collections,hashlib,random
d=json.load(open('data/teams/sample/teams.json'))
h=lambda s:hashlib.sha1(s.strip().encode()).hexdigest()[:10]
g={}
for i,t in enumerate(d): g[h(open('data/'+t['file'],encoding='utf-8').read())+'.txt']=(i<32,t['name'])
for i,t in enumerate(d): g[os.path.basename(t['file'])]=(i<32,t['name'])
R=collections.defaultdict(lambda:collections.defaultdict(lambda:[0,0]));miss=set()
for f in glob.glob(os.path.expanduser('~/gen3ai_archive/z12_kakuna_2026-12-19/state/anchor/kakuna/*/cells/*home72*/games.jsonl')):
    arm=f.split('/kakuna/')[1].split('/')[0]
    for l in open(f):
        r=json.loads(l)
        if r['our_team'] not in g: miss.add(r['our_team']);continue
        a=R['finals' if arm!='pstar' else 'pstar'][r['our_team']]
        a[0]+=1; a[1]+=(1 if r['won'] else .5 if r['result'] in('tie','draw') else 0)
print('mapped',len(g),'missing',len(miss))
random.seed(1); m=lambda X:sum(x[1] for x in X)/sum(x[0] for x in X)
for arm,T in R.items():
    S=[T[k] for k in T if g[k][0]]; P=[T[k] for k in T if not g[k][0]]
    b=sorted(m(random.choices(S,k=len(S)))-m(random.choices(P,k=len(P))) for _ in range(4000)); bs=sorted(m(random.choices(S,k=len(S))) for _ in range(4000))
    print(arm,'smogon',len(S),sum(x[0] for x in S),round(m(S),4),[round(bs[100],3),round(bs[3899],3)],'promoted',len(P),sum(x[0] for x in P),round(m(P),4),'diff',round(m(S)-m(P),4),[round(b[100],4),round(b[3899],4)])
    if arm=='finals':
        for k in sorted((k for k in T if g[k][0]),key=lambda k:T[k][1]/T[k][0]): print('  %.2f n=%d %s'%(T[k][1]/T[k][0],T[k][0],g[k][1]))
