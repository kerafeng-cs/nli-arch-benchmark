import json, math, itertools, numpy as np
R='/mnt/user-data/uploads/deberta_mnli/runs'
M=['bert','deberta','fnet','moebert']
def load(m,t,f):
    return [json.loads(l) for l in open(f'{R}/{m}/{t}/seed11/predictions/{f}')]
sets={'MNLI-m':('mnli','test_m.jsonl'),'MNLI-mm':('mnli','test_mm.jsonl'),'QNLI':('qnli','test.jsonl'),'RTE':('rte','test.jsonl')}
rng=np.random.default_rng(0)
def binom_two_sided(b,c):
    n=b+c; k=min(b,c)
    if n==0: return 1.0
    p=sum(math.comb(n,i) for i in range(k+1))/2**n*2
    return min(1.0,p)
out={}
for name,(t,f) in sets.items():
    P={m:load(m,t,f) for m in M}
    idx=[x['idx'] for x in P['bert']]
    for m in M: assert [x['idx'] for x in P[m]]==idx
    y=np.array([x['label'] for x in P['bert']])
    C={m:np.array([x['pred'] for x in P[m]])==y for m in M}
    n=len(y); B=10000
    ii=rng.integers(0,n,(B,n))
    acc={}
    for m in M:
        bs=C[m][ii].mean(1)*100
        acc[m]=dict(acc=round(C[m].mean()*100,2),lo=round(np.percentile(bs,2.5),2),hi=round(np.percentile(bs,97.5),2))
    pairs=[]
    for a,b in itertools.combinations(M,2):
        b01=int((C[a]&~C[b]).sum()); b10=int((~C[a]&C[b]).sum())
        d=(C[a].mean()-C[b].mean())*100
        bsd=(C[a][ii].mean(1)-C[b][ii].mean(1))*100
        pairs.append(dict(a=a,b=b,diff=round(d,2),lo=round(np.percentile(bsd,2.5),2),hi=round(np.percentile(bsd,97.5),2),a_only=b01,b_only=b10,p=binom_two_sided(b01,b10)))
    # Holm
    order=sorted(range(len(pairs)),key=lambda i:pairs[i]['p']); k=len(pairs); prev=0
    for r,i in enumerate(order):
        adj=min(1.0,max(prev,pairs[i]['p']*(k-r))); pairs[i]['p_holm']=adj; prev=adj
    out[name]=dict(n=n,acc=acc,pairs=pairs)
    print('\n==',name,'n=',n)
    for m in M: print(f"  {m:8s} {acc[m]['acc']:6.2f}  CI95 [{acc[m]['lo']:.2f}, {acc[m]['hi']:.2f}]")
    for p in pairs: print(f"  {p['a']:8s} vs {p['b']:8s} diff {p['diff']:+6.2f} [{p['lo']:+.2f},{p['hi']:+.2f}]  {p['a']} đúng riêng {p['a_only']:4d} / {p['b']} đúng riêng {p['b_only']:4d}  p={p['p']:.2e} holm={p['p_holm']:.2e}")
# MNLI-mm analysis
lab=['entailment','neutral','contradiction']
mm={}
P={m:load('mnli','mnli',None) if False else [json.loads(l) for l in open(f'{R}/{m}/mnli/seed11/predictions/test_mm.jsonl')] for m in M}
Pm={m:[json.loads(l) for l in open(f'{R}/{m}/mnli/seed11/predictions/test_m.jsonl')] for m in M}
y=np.array([x['label'] for x in P['bert']])
for m in M:
    pr=np.array([x['pred'] for x in P[m]])
    cm=[[int(((y==g)&(pr==q)).sum()) for q in range(3)] for g in range(3)]
    per={lab[g]:round(((pr==g)&(y==g)).sum()/(y==g).sum()*100,2) for g in range(3)}
    ym=np.array([x['label'] for x in Pm[m]]); pm=np.array([x['pred'] for x in Pm[m]])
    perm={lab[g]:round(((pm==g)&(ym==g)).sum()/(ym==g).sum()*100,2) for g in range(3)}
    mm[m]=dict(cm=cm,per_label=per,per_label_m=perm)
    print(m,'mm confusion',cm,'per label mm',per,'m',perm)
agree={}
for a,b in itertools.combinations(M,2):
    agree[f'{a}-{b}']=round(np.mean([x['pred']==z['pred'] for x,z in zip(P[a],P[b])])*100,2)
print('agree mm',agree)
Cc=np.array([[x['pred']==x['label'] for x in P[m]] for m in M])
print('mm all right',int(Cc.all(0).sum()),'all wrong',int((~Cc).all(0).sum()), 'n',len(y))
for i,m in enumerate(M):
    others=[j for j in range(4) if j!=i]
    print(m,'only right',int((Cc[i]&~Cc[others].any(0)).sum()),'only wrong',int((~Cc[i]&Cc[others].all(0)).sum()))
out['mm']=dict(models=mm,agree=agree)
# RTE/QNLI per seed
seeds={}
import glob
for m in M:
    for t in ['rte','qnli']:
        seeds[f'{m}_{t}']=[round(json.load(open(f))['test_acc'],2) for f in sorted(glob.glob(f'{R}/{m}/{t}/seed*/metrics.json'))]
print(seeds)
out['seeds']=seeds
json.dump(out,open('stats.json','w'),ensure_ascii=False,indent=1)
