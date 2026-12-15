import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
  'axes.edgecolor':'#999999','axes.labelcolor':'#191919','xtick.color':'#666666','ytick.color':'#666666'})
S=json.load(open('../stats/stats.json'))
M=['bert','deberta','fnet','moebert']; NAME={'bert':'BERT','deberta':'DeBERTa','fnet':'FNet','moebert':'MoEBERT'}
COL={'bert':'#257de0','deberta':'#f47230','fnet':'#00b894','moebert':'#f2a600'}
MK={'bert':'o','deberta':'s','fnet':'^','moebert':'D'}
seeds=S['seeds']
TAB={('bert','rte'):70.11,('deberta','rte'):73.65,('fnet','rte'):54.87,('moebert','rte'):65.42,('bert','qnli'):91.27,('deberta','qnli'):93.34,('fnet','qnli'):83.18,('moebert','qnli'):90.96}
# 1. accuracy dot plot with intervals
fig,axs=plt.subplots(1,4,figsize=(11,3.4))
panels=[('RTE (5 seed)','rte'),('QNLI (3 seed)','qnli'),('MNLI-m','MNLI-m'),('MNLI-mm','MNLI-mm')]
for ax,(title,key) in zip(axs,panels):
    for i,m in enumerate(M):
        if key in ('rte','qnli'):
            v=np.array(seeds[f'{m}_{key}']); sd=v.std(ddof=1); mu=TAB[(m,key)]; lo,hi=mu-sd,mu+sd
        else:
            a=S[key]['acc'][m]; mu=a['acc']; lo,hi=a['lo'],a['hi']
        ax.plot([lo,hi],[i,i],color=COL[m],lw=2,solid_capstyle='round')
        ax.plot(mu,i,MK[m],color=COL[m],ms=8,mec='white',mew=1.5)
        ax.text(hi+0.4,i,f'{mu:.2f}'.replace('.',','),va='center',fontsize=9,color='#191919')
    ax.set_yticks(range(4)); ax.set_yticklabels([NAME[m] for m in M] if ax is axs[0] else [])
    ax.invert_yaxis(); ax.set_title(title,fontsize=10.5,color='#191919')
    ax.grid(axis='x',color='#e6e6e6',lw=0.8); ax.set_axisbelow(True)
    xs=[ax.get_xlim()[0],ax.get_xlim()[1]+3]; ax.set_xlim(xs)
axs[0].set_xlabel('accuracy (%)'); 
fig.text(0.5,-0.02,'RTE, QNLI: trung bình ± 1 độ lệch chuẩn giữa các seed.  MNLI: 1 seed, khoảng tin cậy 95% bootstrap.',ha='center',fontsize=9,color='#666666')
fig.tight_layout(); fig.savefig('fig_acc.png',dpi=200,bbox_inches='tight')
# 2. RTE seeds strip
fig,ax=plt.subplots(figsize=(7,3.2))
for i,m in enumerate(M):
    v=seeds[f'{m}_rte']; jit=np.linspace(-0.12,0.12,len(v))
    ax.scatter(np.array(v),i+jit,s=55,color=COL[m],marker=MK[m],edgecolor='white',linewidth=1.2,zorder=3)
    ax.plot([np.mean(v)]*2,[i-0.28,i+0.28],color='#191919',lw=1.5,zorder=4)
ax.axvline(52.71,color='#999999',ls='--',lw=1); ax.text(52.9,-0.45,'luôn đoán nhãn phổ biến nhất (52,7%)',fontsize=8.5,color='#666666')
ax.set_yticks(range(4)); ax.set_yticklabels([NAME[m] for m in M]); ax.invert_yaxis()
ax.set_xlabel('accuracy RTE (%) – mỗi điểm là một seed, vạch đen là trung bình'); ax.grid(axis='x',color='#e6e6e6',lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig('fig_rte_seeds.png',dpi=200,bbox_inches='tight')
# 3. heuristic
H={'bert':(11.21,6.58,11.82,5.10),'deberta':(7.36,4.25,5.07,4.21),'fnet':(17.29,8.77,23.99,10.50),'moebert':(11.31,6.73,12.16,5.46)}
fig,axs=plt.subplots(1,2,figsize=(10,3.4),sharey=True)
for ax,(title,j,labs) in zip(axs,[('Đoán nhầm "contradiction" (nhãn thật ≠ C)',0,('có phủ định','không phủ định')),('Đoán nhầm "entailment" (nhãn thật ≠ E)',2,('trùng từ ≥ 0,8','trùng từ < 0,8'))]):
    x=np.arange(4); w=0.36
    for k,(lab,alpha) in enumerate(zip(labs,(1.0,0.45))):
        vals=[H[m][j+k] for m in M]
        bars=ax.bar(x+(k-0.5)*w,vals,w*0.94,color=[COL[m] for m in M],alpha=alpha,edgecolor='white',linewidth=1)
        for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+0.4,f'{v:.1f}'.replace('.',','),ha='center',fontsize=8.5,color='#191919')
    ax.set_xticks(x); ax.set_xticklabels([NAME[m] for m in M]); ax.set_title(title,fontsize=10.5)
    ax.grid(axis='y',color='#e6e6e6',lw=0.8); ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color='#555555',alpha=1.0,label=f'{labs[0]} (đậm)'),Patch(color='#555555',alpha=0.45,label=f'{labs[1]} (nhạt)')],frameon=False,fontsize=8.5,loc='upper left')
axs[0].set_ylabel('tỷ lệ (%)')
fig.tight_layout(); fig.savefig('fig_heuristic.png',dpi=200,bbox_inches='tight')
# 4. confusion heatmaps (MNLI-m), row-normalised
CM={'bert':[[2881,433,165],[208,2602,313],[135,303,2775]],'deberta':[[3063,345,71],[193,2691,239],[76,208,2929]],
    'fnet':[[2750,498,231],[380,2315,428],[325,432,2456]],'moebert':[[2911,408,160],[224,2572,327],[142,306,2765]]}
from matplotlib.colors import LinearSegmentedColormap
cmap=LinearSegmentedColormap.from_list('b',['#ffffff','#cce3fd','#84b9f3','#257de0','#0e3d7e'])
fig,axs=plt.subplots(1,4,figsize=(12,3.3))
L=['E','N','C']
for ax,m in zip(axs,M):
    c=np.array(CM[m],float); p=c/c.sum(1,keepdims=True)*100
    ax.imshow(np.minimum(p,30),cmap=cmap,vmin=0,vmax=30)
    for r in range(3):
        for q in range(3):
            v=p[r,q]; ax.text(q,r,f'{v:.1f}'.replace('.',','),ha='center',va='center',fontsize=9.5,
                color='white' if (r==q) else '#191919')
    ax.set_xticks(range(3)); ax.set_xticklabels(L); ax.set_yticks(range(3)); ax.set_yticklabels(L if m=='bert' else [])
    ax.set_title(NAME[m],fontsize=10.5); ax.set_xlabel('dự đoán'); 
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
axs[0].set_ylabel('nhãn thật')
fig.text(0.5,-0.09,'Tỷ lệ % theo hàng (nhãn thật). Màu ô ngoài đường chéo thể hiện mức nhầm; đường chéo là tỷ lệ đúng.',ha='center',fontsize=9,color='#666666')
fig.tight_layout(); fig.savefig('fig_confusion.png',dpi=200,bbox_inches='tight')
print('done')
