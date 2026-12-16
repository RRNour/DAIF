"""Independent linear-rank audit and practical report. No parquet fallback."""
from pathlib import Path
import numpy as np, pandas as pd, json, itertools
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

def audit(names,a,b,x,rule,k=2):
    names=np.asarray(names); a=np.asarray(a); b=np.asarray(b); x=np.asarray(x,dtype=float); N,m=x.shape; K=len(names); r=m-k
    assert 0<r<m and np.isfinite(x).all() and (a<b).all()
    edges,e=np.unique(np.column_stack((a,b)),axis=0,return_inverse=True); e=e.ravel(); E=len(edges)
    D=np.eye(K)[edges[:,0]]-np.eye(K)[edges[:,1]]; n=np.bincount(e,minlength=E); L=D.T@(n[:,None]*D)
    assert np.linalg.matrix_rank(L)==K-1
    # Gauge-fixed solve, independently of the previous pseudoinverse implementation.
    W=np.linalg.solve(L+np.ones((K,K))/K,D.T)
    def agg(y): return np.column_stack([np.bincount(e,weights=y[:,j],minlength=E) for j in range(m)])
    G=agg(x); A=agg(np.sort(x,axis=1)); B=np.sort(G,axis=1); R=W@G
    i,j=np.triu_indices(K,1); base=R.mean(1); d=base[i]-base[j]; assert (abs(d)>1e-10).all(); s=np.sign(d)
    C=(W[i]-W[j])*s[:,None]; cp=np.maximum(C,0); cn=np.minimum(C,0)
    z=[cp@A+cn@A[:,::-1],cp@B+cn@B[:,::-1],np.sort(C@G,axis=1)]
    lo=np.stack([v[:,:r].mean(1) for v in z],1); hi=np.stack([v[:,-r:].mean(1) for v in z],1)
    assert (np.diff(lo,axis=1)>=-1e-10).all() and (np.diff(hi,axis=1)<=1e-10).all()
    panels=[tuple(range(m))]+[p for k0 in range(1,k+1) for p in itertools.combinations(range(m),m-k0)]
    scores=np.stack([R[:,p].mean(1) for p in panels]); ranks=np.argsort(np.argsort(-scores,axis=1),axis=1)+1
    exact=(scores[-len(list(itertools.combinations(range(m),r))):,i]-scores[-len(list(itertools.combinations(range(m),r))):,j])*s
    np.testing.assert_allclose(exact.min(0),lo[:,2],atol=1e-10); np.testing.assert_allclose(exact.max(0),hi[:,2],atol=1e-10)
    # Ranges use all removals <= k; signed pair bounds and coverage use exactly k.
    summary=pd.DataFrame({'rule':rule,'level':['battle','edge','global'],'N':N,'K':K,'M':m,'k':k,'certified':(lo>1e-10).sum(0),'pairs':len(i)})
    summary['pct']=100*summary.certified/summary.pairs
    ranking=pd.DataFrame({'model':names,'score':base,'rank':ranks[0],'best':ranks.min(0),'worst':ranks.max(0),'comparisons':np.bincount(np.r_[a,b],minlength=K)}).sort_values('rank')
    pairs=pd.DataFrame({'higher':np.where(s>0,names[i],names[j]),'lower':np.where(s>0,names[j],names[i]),'baseline_gap':abs(d),'local_lower':lo[:,0],'edge_lower':lo[:,1],'global_lower':lo[:,2],'global_upper':hi[:,2],'guaranteed':lo[:,2]>1e-10})
    return summary,ranking,pairs

def chatbot(p, arrays=None):
    z=np.load(arrays or p/'daif_arena_arrays.npz'); t=~z['dev']; ref=sorted(json.load(open(p/'train.single-turn.json')),key=lambda v:v['id']); assert np.array_equal(z['ids'],[v['id'] for v in ref]); ref=[v for v,keep in zip(ref,t) if keep]; names=sorted({v[key] for v in ref for key in ('model_a','model_b')}); d={v:i for i,v in enumerate(names)}; a=np.array([d[v['model_a']] for v in ref]); b=np.array([d[v['model_b']] for v in ref]); sign=np.where(a<b,1,-1)[:,None]; val=np.array([1.,-1.,0.]); return names,np.minimum(a,b),np.maximum(a,b),{'vote':val[z['pred'][t]].mean(1)*sign,'probability':(z['prob'][t]@val).mean(1)*sign}

def report(p,out,arrays=None):
    out.mkdir(exist_ok=True,parents=True); names,a,b,rules=chatbot(p,arrays); summaries=[]
    for rule,x in rules.items():
        s,r,q=audit(names,a,b,x,rule); summaries.append(s);r.to_csv(out/f'chatbot_{rule}_ranking.csv',index=False);q.to_csv(out/f'chatbot_{rule}_pairs.csv',index=False)
        expected={'vote':[968,1514,1926],'probability':[952,1508,1935]}; assert s.certified.tolist()==expected[rule]
    S=pd.concat(summaries);S.to_csv(out/'chatbot_recheck.csv',index=False);print(S.to_string(index=False));
    # Figure 1: linkage gradient; separate figure for the operational report.
    fig,ax=plt.subplots(figsize=(7.4,4.3),layout='constrained');levels=['battle','edge','global'];labels=['Battle-local','Model-pair block','Global identity']
    for rule,marker in [('vote','o'),('probability','s')]:
        ss=S[S.rule==rule].set_index('level').loc[levels]; ax.plot(labels,ss.pct,marker=marker,label=rule.capitalize(),linewidth=2); 
        for idx,v in enumerate(ss.pct): ax.annotate(f'{v:.1f}%',(idx,v),xytext=(0,9 if rule=='vote' else -16),textcoords='offset points',ha='center',fontsize=9)
    ax.set_ylim(0,105);ax.set_ylabel('Certified pairwise rankings (%)');ax.set_title('Information retained determines audit guarantees\nChatbot Arena · 64 models · exactly 2 of 17 judges removed');ax.grid(axis='y',alpha=.25);ax.legend(loc='lower right');fig.savefig(out/'figure_linkage.png',dpi=240);fig.savefig(out/'figure_linkage.svg');plt.close(fig)
    rank=pd.read_csv(out/'chatbot_probability_ranking.csv').head(12);fig,ax=plt.subplots(figsize=(8,5.5),layout='constrained'); y=np.arange(len(rank));ax.hlines(y,rank.best,rank.worst,linewidth=2);ax.scatter(rank['rank'],y,zorder=3,label='Full panel');ax.set_yticks(y,rank.model);ax.invert_yaxis();ax.set_xlim(.5,rank.worst.max()+.5);ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.axvline(10.5,linestyle='--',alpha=.6,label='Top-10 boundary');ax.set_xlabel('Rank (1 = best)');ax.set_title('Leaderboard reliability report\nExact rank ranges, up to 2 judge removals · probability aggregation');ax.legend(loc='upper right');ax.grid(axis='x',alpha=.25);fig.savefig(out/'leaderboard_reliability.png',dpi=240);fig.savefig(out/'leaderboard_reliability.svg');plt.close(fig)
    print(rank.to_string(index=False)); print('guaranteed top10',int((pd.read_csv(out/'chatbot_probability_ranking.csv').worst<=10).sum()))
if __name__=='__main__':
    import sys
    report(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else None)
