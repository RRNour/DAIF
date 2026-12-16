import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
c=pd.read_csv(sys.argv[1]); i=pd.read_csv(sys.argv[2]); p=Path(sys.argv[3]);p.mkdir(exist_ok=True,parents=True)
levels=['battle','edge','global']; labels=['Battle-local','Candidate-pair blocks','Global linkage']
fig,axes=plt.subplots(1,2,figsize=(9.2,4.3),sharey=True,layout='constrained')
for ax,df,encs,title in [(axes[0],c,[('vote','Votes'),('probability','Softmax difference')],'Chatbot Arena (2,016 contrasts)'),(axes[1],i[i.k==2],[('vote','Votes'),('ordinal','Ordinal')],'IBM Arena (231 contrasts)')]:
 for j,(key,label) in enumerate(encs):
  v=df[df.rule==key].set_index('level').loc[levels,'pct'].to_numpy(); ax.plot(range(3),v,marker=['o','s'][j],label=label,lw=2)
  for x,y in enumerate(v): ax.annotate(f'{y:.1f}%',(x,y),xytext=(0,8 if j==0 else -16),textcoords='offset points',ha='center',fontsize=9)
 ax.set_xticks(range(3),labels,rotation=15,ha='right'); ax.set_ylim(0,110); ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.legend(loc='lower right',fontsize=8)
axes[0].set_ylabel('Certified pairwise relations (%)');fig.suptitle('Exactly two judges removed: guarantees by linkage information')
for ext in ['png','svg']:fig.savefig(p/f'figure_linkage.{ext}',dpi=300)
