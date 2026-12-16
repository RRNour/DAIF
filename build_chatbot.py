import json,hashlib,unicodedata
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import softmax
import sys
P=Path(sys.argv[1]).resolve()
OUT=Path(sys.argv[2]).resolve(); OUT.mkdir(parents=True,exist_ok=True)
assert hashlib.sha256((P/"train.single-turn.json").read_bytes()).hexdigest()=="6ed8793f61931637b65c1f348e8cb3a050996eef2a8c5c37c0b42fcfe465c8f3"
ref=pd.DataFrame([{k:r[k] for k in ['id','question','winner_model_a','winner_model_b','winner_tie']} for r in json.load(open(P/'train.single-turn.json'))]).sort_values('id').reset_index(drop=True)
assert ref.id.is_unique and (ref[['winner_model_a','winner_model_b','winner_tie']].sum(1)==1).all()
y=ref[['winner_model_a','winner_model_b','winner_tie']].to_numpy().argmax(1);ids=ref.id.to_numpy();n=len(ids)
q=ref.question.map(lambda s:' '.join(unicodedata.normalize('NFKC',str(s)).casefold().split()));groups,gidx=np.unique(q,return_inverse=True);dev=np.array([int(hashlib.sha256(s.encode()).hexdigest()[:8],16)%10<3 for s in groups])[gidx]
manifest=pd.read_csv(Path(__file__).parent/'daif_arena_manifest.csv');names=sorted(manifest.model.unique());assert len(names)==17
lab={'A':0,'B':1,'tie':2};pred=np.empty((n,2,17),np.int8);prob=np.empty((n,2,17,3),np.float32);audit=[];swap=np.array([1,0,2])
for j,name in enumerate(names):
 for o,orient in enumerate(['original','reversed']):
  row=manifest.query('model==@name and orientation==@orient').iloc[0];path=P/Path(row.verified_path).relative_to('daif_arena_verified')
  assert hashlib.sha256(path.read_bytes()).hexdigest()==row.sha256
  d=pd.read_json(path,lines=True).sort_values('id');assert d.id.is_unique and np.array_equal(d.id,ids) and d.llm_judge.nunique()==1 and d.llm_judge.iloc[0]==name
  a=d.winner_gt.map(lab).to_numpy();b=d.winner_pred.map(lab).to_numpy();L=d[['logit_A','logit_B','logit_C']].to_numpy();assert np.isfinite(L).all() and np.isfinite(b).all();assert np.array_equal(swap[a] if o else a,y)
  mm=L[np.arange(n),b]==L.max(1);ta=(b==2)&(L[:,0]==L[:,1])&(L[:,0]>=L[:,2]);pred[:,o,j]=swap[b] if o else b;pr=softmax(L,axis=1);prob[:,o,j]=pr[:,swap] if o else pr
  audit.append(dict(model=name,orientation=orient,n=n,argmax_match=mm.mean(),tie_ab_rule=ta.sum(),unexplained=(~(mm|ta)).sum()))
pd.DataFrame(audit).to_csv(OUT/'daif_arena_audit.csv',index=False)
print('N',n,'groups',len(groups),'dev',dev.sum(),'test',(~dev).sum(),'labels',np.bincount(y),'unexplained',sum(x['unexplained'] for x in audit),flush=True)
np.savez_compressed(OUT/'daif_arena_arrays.npz',ids=ids,y=y,pred=pred,prob=prob,groups=gidx,dev=dev,names=names)
