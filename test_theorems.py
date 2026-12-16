"""Exhaustive regression checks of sharp scalar extrema/variance; not a proof."""
import itertools as it
import numpy as np
rng=np.random.default_rng(20261129)
checks=0; mono=0
for m in (2,3,4,5):
 for B in (2,3):
  if m==5 and B==3: continue
  perms=list(it.permutations(range(m)))
  for rep in range(5):
   g=rng.integers(-9,10,size=(B,m))/10
   z=np.sort(g,axis=1).sum(0)
   h=np.array([g[0]+sum((g[b+1,list(p)] for b,p in enumerate(ps)),start=np.zeros(m)) for ps in it.product(perms,repeat=B-1)])
   for r in range(1,m+1):
    k=m-r; subs=list(it.combinations(range(m),r)); outcomes=h[:,subs].mean(2)
    lo,hi=z[:r].mean(),z[-r:].mean(); vmax=k/(r*(m-1))*z.var()
    np.testing.assert_allclose([outcomes.min(),outcomes.max(),outcomes.var(1).max()],[lo,hi,vmax],atol=1e-12,rtol=0)
    np.testing.assert_allclose(outcomes.var(1),k/(r*(m-1))*h.var(1),atol=1e-12,rtol=0)
    coarse=np.sort(np.vstack([g[0]+g[1],g[2:]]),axis=1).sum(0)
    assert coarse[:r].mean()>=lo-1e-12 and coarse[-r:].mean()<=hi+1e-12 and coarse.var()<=z.var()+1e-12
    checks+=1; mono+=1
print(f'PASS: {checks} exhaustive extrema/variance configurations; {mono} monotonicity checks (seed 20261129).')
