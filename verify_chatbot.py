"""Independent arithmetic replay on the previously raw-validated Chatbot arrays.
Requires numpy, pandas, scipy and the v0.1 leaderboard_report.py.
"""
import sys,itertools
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
P=Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd() / 'DATA'
OUT=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else Path(__file__).parent
OUT.mkdir(exist_ok=True,parents=True)
from leaderboard_report import chatbot
names,a,b,rules=chatbot(P,Path(sys.argv[3]) if len(sys.argv)>3 else None); K=len(names); i,j=np.triu_indices(K,1); edges,e=np.unique(np.c_[a,b],axis=0,return_inverse=True);e=e.ravel();E=len(edges);n=np.bincount(e);D=np.eye(K)[edges[:,0]]-np.eye(K)[edges[:,1]];L=D.T@(n[:,None]*D);W=np.linalg.solve(L+np.ones((K,K))/K,D.T);C=W[i]-W[j];cp=C.clip(0);cn=C.clip(max=0);assert np.linalg.matrix_rank(L)==K-1
rows=[];btrows=[]
for rule,x in rules.items():
    x=np.asarray(x,dtype=float);N,m=x.shape
    def agg(v):return np.column_stack([np.bincount(e,weights=v[:,q],minlength=E) for q in range(m)])
    G=agg(x);S=D.T@G; h=C@G;A=agg(np.sort(x,axis=1));z=cp@A+cn@A[:,::-1];Z2=cp@np.sort(G,axis=1)+cn@np.sort(G,axis=1)[:,::-1]
    v_ind=C**2@np.bincount(e,weights=x.var(1),minlength=E)
    assert (v_ind>0).all(); assert (h.var(1)<=Z2.var(1)+1e-10).all() and (Z2.var(1)<=z.var(1)+1e-10).all()
    for k in (1,2):
        factor=k/((m-k)*(m-1));ind=np.sqrt(factor*v_ind);actual=np.sqrt(factor*h.var(1));up=np.sqrt(factor*z.var(1));block=np.sqrt(factor*Z2.var(1))
        panels=list(itertools.combinations(range(m),m-k));direct=np.stack([h[:,q].mean(1) for q in panels]);np.testing.assert_allclose(direct.std(0),actual,atol=1e-12)
        rows.append(dict(rule=rule,k=k,pairs=len(i),median_independent_sd=np.median(ind),median_global_sd=np.median(actual),median_local_upper_sd=np.median(up),median_global_sd_ratio=np.median(actual/ind),median_block_upper_sd_ratio=np.median(block/ind),median_local_upper_sd_ratio=np.median(up/ind),share_global_gt_independent=np.mean(actual>ind)))
    # Compare edge-aggregated and node-statistic objectives using a separate Newton solver.
    def fit(edge=None,node=None):
        if edge is not None: wins=(n+edge)/2; rhs=D.T@wins
        else: rhs=(D.T@n+node)/2
        # Use stable Newton with exact Hessian, shared ridge lambda=1e-6.
        theta=np.zeros(K); lam=1e-6
        def obj(t):
            z=D@t
            if edge is not None: return np.sum(n*np.logaddexp(0,z)-wins*z)+lam/2*(t@t)
            return np.sum(n*np.logaddexp(0,z))-rhs@t+lam/2*(t@t)
        for iteration in range(100):
            z=D@theta;p=expit(z);grad=(D.T@(n*p-wins) if edge is not None else D.T@(n*p)-rhs)+lam*theta
            if np.max(np.abs(grad))<1e-8:break
            H=D.T@((n*p*(1-p))[:,None]*D)+lam*np.eye(K);delta=np.linalg.solve(H,grad)
            # Floating-point objective can flatten at optimum; gradient convergence is the gate.
            if np.max(abs(delta))<1e-8: theta-=delta;break
            alpha=1.; f=obj(theta)
            while obj(theta-alpha*delta)>f+1e-9 and alpha>1e-6:alpha/=2
            theta-=alpha*delta
        else: raise RuntimeError('Newton did not converge')
        theta-=theta.mean(); z=D@theta; grad=D.T@(n*expit(z))-rhs+lam*theta
        assert np.max(abs(grad))<1e-6, np.max(abs(grad))
        return theta,np.max(abs(grad))
    for k in (0,1,2):
        errors=[];ranks=[];gradients=[]
        for kept in itertools.combinations(range(m),m-k):
            edge=G[:,kept].mean(1);node=S[:,kept].mean(1)
            aa,ga=fit(edge=edge);bb,gb=fit(node=node)
            errors.append(abs(aa-bb).max());ranks.append(np.array_equal(np.argsort(-aa),np.argsort(-bb)));gradients.extend([ga,gb]);np.testing.assert_allclose(aa,bb,atol=1e-6,rtol=0)
        btrows.append(dict(rule=rule,k=k,subsets=len(errors),identical_rankings=sum(ranks),max_abs_score_difference=max(errors),max_gradient_residual=max(gradients)))
    print(rule, 'verified',flush=True)
pd.DataFrame(rows).to_csv(OUT/'chatbot_variance_recheck.csv',index=False);pd.DataFrame(btrows).to_csv(OUT/'chatbot_bt_recheck.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(btrows).to_string(index=False))
