"""Binary ports of the published LP+text and SS-Text implementations.

Reference commits and unmodified source snapshots: runs/peer-comparison/upstream.
Independent NumPy implementation; changes for CPU, binary masks and absent classes
are recorded in the study protocol. No expert labels enter these solvers.
"""
import numpy as np
from scipy.linalg import eigh
from scipy.special import expit


def unit(x):
    norms=np.linalg.norm(x,axis=-1,keepdims=True)
    if np.any(norms<=1e-14): raise ValueError('Degenerate prototype')
    return x/norms


def binary_design(x,y,text):
    if x.ndim!=2 or y.shape!=(len(x),) or text.shape!=(2,x.shape[1]):
        raise ValueError('Expected images, binary labels and negative/positive prototypes')
    known=y>=0
    if not np.isin(y,[-1,0,1]).all(): raise ValueError('Unexpected label')
    return unit(x[known].astype(float)), y[known].astype(int), unit(text.astype(float))


def ss_text(x,y,text,scale,plus=False):
    x,y,t=binary_design(x,y,text)
    if len(y)==0: return t
    counts=np.bincount(y,minlength=2)
    sums=np.stack([x[y==c].sum(axis=0) for c in (0,1)])
    # Matches official code: lambda=1/N (base) or 1/count_c (+).
    coefficient=counts/len(y) if plus else np.ones(2)
    new=t+scale*coefficient[:,None]*sums
    if plus:
        # Preserve the released implementation's 2*w - mean(w) expression.
        delta=2*new-new.mean(axis=0)
        new-=unit(delta)
    return unit(new)


def margin(x,head,scale=1.):
    return unit(x)@(head[1]-head[0])*scale


def lp_text(x,y,text,seed,steps=(40,80,120,160,200)):
    x,y,t=binary_design(x,y,text)
    if len(y)==0:
        return {step:(t.copy(),np.zeros(2)) for step in steps}
    n,d=x.shape; counts=np.bincount(y,minlength=2)
    sums=np.stack([x[y==c].sum(axis=0) for c in (0,1)])
    # Same nonzero spectrum as X.T@X, much smaller for sparse binary labels.
    gram=x@x.T if n<d else x.T@x
    eigen=float(eigh(gram,subset_by_index=[len(gram)-1,len(gram)-1],eigvals_only=True)[0])
    rate=4*n/eigen
    projections=x@t.T
    alpha_means=np.array([projections[y==c,c].mean() if counts[c] else 0. for c in (0,1)])
    alpha=np.full(2,250*alpha_means.mean())
    rate_alpha=n/(4*np.square(projections).sum(axis=0).max())
    rng=np.random.default_rng(seed)
    bias=rng.uniform(-1/np.sqrt(d),1/np.sqrt(d),2)
    w=sums.copy(); velocity=np.zeros_like(w); vb=np.zeros(2); alpha_grad=np.zeros(2)
    snapshots={}
    for step in range(1,max(steps)+1):
        logits=x@w.T+bias+projections*alpha
        positive=expit(logits[:,1]-logits[:,0])
        residual=np.column_stack((1-positive,positive))
        residual[np.arange(n),y]-=1
        residual/=n
        grad=residual.T@x; gb=residual.sum(axis=0)
        # Released LP+text accumulates alpha.grad; preserve rather than silently fix.
        alpha_grad+=(residual*projections).sum(axis=0)
        velocity=.9*velocity+grad; vb=.9*vb+gb
        w-=rate*velocity; bias-=rate*vb
        if step%10==0: alpha-=rate_alpha*alpha_grad
        if step in steps:
            snapshots[step]=(w+alpha[:,None]*t,bias.copy())
    return snapshots


def lp_margin(x,head):
    w,b=head
    return unit(x)@(w[1]-w[0])+b[1]-b[0]


def ss_text_plus_paper(x,y,text):
    """Equations (5)-(8): lambda_c=1/(K_c*tau), repel from other class.

    K=0 is interpreted by its zero visual contribution limit. This differs
    from the released implementation's temperature coefficient and mean.
    """
    x,y,t=binary_design(x,y,text)
    if len(y)==0:return t
    count=np.bincount(y,minlength=2)
    sums=np.stack([x[y==c].sum(axis=0) for c in (0,1)])
    new=t+(count/len(y))[:,None]*sums
    delta=2*new-new.sum(axis=0)
    return unit(new-unit(delta))
