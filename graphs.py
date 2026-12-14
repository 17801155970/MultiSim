"""Optional NumPy reference checks and device-work estimates, no device samples."""
import csv
import json
from pathlib import Path
import numpy as np
from extended import predict


def attention(q,k,v,block):
    # Online row maximum and denominator, including a short final block.
    mx = np.full((len(q),1),-np.inf)
    den = np.zeros_like(mx)
    acc = np.zeros_like(q)
    for start in range(0,len(k),block):
        score = q @ k[start:start+block].T / np.sqrt(q.shape[1])
        new = np.maximum(mx,score.max(axis=1,keepdims=True))
        rescale = np.exp(mx-new)
        weights = np.exp(score-new)
        acc = rescale*acc + weights @ v[start:start+block]
        den = rescale*den + weights.sum(axis=1,keepdims=True)
        mx = new
    return acc/den


def dense_attention(q,k,v):
    z = q @ k.T / np.sqrt(q.shape[1])
    p = np.exp(z-z.max(axis=1,keepdims=True))
    return (p/p.sum(axis=1,keepdims=True)) @ v


def mlp(x,weights):
    gate,up,down = weights
    a = x @ gate
    return ((a/(1+np.exp(-a)))*(x@up))@down


def moe(x,router,experts):
    ids = np.argmax(x@router,axis=1)
    y = np.empty_like(x)
    for i,w in enumerate(experts):
        mask = ids==i
        y[mask] = mlp(x[mask],w)
    return y,ids


def norm(x):
    return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-5)


def evaluate(c):
    rng = np.random.default_rng(9579)
    def matrix(rows=128,cols=128):
        return rng.normal(0,1/np.sqrt(rows),(rows,cols))
    x = rng.normal(size=(128,128))
    w = [matrix() for _ in range(4)]
    q,k,v = [norm(x)@a for a in w[:3]]
    k = np.vstack((k,k[::-1]))
    v = np.vstack((v,v[::-1]))
    expected = dense_attention(q,k,v)
    actual = attention(q,k,v,128)
    weights = [matrix() for _ in range(3)]
    g,u,d = weights
    def ref(z):
        a,b = np.split(z@np.hstack((g,u)),2,axis=1)
        return (a*b/(1+np.exp(-a)))@d
    experts = [weights,[matrix() for _ in range(3)]]
    routed,ids = moe(x,matrix(128,2),experts)
    reference = np.stack([mlp(x[i],experts[j]) for i,j in enumerate(ids)])
    residual = x+actual@w[3]
    baseline = x+expected@w[3]
    # Stage-equivalent budgets: each MM is a padded 128-cube, each vector
    # stage processes two 8192-element tiles. Not tensor-level hardware timing.
    def stage(op,tiles):
        return predict(c,1,tiles,op)['us']
    mm = stage('bmm128',1)
    sm = stage('softmax',2)
    sw = stage('swiglu',2)
    add = stage('contiguous',2)
    rms = stage('rmsnorm',2)
    att = 4*mm+2*sm+add
    ffn = 3*mm+sw
    for name,result,target,us in [
        ('attention_block',expected,attention(q,k,v,96),4*mm+2*sm),
        ('flash_online',actual,expected,att),
        ('gated_mlp',mlp(x,weights),ref(x),ffn),
        ('top1_moe',routed,reference,mm+len(np.unique(ids))*ffn),
        ('transformer_cross',residual+mlp(norm(residual),weights),
         baseline+ref(norm(baseline)),2*rms+6*mm+att+ffn+2*add)]:
        np.testing.assert_allclose(result,target,rtol=1e-10,atol=1e-10)
        yield name,float(np.max(np.abs(result-target))),us


def main():
    with open('graph_checks.csv','w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['graph','cpu_max_abs_diff','stage_estimate_us'])
        writer.writerows(evaluate(json.loads(Path('pr9579.json').read_text())))


if __name__=='__main__':
    main()
