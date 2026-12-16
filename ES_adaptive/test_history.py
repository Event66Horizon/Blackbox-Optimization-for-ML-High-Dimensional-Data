"""Fast CPU tests, no GPU/LM/cloud access."""
import torch
from unittest.mock import patch
from bbo_baseline.history_es import (VARIANTS, basis, sample, optimize_history,
                                     geometry, history_basis, check_settings)
from bbo_baseline.core import ESConfig

def check():
    torch.set_num_threads(2)
    frames, meta = basis()
    assert abs(meta['delta_energy_share']-.52610)<1e-4
    x = torch.arange(32).float()
    torch.testing.assert_close(((frames['left'].double()*x)@frames['right'].double().T).norm(), x.double().norm())
    for m in VARIANTS:
        check_settings(m,32,20)
    for d,k in [(64,20),(32,19),(32,66)]:
        try:
            check_settings('weight_adaptive',d,k)
        except ValueError:
            continue
        raise AssertionError((d,k))
    cfg = ESConfig(dimension=32, directions=20, steps=16, seed=9)
    a = torch.arange(32,dtype=torch.float64)/32
    eye = torch.eye(32,dtype=torch.float64)
    q,e = history_basis([eye[0],eye[1]*0.1],32)
    assert q.shape[1]==1 and e>.98
    for r in (1,2,4):
        c,beta=geometry(eye[:,:r],1.,4)
        assert abs(float(torch.linalg.cond(c))-4)<1e-10 and beta>0
        torch.testing.assert_close(c.trace(),eye.trace())
    fast = VARIANTS['weight_adaptive']
    def linear(z,seed):
        return float(a@z)+3.
    saved = {}
    for name,v in VARIANTS.items():
        calls = []
        def observe(z,seed):
            calls.append((z,seed))
            return linear(z,seed)
        z,_,trace,_ = optimize_history(observe,cfg,v)
        saved[name] = trace
        assert len(calls)==320 and len(set(seed for _,seed in calls))==160
        assert all(calls[i][1]==calls[i+1][1] for i in range(0,320,2))
        assert all(t['condition'] <= 4.000001 and t['guide_rank']<=4 for t in trace)
        assert all(t['beta']==0 for t in trace[:4])
        assert any(t['beta']>0 for t in trace)==v.adaptive
        if v.orthogonal:
            assert all(t['white_gram_error']<1e-12 for t in trace)
        assert a@z > 0
    assert saved['weight_adaptive']==optimize_history(linear,cfg,fast)[2]
    zero,_,rows,_=optimize_history(lambda z,s:1.,cfg,fast)
    assert zero.norm()==0 and all(r['guide_rank']==r['beta']==0 for r in rows)
    # Deterministic quadrature on a linear form exercises the inverse correction.
    exact = ESConfig(dimension=32, directions=64, steps=8)
    with patch('bbo_baseline.history_es.sample',return_value=eye*32**.5):
        z,_,trace,_=optimize_history(linear,exact,fast)
    torch.testing.assert_close(z,exact.steps*exact.learning_rate*a)
    assert trace[4]['beta']>0 and trace[4]['guide_rank']==1
    print('PASS: basis, controls, costs, warmup, ranks, conditioning, orthogonality, paired seeds, determinism, ties, score correction')

if __name__=='__main__':
    check()
