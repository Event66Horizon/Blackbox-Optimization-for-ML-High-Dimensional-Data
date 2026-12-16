"""Run with python test_extension.py [path/to/local/Pythia-SFT]."""
import sys
from types import SimpleNamespace
from unittest.mock import patch
import torch
from bbo_baseline.core import ESConfig
from bbo_baseline.lm import SoftPromptObjective, load_model
from bbo_baseline.subspace import WeightObjective, geometry, optimize_pairs


def check_es():
    eye = torch.eye(6, dtype=torch.float64)
    for history, rank in [([],0), ([eye[0]*0],0), ([eye[1],2*eye[1]],1),
                          (list(eye),4)]:
        c, r = geometry(history,6,True)
        assert r == rank and torch.allclose(c.trace(), eye.trace())
        assert torch.linalg.eigvalsh(c).min() >= 0.499999
    cfg = ESConfig(dimension=6, directions=12, steps=3, seed=9)
    # With a complete scaled orthonormal basis, a linear objective recovers
    # the exact gradient in both the spherical and guided phases.
    calls = []
    a = torch.arange(6,dtype=torch.float64)
    def linear(x, seed):
        calls.append((x,seed))
        return x @ a + 3.0
    with patch('torch.randn', return_value=eye*6**0.5):
        z, _, trace, _ = optimize_pairs(linear, cfg, True)
    assert [t['guide_rank'] for t in trace] == [0,1,1]
    torch.testing.assert_close(z, cfg.steps*cfg.learning_rate*a)
    assert len(calls)==36 and all(calls[i][1]==calls[i+1][1] for i in range(0,36,2))
    for j in range(0,36,2):
        torch.testing.assert_close((calls[j][0]+calls[j+1][0])/2,(j//12)*cfg.learning_rate*a)
    zero,_,rows,_=optimize_pairs(lambda x,seed:1,cfg,True)
    assert zero.count_nonzero()==0 and all(r['guide_rank']==0 for r in rows)
    print('PASS: covariance, degeneracies, paired seeds, cost, linear gradient, constant objective')


def check_restore(path):
    model, tok = load_model(path,'cpu')
    x = [0]*32
    obj = WeightObjective(model,tok,[x],32,32,dimension=32,samples_per_seed=1)
    original = obj.layer.weight.detach().clone()
    z = torch.ones(32)*0.1
    with obj.perturb(z):
        relative = (obj.layer.weight-original).norm()/original.norm()
        assert abs(float(relative)-0.1)<1e-5
    assert torch.equal(original,obj.layer.weight)
    def fail(*args,**kwargs):
        assert not torch.equal(original,obj.layer.weight)
        raise RuntimeError('expected')
    try:
        with patch.object(SoftPromptObjective,'generate',fail):
            obj.generate(x,z,1)
    except RuntimeError as e:
        assert str(e)=='expected'
    else:
        raise AssertionError('test did not inject exception')
    assert torch.equal(original,obj.layer.weight)
    def generate(*args,**kwargs):
        assert not torch.equal(original,obj.layer.weight)
        return [str(x)]
    def score(*args,**kwargs):
        assert torch.equal(original,obj.layer.weight)
        return [-0.5]
    with patch.object(SoftPromptObjective,'generate',generate), patch('bbo_baseline.lm.target_log_scores',score):
        assert obj(z,1)==-0.5
    assert torch.equal(original,obj.layer.weight)
    print('PASS: Pythia weight norm, normal path, exception path, restore before scoring')


if __name__ == '__main__':
    check_es()
    if len(sys.argv)>1:
        check_restore(sys.argv[1])
