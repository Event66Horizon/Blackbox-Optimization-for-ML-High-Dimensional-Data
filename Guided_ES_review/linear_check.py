"""Toy test only. Run python linear_check.py with NumPy 1.26.4.
The objective is F(z)=a^T z. No LM or data are used.
All methods see the same independent standard Gaussian arrays before scaling.
"""
from pathlib import Path
import csv
import numpy as np

D, M, N, SEED = 32, 10, 50_000, 20261214
CASES = [('isotropic', 1.0), ('capped_k4', D/(D+3)), ('current', 0.5)]


def main():
    records = []
    for method, alpha in CASES:
        eig = np.full(D, alpha)
        eig[0] += (1-alpha)*D
        assert np.isclose(sum(eig),D)
        rng = np.random.default_rng(SEED)
        errors = {0: [], 1: []}
        for _ in range(N//500):
            v = rng.standard_normal((500,M,D))*np.sqrt(eig)
            for axis in errors:
                # For a=e_axis the antithetic difference divided by 2 sigma
                # is exactly v_axis. C is diagonal in its eigenbasis.
                est = np.einsum('bmd,bm->bd',v,v[:,:,axis]) / (M*eig)
                est[:,axis] -= 1
                errors[axis].append(np.sum(est**2, axis=1))
        for axis in errors:
            sample = np.concatenate(errors[axis])
            exact = (eig[axis]*sum(1/eig)+1)/M
            stderr = sample.std(ddof=1)/np.sqrt(N)
            assert abs(sample.mean()-exact) < 6*stderr
            records.append(dict(method=method,alignment=['parallel','orthogonal'][axis],
                dimension=D,pairs=M,replicates=N,seed=SEED,alpha=alpha,
                condition_number=eig.max()/eig.min(),exact_mse=exact,
                mc_mse=sample.mean(),mc_se=stderr))
            print(method,axis,round(exact,5),round(sample.mean(),5),round(stderr,5))
    # The column frame has Haar orientation after QR sign correction.
    # Independent chi radii give Gaussian marginals before reshaping with C.
    rng = np.random.default_rng(SEED+1)
    sq = {(key,axis):[] for key,_ in CASES for axis in [0,1]}
    for _ in range(N//500):
        q,r = np.linalg.qr(rng.standard_normal((500,D,M)))
        q *= np.sign(np.diagonal(r,axis1=1,axis2=2))[:,None,:]
        q *= np.sqrt(rng.chisquare(D,size=(500,1,M)))
        for method,alpha in CASES:
            eig = np.full(D,alpha)
            eig[0] += (1-alpha)*D
            v = q.transpose(0,2,1)*np.sqrt(eig)
            for axis in (0,1):
                est = np.einsum('bmd,bm->bd',v,v[:,:,axis]) / (M*eig)
                est[:,axis] -= 1
                sq[method,axis].append(np.sum(est**2,axis=1))
    for rec in list(records):
        axis = int(rec['alignment']=='orthogonal')
        sample = np.concatenate(sq[rec['method'],axis])
        stderr = sample.std(ddof=1)/np.sqrt(N)
        exact = (D+2)/M-1 if rec['method']=='isotropic' else ''
        if exact != '':
            assert abs(sample.mean()-exact)<6*stderr
        records.append(dict(rec,method=rec['method']+'_orthogonal',seed=SEED+1,
                            exact_mse=exact,mc_mse=sample.mean(),mc_se=stderr))
        print(rec['method']+'_orthogonal',axis,round(sample.mean(),5),round(stderr,5))
    with Path(__file__).with_name('linear_check.csv').open('w',newline='',encoding='utf8') as h:
        w=csv.DictWriter(h,fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)

if __name__ == '__main__':
    main()
