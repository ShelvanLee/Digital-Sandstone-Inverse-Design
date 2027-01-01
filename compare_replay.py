"""Compare an existing main-case replay with the deposited records. No solver."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np

data = Path(__file__).resolve().parent / 'Data'
bench = data / 'Benchmarks'
def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def keyed(records, columns):
    out = {}
    for r in records:
        k = tuple(r[c] for c in columns.split())
        if k in out:
            raise ValueError(f'Duplicate key {k}')
        out[k] = r
    return out

def compare(file, actual, columns, fields):
    ref = keyed(read(file), columns)
    got = keyed(actual, columns)
    if ref.keys() != got.keys():
        raise ValueError(f'{file.name}: inconsistent identifiers {sorted(ref.keys() ^ got.keys())[:3]}')
    delta = 0.
    for k, r in ref.items():
        for c in fields.split():
            a, b = r[c], got[k][c]
            if a == b:
                continue
            if c in ('key','hash','hash2','hit','hit1','hit2','m','cost','layer','maxm','j','type'):
                raise ValueError((file.name,k,c,a,b))
            x,y = float(a),float(b)
            if not math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-8):
                raise ValueError((file.name,k,c,x,y))
            delta=max(delta,abs(x-y))
    print(f'{file.name}: {len(ref)} records, max absolute numeric difference {delta:.3g}')

def main(out):
    names = [r['window'] for r in read(data/'Windows.csv')]
    def gather(stem):
        return [r for n in names for r in read(out / (stem+'_'+n+'.csv'))]
    compare(bench/'Schedule_trials.csv',gather('eval'),'name d method j','m cost key g h loss hit Ex Ey Ez')
    compare(bench/'Deletion_tests.csv',gather('probes'),'name d r','low ref cap')
    compare(bench/'Schedule_refined.csv',[r for r in gather('fine') if r['k']=='2'],'key k','Ex Ey Ez')
    compare(data/'pairs.csv',read(out/'pairs.csv'),'name d type','m g h loss hit E0 E T L core r s k v')
    compare(data/'pairs2.csv',read(out/'pairs2.csv'),'name d type','m g h loss hit cap')
    compare(data/'projection.csv',read(out/'projection.csv'),'name d type','r s k v')
    compare(data/'endpoints.csv',gather('energy'),'name d type','m A X cap g r s k v commonA commonX net hash2')
    compare(data/'tasks.csv',gather('case'),'name d group','layer maxm cost key m j g1 h1 loss1 hit1 g h loss hit Ex Ey Ez peak end nextEdge atLayer distance hash')
    compare(data/'trials.csv',gather('calls'),'name d group j','m key Ex Ey Ez g h loss hit hash')
    compare(data/'screen2.csv',read(out/'screen2.csv'),'name d r','g1 g2')
    compare(bench/'Higher_target_trials.csv',read(out/'extensions.csv'),'name d t j','m g h loss hit')
    compare(data/'extended.csv',read(out/'extended.csv'),'name d t','key m g1 h1 hit1 g2 h2 loss2 hit2')
    compare(bench/'Reversible_trials.csv',gather('evolve'),'name d j','key m g h loss hit')
    compare(bench/'Reversible_refined.csv',read(out/'evolve_fine.csv'),'name d','key loss1 g h loss hit')
    with np.load(bench/'Benchmark_designs.npz',allow_pickle=False) as ref, \
         np.load(data/'Specimens.npz',allow_pickle=False) as db, \
         np.load(data/'Candidates.npz',allow_pickle=False) as cand:
        found=set()
        for n in names:
            for prefix in ['maps','ev','extended']:
                with np.load(out/f'{prefix}_{n}.npz',allow_pickle=False) as f:
                    for k in f.files:
                        np.testing.assert_array_equal(f[k],ref[k],err_msg=k)
                        found.add(k)
            with np.load(out/f'pair_{n}.npz',allow_pickle=False) as f:
                for j,axis in enumerate('XYZ'):
                    for which in ['high','low']:
                        np.testing.assert_array_equal(f[n+str(j)+which],db[n+'_'+axis+'_'+which])
            with np.load(out/f'trial_{n}.npz',allow_pickle=False) as f:
                np.testing.assert_array_equal(f['original'],db[n])
                for k in [k for k in cand.files if k.startswith(n+'_')]:
                    np.testing.assert_array_equal(f[k.split('_',1)[1]],cand[k])
        if found!=set(ref.files):
            raise ValueError('Missing benchmark arrays')
    print('Replay comparison passed, including exact voxel labels.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,help='completed output directory of Data/Code/run.py')
    main(parser.parse_args().output)
