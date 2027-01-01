"""Check archive files, voxel identifiers and reported quantities. No solver or network."""
from pathlib import Path
import csv
from hashlib import sha256
import subprocess
import sys
import numpy as np

root = Path(__file__).resolve().parent
data = root / 'Data'
if not __debug__:
    raise RuntimeError("Use standard Python without -O.")
def rows(name):
    with (data / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
def vec(rs, field):
    return np.array([float(r[field]) for r in rs])
def near(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-8)
def digest(a):
    return sha256(a.tobytes()).hexdigest()
def index(rs, fields):
    result = {tuple(r[f] for f in fields.split()): r for r in rs}
    assert len(rs) == len(result), fields
    return result

def files():
    checks = (root / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
    with (root / 'docs' / 'FILES.csv').open(encoding='utf-8', newline='') as f:
        manifest = [r['path'] for r in csv.DictReader(f)]
    if sorted(manifest) != sorted([r.split('  ', 1)[1] for r in checks] + ['SHA256SUMS.txt']):
        raise ValueError('File list and checksum list disagree.')
    for line in checks:
        hash_, fn = line.split('  ', 1)
        path = (root / fn).resolve()
        assert root in path.parents and sha256(path.read_bytes()).hexdigest() == hash_, fn
    print('File checksums verified:', len(checks), flush=True)
    subprocess.run([sys.executable, '-B', str(data / 'verify.py')], check=True)

def archive():
    with np.load(data/'Specimens.npz',allow_pickle=False) as db, \
         np.load(data/'Benchmarks/Benchmark_designs.npz',allow_pickle=False) as bench, \
         np.load(data/'Candidates.npz',allow_pickle=False) as cand, \
         np.load(data/'Controls.npz',allow_pickle=False) as ctrl:
        assert [len(z.files) for z in [db,bench,cand,ctrl]] == [229,1342,852,264]
        with (root/'docs'/'ARRAY_INDEX.csv').open(encoding='utf-8',newline='') as f:
            keys=index(list(csv.DictReader(f)),'path key')
        for z,fn in [(db,'Specimens'),(bench,'Benchmarks/Benchmark_designs'),(cand,'Candidates'),(ctrl,'Controls')]:
            assert len(z.files)==len(set(z.files))
            for key in z.files:
                a=z[key]
                r=keys.pop(('Data/'+fn+'.npz',key))
                assert r['sha256_c_order']==digest(a) and r['dtype']==str(a.dtype)
                assert tuple(int(r[c]) for c in ['nz','ny','nx'])==a.shape
                assert a.dtype==np.uint8 and set(np.unique(a))<={0,2,3,7}
                if z is ctrl:
                    assert a.shape == ((10,)*3 if key.startswith('seq') else (5,)*3)
                    continue
                orig=db[key.split('_')[0]]
                assert a.shape==(16,)*3
                assert np.array_equal(np.bincount(a.ravel()),np.bincount(orig.ravel())),key
                for axis in range(3):
                    np.testing.assert_array_equal(a.take([0,1,-2,-1],axis),orig.take([0,1,-2,-1],axis))
        assert not keys
        expected={r['key'] for r in rows('points') if r['actual']=='True'}|{r['key'] for r in rows('same_grid')}
        assert expected==set(ctrl.files)
        origin=index(rows('Origins'),'window')
        assert len(origin)==12
        for w in rows('Windows'):
            n=w['window']
            a=db[n]
            o=origin[n,]
            assert o['recoded_sha256']==digest(a)
            assert all(w[x]==o[x] for x in 'zyx')
            near((a==0).mean(),float(w['porosity']))
            for label,k in enumerate(['pore',None,'soft','quartz',None,'feldspar',None,'dense']):
                if k: assert (a==label).sum()==int(w[k])
        profiles=index(rows('removed_by_layer'),'name d group')
        for r in rows('tasks'):
            n,d,g=r['name'],int(r['d']),r['group']
            k=n+'_'+'XYZ'[d]+'_'+g
            if r['key']=='-':
                assert n=='B4' and d==2 and g in 'CD' and k not in db
                continue
            x=db[k]
            assert digest(x)==r['hash']
            prof=profiles[n,str(d),g]
            counts=np.moveaxis((db[n]>0)&(x==0),2-d,0).sum((1,2))
            np.testing.assert_array_equal(counts,[int(prof['z'+str(j)]) for j in range(16)])
            assert sum(counts)==int(r['m'])
        for r in rows('endpoints'):
            a=db[r['name']+'_'+'XYZ'[int(r['d'])]+'_'+r['type']]
            for axis in range(3): a=a.repeat(2,axis)
            assert digest(a)==r['hash2']
        for r in rows('Group_B_mesh3'):
            assert np.array_equal(bench[r['key']],db[r['array']])
        referenced=set()
        for table in ['outcomes','cross_solver','last','extended','extended3','materials',
                      'Benchmarks/Schedule_trials','Benchmarks/Reversible_trials',
                      'Benchmarks/Schedule_refined','Benchmarks/Reversible_refined']:
            for r in rows(table):
                if r['key']!='-': referenced.add(r['key'])
        assert referenced==set(bench.files)
        for r in rows('Parker_Z'):
            t=r['target']
            if t=='0': continue
            k='Parker1_Z_target'+t
            assert ((db['Parker1']>0)&(db[k]==0)).sum()==int(r['m'])
            if t!='10': assert np.array_equal(db[k],bench['Parker1_2_'+t])
            else: assert np.array_equal(db[k],db['Parker1_Z_B'])
        print('Window hashes, labels, trial geometries, energy grids and benchmark keys verified.')

def benchmarks():
    trials=rows('Benchmarks/Schedule_trials')
    rev=rows('Benchmarks/Reversible_trials')
    fine=index(rows('Benchmarks/Schedule_refined'),'key')
    reverse=index(rows('Benchmarks/Reversible_refined'),'name d')
    assert len(rows('outcomes'))==288
    for r in rows('outcomes'):
        n,d,method=r['name'],r['d'],r['method']
        evol=method=='evolve'
        q=[z for z in (rev if evol else trials) if z['name']==n and z['d']==d and (evol or z['method']==method)]
        assert 3*len(q)+2*(method=='region')==int(r['budget'])<=18
        if not q:
            assert (n,d,method,r['key'])==('B4','2','region','-')
            continue
        best=min(q,key=lambda z:(float(z['loss']),int(z['j'])))
        assert best['key']==r['key'],(n,d,method)
        if evol:
            y=reverse[n,d]
            assert y['key']==r['key']
            g,h=float(y['g']),float(y['h'])
        else:
            ratios=np.array([float(fine[r['key'],][k])/float(fine[n,][k]) for k in ['Ex','Ey','Ez']])
            g=1-ratios[int(d)]
            h=max(np.delete(np.maximum(ratios,1/ratios),int(d)))-1
        near([g,h],[float(r['g']),float(r['h'])])
        assert int(r['fine'])==int(abs(g-.1)<=.035 and h<=.05)
    for r in rows('extended'):
        q=[v for v in rows('Benchmarks/Higher_target_trials') if all(v[k]==r[k] for k in ['name','d','t'])]
        best=min(q,key=lambda v:float(v['loss']))
        assert best['m']==r['m']
        near([float(best['g']),float(best['h'])],[float(r['g1']),float(r['h1'])])
    x=rows('paired')
    assert round(100*sum(vec(x,'rest2'))/sum(vec(x,'g2')),2)==61.20
    assert sum(vec(x,'rest2')>0)==36
    assert sum(int(r['hit3']) for r in rows('Group_B_mesh3'))==28
    assert len(rows('direct'))==348 and max(vec(rows('direct'),'boundErr'))<1e-10
    assert sum(int(r['hit2']) for r in rows('extended') if float(r['t'])==.2)==5
    assert sum(int(r['hit2']) for r in rows('extended') if float(r['t'])==.3)==1
    e=[r for r in rows('Embedding') if float(r['t'])==.1]
    assert len(e)==19 and sum(vec(e,'hit'))==3
    for k in [2,3,4]:
        y=[r for r in rows('Parker_Z') if int(r['k'])==k]
        assert len(y)==4 and sum(vec(y,'hit'))==4
    print('Benchmarks and selected manuscript totals verified.')

def consistency():
    for r in rows('methods'):
        q=[w for w in rows('outcomes') if w['method']==r['method']]
        for field in ['at6','at12','at15','at18','strict','protect']:
            assert sum(int(w[field]) for w in q)==int(r[field])
        for flag,field in [('True','new'),('False','previous')]:
            assert sum(int(w['fine']) for w in q if w['external']==flag)==int(r[field])
    histories=rows('Benchmarks/Schedule_trials')
    rev=rows('Benchmarks/Reversible_trials')
    for r in rows('outcomes'):
        ev=r['method']=='evolve'
        q=[a for a in (rev if ev else histories) if (a['name'],a['d'])==(r['name'],r['d']) and (ev or a['method']==r['method'])]
        for lim in [6,12,15,18]:
            ok=any(int(a['hit']) and (3*(1+int(a['j'])) if ev else int(a['cost']))<=lim for a in q)
            assert ok==int(r['at'+str(lim)]),r
        if r['key']=='-': continue
        error,h=abs(float(r['g'])-.10),float(r['h'])
        assert int(r['strict'])==(error<=.02 and h<=.05)
        assert int(r['protect'])==(error<=.035 and h<=.02)
    for table,suffix,default in [('bc','',.3),('scales','',.1),('materials','',.1),('reopen','',None),
                                 ('Embedding','',None),('Embedding','2',None),('extended3','',None),
                                 ('Group_B_mesh3','3',.1),('last','3',.1),('Parker_Z','',None),
                                 ('pairs','',.1),('pairs2','',.1),('trials','',.1),('tasks','',.1),('tasks','1',.1)]:
        for r in rows(table):
            if r.get('key')=='-': continue
            t=float(r['target'])/100 if table=='Parker_Z' else (default if default is not None else float(r['t']))
            g,h,loss,hit=[float(r[k+suffix]) for k in ['g','h','loss','hit']]
            near(max(abs(g-t)/.035,h/.05),loss)
            assert (loss<=1)==hit
            if table in ['Group_B_mesh3','last']:
                assert (float(r['change'])<.01)==(r['stable'] in ['1','True'])
    for r in rows('last'):
        assert (r['pass']=='True')==(abs(float(r['g'])-.1)<=.035 and float(r['h'])<=.05)
    for r in rows('single'):
        near(float(r['interaction']),float(r['g12'])-float(r['g1'])-float(r['g2']))
    proj=index(rows('projection'),'name d type')
    for r in rows('pairs'):
        y=proj[r['name'],r['d'],r['type']]
        near([float(y[k]) for k in 'rskv'],[float(r[k]) for k in 'rskv'])
    for r in rows('endpoints'):
        g,s,k,v,removed,cap,net=[float(r[c]) for c in 'g s k v r cap net'.split()]
        near([cap,cap,g,net],[removed+k,g+s+v,removed-s+k-v,k-v])
    for r in rows('verified_relax'):
        l,a,b,h=[float(r[k]) for k in ['lower','minE','maxE','upper']]
        assert l<=a+1e-8 and a<=b and b<=h+1e-8
    for r in rows('direct'):
        assert float(r['L'])-1e-8<=float(r['E'])<=float(r['T'])+1e-8
    for r in rows('cross_solver'):
        near(abs(float(r['cpu'])/float(r['E'])-1),float(r['rel']))
    for r in rows('bands'):
        a,b,c,d=[float(r[k]) for k in ['trueWidth','outerWidth','soloWidth','unknown']]
        assert a<=b+1e-8 and b<=c+1e-8
        near(b-a,d)
    pts=index(rows('points'),'key')
    for r in rows('tree'):
        lo,hi=pts[r['lower'],],pts[r['upper'],]
        for axis in 'XYZ':assert float(lo[axis])<=float(hi[axis])+1e-8
    print('Cost thresholds, energy identities, acceptance rules and bound checks passed.')

if __name__=='__main__':
    files()
    archive()
    benchmarks()
    consistency()
    print('Archive validation passed.')
