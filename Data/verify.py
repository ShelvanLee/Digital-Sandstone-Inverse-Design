"""Read-only checks on the published arrays and tables. Python + NumPy only."""
from pathlib import Path
import csv, hashlib
import numpy as np
root=Path(__file__).resolve().parent
def rows(stem):
    with (root/(stem+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def close(x,y,tol=1e-8):
    np.testing.assert_allclose(x,y,atol=tol,rtol=0)
def check(x,y):
    assert np.array_equal(x,y)
def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()
def key(row): return row['name'],int(row['d']),row['type']
def hit(r):
    return int(abs(float(r['g'])-.10)<=.035 and float(r['h'])<=.05)
if not __debug__: raise RuntimeError('Run without -O to enable assertions.')
db=np.load(root/'Specimens.npz')
cand=np.load(root/'Candidates.npz')
ref={key(t):t for t in rows('endpoints')}
native={key(t):t for t in rows('pairs')}
pairs=rows('paired')
assert len(ref)==len(native)==72 and len(pairs)==36
for t in pairs:
    n,d=t['name'],int(t['d'])
    a=db[n]
    x,y=[db[n+'_'+'XYZ'[d]+'_'+i] for i in ('high','low')]
    check(x[a==0],y[a==0])
    axes=tuple(i for i in range(3) if i!=2-d)
    for c in np.unique(a):check((x==c).sum(axis=axes),(y==c).sum(axis=axes))
    for typ,z in zip(('high','low'),(x,y)):
        check(np.sort(a.ravel()),np.sort(z.ravel()))
        for i in range(3):check(a.take([0,1,-2,-1],i),z.take([0,1,-2,-1],i))
        u=ref[n,d,typ]
        assert int(u['m'])==np.sum((a>0)&(z==0))
        close(1-float(u['X'])/float(u['A']),float(u['g']))
        close(float(u['commonA'])-float(u['commonX']),float(u['k'])-float(u['v']))
    for m,data in [('1',native),('2',ref)]:
        h,l=data[n,d,'high'],data[n,d,'low']
        diff=lambda s:float(h[s])-float(l[s])
        if m=='1':
            close(diff('T'),0)
            close((diff('T')-diff('E'))/float(h['E0']),diff('g'))
        else:
            close((diff('commonA')-diff('commonX')),float(t['rest2']))
        close(diff('r')-diff('s')+diff('k')-diff('v'),diff('g'))
        close(diff('g'),float(t['g'+m]))
        assert diff('g')>0
g,r=np.array([[float(i['g2']),float(i['rest2'])] for i in pairs]).T
for core in set(i['core'] for i in pairs):
    m=np.array([i['core']==core for i in pairs])
    assert m.sum()==6 and r[m].sum()>.5*g[m].sum()
assert round(100*np.median(g),2)==3.68 and round(100*r.sum()/g.sum(),2)==61.20
assert (2*r>g).sum()==32
print('36 pairs, median gap (pp), pooled retained share (%)',100*np.median(g),100*r.sum()/g.sum())
trials=rows('trials')
assert len(trials)==len(cand.files)==852
for i in trials:
    x=cand[i['name']+'_'+i['key']]
    assert digest(x)==i['hash']
tasks=rows('tasks')
assert len(tasks)==144
for i in tasks:
    n,d,arm=i['name'],i['d'],i['group']
    q=[s for s in trials if (s['name'],s['d'],s['group'])==(n,d,arm)]
    assert 3*len(q)==int(i['cost'])<=18
    if not q:
        assert int(i['hit'])==0
        continue
    best=min(q,key=lambda s:(float(s['loss']),int(s['j'])))
    assert best['key']==i['key']
    check(cand[n+'_'+i['key']],db[n+'_'+'XYZ'[int(d)]+'_'+arm])
    assert hit(i)==int(i['hit'])
for a,num,cost in zip('ABCD',[30,28,23,20],[648,648,630,630]):
    q=[i for i in tasks if i['group']==a]
    assert len(q)==36 and sum(int(i['hit']) for i in q)==num
    assert sum(int(i['cost']) for i in q)==cost
    print(a,num,cost)
for i in rows('methods'):
    q=[x for x in rows('outcomes') if x['method']==i['method']]
    assert len(q)==36
    for k in ['fine','budget']: assert sum(int(x[k]) for x in q)==int(i[k])
    print(i['method'],i['fine'],i['budget'])
p=[i for i in rows('Parker_Z') if i['k']=='4']
e=np.array([[float(i[k]) for k in ('Ex','Ey','Ez')] for i in p])
v=e/e[0]
close(np.round(100*(1-v[1:,2]),2),[10.86,21.79,27.62])
assert round(100*np.abs(v[:,:2]-1).max(),2)==2.45
print('All archived checks passed.')
