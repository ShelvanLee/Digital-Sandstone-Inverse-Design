from design import *
def choose(n):
 f=pd.read_csv('eval_'+n+'.csv')
 z=f[f.d>=0].sort_values(['loss','j']).groupby(['method','d']).head(1)
 return f,z
def refine(n,k):
 f,z=choose(n);arr=np.load('maps_'+n+'.npz')
 file='fine_'+n+'.csv';memo={};ids=set(z.key)|{n}
 if k==3:
  q=pd.read_csv('scores_'+n+'.csv')
  ids={n}|set(q[(q.hit2==1)|((q.loss2-1).abs()<=.08)].key)
 if Path(file).exists():
  for r in pd.read_csv(file).itertuples():
   if r.k==k:memo[r.key]=np.array([r.Ex,r.Ey,r.Ez])
 for key in sorted(ids):
  if key in memo:continue
  x=expand(arr[key],k)
  t=time.time();b,_,err=solve(x)
  dump(file,'key k Ex Ey Ez err seconds',[key,k,*b,err,time.time()-t]);memo[key]=b
  tt.cuda.empty_cache()
 if k==2:
  rows=[]
  for r in z.itertuples():
   q=f[(f.d==r.d)&(f.method==r.method)&(f.hit==1)]
   rows.append([n,r.d,r.method,r.key,r.m,r.g,r.h,r.loss,r.hit,q.cost.min() if len(q) else -1,*metric(memo[r.key],memo[n],r.d,.1)])
  pd.DataFrame(rows,columns='name d method key m g1 h1 loss1 hit1 first g2 h2 loss2 hit2'.split()).to_csv('scores_'+n+'.csv',index=False)
 print('complete',k,n,len(ids),flush=True)
if __name__=='__main__':
 for n in sys.argv[2:]:
  while not Path('maps_'+n+'.npz').exists():time.sleep(2)
  refine(n,int(sys.argv[1]))
