from design import *
def run(n):
 a=np.load('img_'+n[:-1]+'.npz')[n];e,u,er=solve(a)
 ev=pd.read_csv('eval_'+n+'.csv');q=pd.read_csv('probes_'+n+'.csv')
 memo={};arr=np.load('maps_'+n+'.npz')
 for r in ev.itertuples():memo[arr[r.key].tobytes()]=np.array([r.Ex,r.Ey,r.Ez])
 e2=solve(expand(a,2))[0];z={}
 for d in range(3):
  low=[];p=np.indices(a.shape);mask=(p.min(0)>=2)&(p.max(0)<14)&(a>0)
  h=1.5*u[d]-.5*u.sum(0)
  for r,k in enumerate([h,u[d]]):
   ix=np.flatnonzero(mask);idx=ix[np.argsort(-k.ravel()[ix])[:136]]
   reg=np.zeros_like(mask);reg.flat[idx]=True
   x=a.copy();x[reg]=0
   l2,err=cleared(expand(x,2),d);l=q[(q.d==d)&(q.r==r)].low.item()
   dump('screen2.csv','name d r g1 g2 err',[n,d,r,1-l/e[d],1-l2/e2[d],err])
   low.append((l,r,reg))
  l,r,reg=min(low)
  path=genpath(a,u,d,'region',allow=reg);M=len(path)-1
  for t in [.2,.3]:
   if 1-l/e[d]<t-.035-1e-8 or M==0:continue
   rec={0:np.ones(3)};best=None;fixed=list(dict.fromkeys([min(24,M),M]))
   for j in range(5):
    m=fixed.pop(0) if fixed else stepchoice(rec,M,t)
    if m is None:break
    x=path[m]
    if x.tobytes() not in memo:memo[x.tobytes()]=solve(x)[0]
    b=memo[x.tobytes()];rec[m]=np.roll(b/e,-d);g,h,loss,hit=metric(b,e,d,t)
    dump('extensions.csv','name d t j m g h loss hit',[n,d,t,j,m,g,h,loss,hit])
    if best is None or loss<best[0]:best=(loss,m,x,g,h,hit)
   loss,m,x,g,h,hit=best;key=f'{n}_{d}_{int(t*100)}';z[key]=x
   b,_,err=solve(expand(x,2))
   dump('extended.csv','name d t key m g1 h1 hit1 g2 h2 loss2 hit2 err',[n,d,t,key,m,g,h,hit,*metric(b,e2,d,t),err])
 np.savez_compressed('extended_'+n+'.npz',**z)
 print(n,flush=True)
if __name__=='__main__':
 for n in sys.argv[1:]:
  while not Path('maps_'+n+'.npz').exists():time.sleep(3)
  run(n)
