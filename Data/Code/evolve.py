"""Secondary equal-budget comparison. Recompute solid and void ranking after each accepted batch."""
from design import *
def run(n):
 a=np.load('img_'+n[:-1]+'.npz')[n];E,u0,err=solve(a);A=expand(a,2)
 E2=solve(A)[0];masks={};base=span(a==0),desc(a==0)
 p=np.indices(a.shape);mask=(p.min(0)>=2)&(p.max(0)<14);adj=nd.generate_binary_structure(3,1);adj[1,1,1]=False
 for d in range(3):
  x=a;u=u0;v=E;loss0=.1/.035;best=None;step=16
  for j in range(6):
   g,h,_,_=metric(v,E,d,.1);w=np.log(v/E);w[d]-=np.log(.90)
   w[np.arange(3)!=d]-=.5*w[d]
   h=np.einsum('i,ijkl->jkl',w/max(np.linalg.norm(w),1e-10),u)
   w=nd.convolve(h,adj,mode='constant')/np.maximum(1,nd.convolve((x>0)*1.,adj,mode='constant'))
   # two-way exchange from current geometry, with allowable reversal restoring original labels
   rem=np.flatnonzero(mask&(a>0)&(x>0));add=np.flatnonzero(mask&(a==0)&(x==0))
   rem=rem[np.argsort(-h.flat[rem])];add=add[np.argsort(w.flat[add])]
   m=((x==0)&(a>0)).sum();y=x.copy();cap=min(96-m,step)
   if g>.1 and m:
    oldadd=np.flatnonzero(mask&(a==0)&(x>0));oldrem=np.flatnonzero(mask&(a>0)&(x==0))
    rem=oldadd[np.argsort(-h.flat[oldadd])];add=oldrem[np.argsort(w.flat[oldrem])]
    cap=min(m,step)
   num=0;seen=set()
   for i in rem[:256]:
    if num>=cap:break
    for k in [k for k in add if k not in seen and (a.flat[k]==0 or a.flat[k]==x.flat[i])][:2]:
     r=y.copy();r.flat[k]=x.flat[i];r.flat[i]=0
     if valid(r,a,base):y=r;seen.add(k);num+=1;break
   if num==0:break
   e,f,er=solve(y);g1,h1,loss,hit=metric(e,E,d,.10)
   key=f'{n}_ev{d}_{j}';masks[key]=y
   dump('evolve_'+n+'.csv','name d j key m g h loss hit err',[n,d,j,key,((y==0)&(a>0)).sum(),g1,h1,loss,hit,er])
   if best is None or loss<best[0]:best=(loss,key,y)
   if loss<loss0:
    x=y;v=e;u=f;loss0=loss
    step=int(np.clip(round(num*abs(.1-g1)/max(abs(g1-g),.003)),2,32))
   else:step=max(1,step//2)
  if best:
   loss,key,y=best;e,f,er=solve(expand(y,2))
   dump('evolve_fine.csv','name d key loss1 g h loss hit err',[n,d,key,loss,*metric(e,E2,d,.1),er])
 np.savez_compressed('ev_'+n+'.npz',**masks)
 print(n,flush=True)
if __name__=='__main__':
 for n in sys.argv[1:]:run(n)
