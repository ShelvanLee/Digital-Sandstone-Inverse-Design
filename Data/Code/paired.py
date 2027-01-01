from design import *
def paired(a,u,d):
 # Match each move by mineral, depth along loading direction, nearest surface and common receiving site
 n=len(a);p=np.indices(a.shape);edge=np.minimum(p,n-1-p).min(0);z=p[2-d]
 h=1.5*u[d]-.5*u.sum(0)
 ids=np.flatnonzero((a>0)&(edge>=2));rx=ids[np.argsort(-h.ravel()[ids])]
 nb=nd.generate_binary_structure(3,1);nb[1,1,1]=False
 c=nd.convolve((a>0)*1.,nb,mode='constant')
 w=nd.convolve(h,nb,mode='constant')/np.maximum(1,c)
 adds=np.flatnonzero((a==0)&(edge>=2)&(c>0))
 adds=list(adds[np.argsort(w.ravel()[adds])])
 base=span(a==0),desc(a==0);X=a.copy();Y=a.copy();used=set();m=0
 for i in rx[:350]:
  if i in used:continue
  valididx=rx[(a.flat[rx]==a.flat[i])&(edge.flat[rx]==edge.flat[i])&(z.flat[rx]==z.flat[i])]
  j=next((j for j in valididx[::-1] if j not in used and j!=i),None)
  if j is None or h.flat[j]>=h.flat[i]:continue
  for k in adds[:3]:
   x=X.copy();y=Y.copy();x.flat[i]=y.flat[j]=0;x.flat[k]=y.flat[k]=a.flat[i]
   if valid(x,a,base) and valid(y,a,base):
    X=x;Y=y;m+=1;used.update([i,j]);adds.remove(k);break
  if m==24:break
 return X,Y,m
def run(n):
 a=np.load('img_'+n[:-1]+'.npz')[n];e,u,err=solve(a);out={}
 for d in range(3):
  x,y,m=paired(a,u,d)
  assert m and (abs(bounds(x,d)[1]-bounds(y,d)[1])<1e-8)
  for typ,b in [('high',x),('low',y)]:
   j=n+str(d)+typ;out[j]=b
   dropped=(b==0)&(a>0);added=(a==0)&(b>0)
   core=a.copy();core[dropped]=0
   l,err0=cleared(core,d);E,F,err1=solve(b)
   r=u[d][dropped].sum()/a.size;s=F[d][added].sum()/a.size*E[d]/e[d]
   k=(1-l/e[d])-r;v=(E[d]-l)/e[d]-s
   assert min(k,v)>-1e-7
   L,T,_=bounds(b,d)
   dump('pairs.csv','name d type m g h loss hit E0 E T L core r s k v err',[n,d,typ,m,*metric(E,e,d,.1),e[d],E[d],T,L,l,r,s,k,v,max(err0,err1)])
   if n[1:]=='1':
    if typ=='high' and d==0:ef=solve(expand(a,2))[0]
    q=solve(expand(b,2))[0];lo,_=cleared(expand(core,2),d)
    dump('pairs2.csv','name d type m g h loss hit cap',[n,d,typ,m,*metric(q,ef,d,.1),1-lo/ef[d]])
 print(n,flush=True)
 np.savez_compressed('pair_'+n+'.npz',**out)
if __name__=='__main__':
 for n in sys.argv[1:]:run(n)
