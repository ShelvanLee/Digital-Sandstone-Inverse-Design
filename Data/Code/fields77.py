from base import *
def vector(x,mt=mat,axes=(0,1,2)):
 assert len(axes)==1
 A,z,j,T=tensor(x,mt)
 def dev(a,typ=tt.float64):return tt.as_tensor(a,device='cuda',dtype=typ)
 K=tt.sparse_csr_tensor(dev(A.indptr,tt.int32),dev(A.indices,tt.int32),dev(A.data),size=A.shape)
 D=dev(1/A.diagonal());n=len(x)
 es=[];us=[];errs=[]
 for d in axes:
  ax=2-d
  b=z[:,ax]==0;t=z[:,ax]==n
  fixed=np.zeros_like(z,bool);fixed[b|t,ax]=1
  free=dev(~fixed.ravel())
  u=-.18*(z.astype(float)-n/2);u[:,ax]=z[:,ax]
  U=dev(u.ravel());r=-tt.mv(K,U)*free
  p=r*D;rho=tt.dot(r,p);ap=tt.empty_like(p)
  def step():
   tt.mv(K,p,out=ap);ap.mul_(free)
   alpha=rho/tt.dot(p,ap)
   U.addcmul_(alpha,p);r.addcmul_(alpha,ap,value=-1.)
   w=D*r;s=tt.dot(r,w);p.mul_(s/rho).add_(w);rho.copy_(s)
  st=tt.cuda.Stream();st.wait_stream(tt.cuda.current_stream())
  with tt.cuda.stream(st):
   for _ in range(6):step()
  tt.cuda.current_stream().wait_stream(st)
  graph=tt.cuda.CUDAGraph()
  with tt.cuda.graph(graph,stream=st):
   for _ in range(14):step()
  for _ in range(650):
   graph.replay()
   if tt.linalg.norm(r).item()<2e-10*n*n:break
  u=U.cpu().numpy();F=(A@u).reshape(-1,3)
  force=F[t,ax].sum();err=max(np.linalg.norm(F[~fixed])/force,abs(1+F[b,ax].sum()/force))
  en=np.zeros(x.shape)
  for k in np.unique(x[x>0]):
   ix=x==k;w=u[j[x[x>0]==k]]
   en[ix]=((w@T[k])*w).sum(1)
  err=max(err,abs(en.sum()/(force*n)-1),abs(u@(A@u)/(force*n)-1))
  assert err<1e-7 and force>0,(err,force)
  es.append(force/n**2);us.append(en/en.mean());errs.append(err)
  del graph
 field=np.zeros((*x.shape,24));field[x>0]=u[j];return es[0],field,T,err
