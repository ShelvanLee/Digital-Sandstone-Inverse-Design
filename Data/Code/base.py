from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import sys, os, time, hashlib
from scipy import ndimage as nd
import hex8 as fe
def span(a):
 t=nd.label(a)[0]
 return [np.intersect1d(t.take(0,i),t.take(-1,i)).max(initial=0)>0 for i in (2,1,0)]

def ok(a):
 return nd.label(a)[1]==1 and all(span(a[1:-1,1:-1,1:-1]))

def desc(g):
 p=g.mean()
 return np.array([*((np.mean(g.take(range(1,len(g)),i)&g.take(range(len(g)-1),i))-p*p)/(p*(1-p)) for i in range(3)),np.bincount(nd.label(g)[0].ravel())[1:].max()/g.sum()])

from scipy.sparse import bsr_matrix
import torch as tt,time,gc
# Model constants in GPa, bulk/shear
kg={2:(21,7),3:(37,44),4:(35,18),5:(61.5,41.1),6:(56.9,28.6),7:(147,105),8:(18.5,22)}
def props(kg):
 return {i:(9*k*g/(3*k+g),(3*k-2*g)/(2*(3*k+g))) for i,(k,g) in kg.items()}
mat=props(kg)
def tensor(x,mt):
 # merge only across shared faces
 n=len(x);a=np.argwhere(x);m=len(a);c=fe.CORNERS
 grid=np.full(x.shape,-1,np.int32);grid[x>0]=np.arange(m)
 pair=[]
 for d in range(3):
  l=np.moveaxis(grid,d,0);u=l[:-1];v=l[1:];b=(u>=0)&(v>=0)
  pair.append((8*u[b,None]+np.flatnonzero(c[:,d]),8*v[b,None]+np.flatnonzero(1-c[:,d])))
 l,r=[np.vstack(s).ravel().astype(np.int32) for s in zip(*pair)]
 root=np.arange(m*8,dtype=np.int32)
 for _ in range(10):
  t=root.copy()
  np.minimum.at(root,l,t[r]);np.minimum.at(root,r,t[l]);root=root[root]
  if np.array_equal(root,t):break
 assert np.all(root[l]==root[r])
 reps,j=np.unique(root,return_inverse=True);j=j.reshape(-1,8);nn=len(reps)
 loc=a[reps//8]+c[reps%8]
 T=np.zeros((9,24,24))
 for i,p in mt.items():T[i]=sum(b.T@fe.cmat(*p)@b for b in fe.Q)/8
 # assemble 3x3 blocks
 ind,idx=np.unique((j[:,:,None]*nn+j[:,None,:]).ravel(),return_inverse=True)
 codes=x[x!=0]
 v=np.empty((len(ind),9))
 tbl=T.reshape(9,8,3,8,3).transpose(0,1,3,2,4).reshape(9,64,9)
 for i in range(9):v[:,i]=np.bincount(idx,weights=tbl[:,:,i][codes].ravel(),minlength=len(ind))
 ptr=np.r_[0,np.cumsum(np.bincount(ind//nn,minlength=nn))]
 A=bsr_matrix((v.reshape(-1,3,3),ind%nn,ptr),shape=(3*nn,3*nn)).tocsr()
 return A,loc,(3*j[:,:,None]+np.arange(3)).reshape(-1,24),T
def solve(x,mt=mat,axes=(0,1,2)):
 assert nd.label(x)[1]==1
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
 return np.array(es),np.array(us),max(errs)
def bounds(x,d,kk=kg):
 a=np.moveaxis(x,2-d,0);n=len(x)
 m=np.zeros(9);l=m.copy();p=np.full(9,np.inf)
 for i,(k,g) in kk.items():
  m[i]=k+4*g/3;l[i]=k-2*g/3;p[i]=(3*k+g)/(9*k*g)
 q=m[a].mean((1,2));lam=l[a].mean((1,2))
 # axial series and two identical lateral strains
 H=1/np.mean(1/q);b=np.mean(lam/q);D=np.mean(q+lam-2*lam**2/q)
 T=H*D/(D+2*H*b*b)
 bars=1/p[a].mean(0)
 return bars.mean(),T,bars

def valid(x,a,base):
 return ok(x) and span(x==0)==base[0] and np.all(abs(desc(x==0)-base[1])<=[.13]*3+[.25])

def test(e,ref,d):
 f=e/ref
 return 1-f[d],np.delete(np.maximum(f,1/f)-1,d).max()
def expand(x,k):
 return x.repeat(k,0).repeat(k,1).repeat(k,2)

def metric(e,a,d,t):
 g,h=test(np.array(e),np.array(a),int(d));z=max(abs(g-t)/.035,h/.05)
 return g,h,z,int(z<=1)

def dump(file,header,row):
 with open(file,'a') as f:
  if not f.tell():print(header.replace(' ',','),file=f)
  print(*row,sep=',',file=f)

def cleared(x,d):
 lab,N=nd.label(x);i=2-d
 keep=np.intersect1d(lab.take(0,i),lab.take(-1,i));keep=keep[keep>0]
 if len(keep)==0:return 0.,0.
 if len(keep)>1:
  z=fe.solve(x,mat,i,1e-6)
  return z['E_GPa'],max(z[l] for l in ('residual','energy_error','reaction_imbalance'))
 e,_,err=solve(x*(lab==keep[0]),axes=[d])
 return e[0],err
