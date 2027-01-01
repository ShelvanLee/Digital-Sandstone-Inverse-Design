from common78 import *
def field(x,d):
 E,U,T,err=vector(x,axes=[d])
 g=np.zeros(x.shape);check=g.copy()
 for m in np.unique(x[x>0]):
  I=x==m;u=U[I];D=fe.cmat(*mat[m])
  check[I]=((u@T[m])*u).sum(1)
  for Q in fe.Q:
   strain=u@Q.T
   g[I]+=((strain@D)*strain).sum(1)/8
 err=max(err,abs(g.mean()/E-1),np.abs(check-g).sum()/(E*x.size))
 return E,g/x.size,err
def run(n):
 f=fine(n);a=expand(orig(n),2);ab=np.load(src/('pair_'+n+'.npz'))
 p=read('pairs2');rows=[]
 for d in range(3):
  A,U,e=field(a,d)
  assert abs(A/f.loc[n,cols[d]]-1)<1e-7
  masks=[]
  for t in ['high','low']:
   z=p[(p.name==n)&(p.d==d)&(p.type==t)].iloc[0]
   x=expand(ab[n+str(d)+t],2);X,V,y=field(x,d)
   I=(a>0)&(x==0);J=(a==0)&(x>0);C=(a==x)&(a>0)
   assert I.sum()==J.sum()==8*z.m and np.all((x==a)|I|J)
   masks.append((J,x[J],np.stack([np.moveaxis(x==i,2-d,0).sum((1,2)) for i in np.unique(a)])))
   r=U[I].sum()/A;s=V[J].sum()/A;ca=U[C].sum()/A;cx=V[C].sum()/A
   g=1-X/A;k=z.cap-r;v=z.cap-g-s
   error=max(e,y,abs(g-z.g),abs(ca-cx-k+v),abs(ca+r-1),abs(cx+s-X/A),abs(g-r+s-ca+cx))
   assert error<1.e-7 and min(r,s,k,v)>-1e-7
   rows.append([n,d,t,z.m,A,X,z.cap,g,r,s,k,v,ca,cx,ca-cx,error,sig(x)])
  assert all(np.array_equal(i,j) for i,j in zip(*masks))
 write(pd.DataFrame(rows,columns='name d type m A X cap g r s k v commonA commonX net error hash2'.split()),'energy_'+n)
if __name__=='__main__':
 for n in names:
  if not Path('energy_'+n+'.csv').exists():run(n)
  print(n,flush=True)
