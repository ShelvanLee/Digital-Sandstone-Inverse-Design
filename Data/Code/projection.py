from base import *
from fields77 import vector
def run(n):
 a=np.load('img_'+n[:-1]+'.npz')[n];pairs=np.load('pair_'+n+'.npz')
 for d in range(3):
  A,U,T,er=vector(a,axes=[d])
  def product(x,r,s):
   total=0.
   for m in np.unique(x[x>0]):
    # integrate at the eight Gaussian points, no stiffness subtraction
    D=fe.cmat(*mat[m]);p=r[x==m];q=s[x==m]
    for b in fe.Q:total+=((p@b.T@D)*(q@b.T)).sum()/8
   return total/(a.size*A)
  for mode in ['high','low']:
   x=pairs[n+str(d)+mode];c=np.where(x==a,a,0)
   E,V,_,ey=vector(x,axes=[d]);L,W,_,ec=vector(c,axes=[d])
   r=product(a-c,U,U);s=product(x-c,V,V);k=product(c,U-W,U-W);v=product(c,V-W,V-W)
   err=max(abs(product(c,W,U-W)),abs(product(c,W,V-W)),abs(1-E/A-r-k+s+v),abs(1-L/A-r-k),abs((E-L)/A-s-v))
   assert err<1e-7
   dump('projection.csv','name d type r s k v error solver',[n,d,mode,r,s,k,v,err,max(er,ey,ec)])
 print(n,flush=True)
if __name__=='__main__':
 for n in sys.argv[1:]:run(n)
