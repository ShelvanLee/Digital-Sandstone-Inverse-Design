from base import *
def run(n):
 a=np.load('img_'+n[:-1]+'.npz')[n]
 f=pd.read_csv('fine_'+n+'.csv')
 ef=f[(f.key==n)&(f.k==2)][['Ex','Ey','Ez']].to_numpy()[0]
 q=pd.read_csv('pairs2.csv')
 if not (q.name==n).any():
  arr=np.load('pair_'+n+'.npz')
  for d,typ in product(range(3),['high','low']):
   x=arr[n+str(d)+typ];m=((a>0)&(x==0)).sum()
   b,_,err=solve(expand(x,2))
   core=np.where(x==a,x,0);l,er=cleared(expand(core,2),d)
   dump('pairs2.csv','name d type m g h loss hit cap',[n,d,typ,m,*metric(b,ef,d,.1),1-l/ef[d]])
 print(n,flush=True)
if __name__=='__main__':
 for n in ['L4','C4','B4','BSG1','BSG4','BUG1','BUG4','Parker1','Parker4']:run(n)
