from common78 import *
def generate(a,u,d,arm):
 axis=2-d;p=np.indices(a.shape);z=p[axis]
 mask=(p.min(0)>=2)&(p.max(0)<14)
 h=u[d] if arm in 'AC' else 1.5*u[d]-.5*u.sum(0)
 b=3 if arm in 'CD' else 2
 mask&=(z>=b)&(z<16-b)
 area=np.moveaxis(a>0,axis,0).mean((1,2))
 score=np.moveaxis(np.maximum(h,0)*mask,axis,0).sum((1,2))/(area+.01)**2
 s=b+np.argmax(score[b:16-b])
 bias=(z==s)*4.+(abs(z-s)==1)*.25
 adj=nd.generate_binary_structure(3,1);adj[1,1,1]=False
 cnt=nd.convolve((a>0)*1.,adj,mode='constant')
 w=nd.convolve(h,adj,mode='constant')/np.maximum(cnt,1)
 ix=np.flatnonzero(mask&(a>0));iy=np.flatnonzero(mask&(a==0)&(cnt>0))
 ix=ix[np.argsort(-(h+bias).ravel()[ix])];iy=iy[np.argsort((w+bias).ravel()[iy])]
 base=span(a==0),desc(a==0);x=a.copy();path=[a];i=j=0
 while i<len(ix) and j<len(iy) and len(path)<=96:
  y=x.copy();y.flat[iy[j]]=x.flat[ix[i]];y.flat[ix[i]]=0
  if valid(y,a,base):
   path.append(y);x=y;i+=1;j+=1
  else:
   test=x.copy();test.flat[ix[i]]=0
   if not ok(test) or span(test==0)!=base[0]:i+=1
   else:j+=1
 return path,s
def run(n):
 a=orig(n);maps=np.load(src/('maps_'+n+'.npz'));f=read('eval_'+n);ff=fine(n)
 e0,u,er=solve(a);e=f.loc[f.d==-1,cols].values[0];ref=ff.loc[n,cols].to_numpy()
 assert np.max(abs(e0/e-1))<1e-7 and np.array_equal(a,maps[n])
 ids={k:sig(maps[k]) for k in maps.files}
 db={};stored={'original':a};out=[];calls=[]
 for t in f.itertuples():db[1,ids[t.key]]=(np.array([t.Ex,t.Ey,t.Ez]),t.error,'R77')
 for key,row in ff.iterrows():db[2,ids[key]]=(row[cols].to_numpy(),row.err,'R77')
 def feval(k,x):
  idx=(k,sig(x))
  if idx not in db:
   value,_,err=solve(x if k==1 else expand(x,k))
   db[idx]=value,err,'R78'
   return value,err,'new'
  return db[idx]
 for d in range(3):
  for group in 'BACD':
   path,s=generate(a,u,d,group);M=len(path)-1
   visited={0:np.ones(3)};queue=list(dict.fromkeys([min(24,M),M]))
   steps=[];target=f[(f.d==d)&(f.method=='feedback')]
   for j in range(1,7):
    m=queue.pop(0) if queue else stepchoice(visited,M,.1)
    if not m:break
    x=path[m];key=group+str(d)+'_'+str(j);stored[key]=x
    value,err,source=feval(1,x)
    if group=='B':
     t=target[target.j==j].iloc[0]
     assert m==t.m and sig(x)==ids[t.key]
    g,h,loss,hit=metric(value,e,d,.10)
    visited[m]=np.roll(value/e,-d)
    calls.append([n,d,group,j,m,key,*value,g,h,loss,hit,source,err,sig(x)])
    steps.append((loss,j,m,key,g,h,hit))
   if group=='B':assert len(steps)==len(target)
   base=[n,d,group,s,M,len(steps)*3]
   if not steps:
    out.append(base+['-',0,0,np.nan,np.nan,np.inf,0,np.nan,np.nan,np.inf,0]+[np.nan]*8+['none',0,'-'])
    continue
   loss,j,m,key,g,h,hit=min(steps);x=path[m]
   v2,err,source=feval(2,x);g2,h2,l2,t2=metric(v2,ref,d,.1)
   loc=np.argwhere((a>0)&(x==0))[:,2-d]
   frac=np.bincount(loc,minlength=16)/m
   out.append(base+[key,m,j,g,h,loss,hit,g2,h2,l2,t2,*v2,frac.max(),frac[2]+frac[13],frac[3]+frac[12],frac[s],np.minimum(loc,15-loc).mean(),source,err,sig(x)])
 np.savez_compressed('trial_'+n+'.npz',**stored)
 write(pd.DataFrame(calls,columns='name d group j m key Ex Ey Ez g h loss hit source error hash'.split()),'calls_'+n)
 write(pd.DataFrame(out,columns='name d group layer maxm cost key m j g1 h1 loss1 hit1 g h loss hit Ex Ey Ez peak end nextEdge atLayer distance source error hash'.split()),'case_'+n)
if __name__=='__main__':
 for n in names:
  if not Path('case_'+n+'.csv').exists():run(n)
  print('done',n,flush=True)
