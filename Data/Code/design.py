from base import *
modes=['random','layer','axial','multi','biased','feedback','region']
def genpath(a,u,d,mode,b=2,lim=96,allow=None,seed=771):
 n=len(a);axis=2-d
 p=np.indices(a.shape);mask=(p.min(0)>=b)&(p.max(0)<n-b)
 if allow is None:allow=mask
 r=np.random.default_rng(seed+d)
 adj=nd.generate_binary_structure(3,1);adj[1,1,1]=False
 cnt=nd.convolve((a>0)*1.,adj,mode='constant')
 h=1.5*u[d]-.5*u.sum(0)
 area=np.moveaxis(a>0,axis,0).mean((1,2))
 score=np.moveaxis(np.maximum(h,0)*mask,axis,0).sum((1,2))/(area+.01)**2
 bias=0.
 if mode=='axial':h=u[d]
 if mode in ['layer','random']:h=r.random(a.shape)
 if mode in ['biased','layer','region','feedback']:
  s=b+np.argmax((-area if mode=='layer' else score)[b:n-b])
  bias=(p[axis]==s)*4.+(abs(p[axis]-s)==1)*.25
 w=nd.convolve(h,adj,mode='constant')/np.maximum(cnt,1)
 if mode in ['layer','random']:w=r.random(a.shape)
 ix=np.flatnonzero(mask&allow&(a>0));iy=np.flatnonzero(mask&(a==0)&(cnt>0))
 ix=ix[np.argsort(-(h+bias).ravel()[ix])];iy=iy[np.argsort((w+bias).ravel()[iy])]
 x=a.copy();base=span(a==0),desc(a==0);path=[a]
 i=j=0
 while i<len(ix) and j<len(iy) and len(path)<=lim:
  y=x.copy();y.flat[iy[j]]=x.flat[ix[i]];y.flat[ix[i]]=0
  if valid(y,a,base):
   x=y;path.append(x);i+=1;j+=1
  else:
   check=x.copy();check.flat[ix[i]]=0
   if not ok(check) or span(check==0)!=base[0]:i+=1
   else:j+=1
 return path
def stepchoice(records,M,t):
 # Three-direction finite secants for adjacent points on the same discrete path
 visited=sorted(records);choices=[]
 for i,j in zip(visited,visited[1:]):
  if i+1>=j:continue
  for m in range(i+1,j):
   y=records[i]+(records[j]-records[i])*((m-i)/(j-i))
   loss=max(abs(1-y[0]-t)/.035,(np.maximum(y[1:],1/y[1:]).max()-1)/.05)
   choices.append((loss,m))
 if not choices:return None
 return min(choices)[1]
def run(name):
 a=np.load('img_'+name[:-1]+'.npz')[name]
 st=time.time();e,u,er=solve(a);start=time.time()-st
 file='eval_'+name+'.csv';head='name d method j m cost key g h loss hit Ex Ey Ez error seconds'
 dump(file,head,[name,-1,'ref',0,0,3,name,0,0,0,0,*e,er,start])
 maps={name:a};t=.1;memo={a.tobytes():(name,e,er,start)};mt=[]
 for d in range(3):
  for mode in modes:
   st=time.time();cost=0
   if mode=='region':
    masks=[];zones=[]
    # Two equal-count sets of original solids, defined before constructing exchanges
    p=np.indices(a.shape);mask=(p.min(0)>=2)&(p.max(0)<14)&(a>0)
    h=1.5*u[d]-.5*u.sum(0)
    for r,k in enumerate([h,u[d]]):
     ix=np.flatnonzero(mask);idx=ix[np.argsort(-k.ravel()[ix])[:136]]
     reg=np.zeros_like(mask);reg.flat[idx]=True
     low=a.copy();low[reg]=0
     z,err=cleared(low,d);cost+=1
     dump('probes_'+name+'.csv','name d r low ref cap error',[name,d,r,z,e[d],1-z/e[d],err])
     if z/e[d]<=.935+1e-8:zones.append((z,r,reg))
    if not zones:
     mt.append([name,d,mode,cost,0,time.time()-st]);continue
    path=genpath(a,u,d,mode,allow=min(zones)[2])
   else:path=genpath(a,u,d,mode)
   M=len(path)-1; elapsed=time.time()-st
   if M==0:mt.append([name,d,mode,cost,M,elapsed]);continue
   rec={0:np.ones(3)}; fixed=[8,16,26,40,64,96]
   if mode in ['feedback','region']:fixed=[24,96]
   fixed=list(dict.fromkeys(min(x,M) for x in fixed));j=0
   while cost+3<=18:
    m=fixed.pop(0) if fixed else (stepchoice(rec,M,t) if mode in ['feedback','region'] else None)
    if m is None:break
    x=path[m];cost+=3;j+=1
    if x.tobytes() not in memo:
     key=name+'_'+str(len(maps));maps[key]=x
     ts=time.time();b,_,err=solve(x)
     memo[x.tobytes()]=(key,b,err,time.time()-ts)
    key,b,err,dt=memo[x.tobytes()]
    rec[m]=np.roll(b/e,-d)
    dump(file,head,[name,d,mode,j,m,cost,key,*metric(b,e,d,t),*b,err,dt])
   mt.append([name,d,mode,cost,M,elapsed])
  print(name,d,len(maps),flush=True)
 pd.DataFrame(mt,columns='name d method cost length build'.split()).to_csv('time_'+name+'.csv',index=False)
 np.savez_compressed('maps_'+name+'.npz',**maps)
if __name__=='__main__':
 for n in sys.argv[1:]:
  if not Path('eval_'+n+'.csv').exists():run(n)
