from pathlib import Path
import numpy as np,pandas as pd
s=Path(__file__).resolve().parent
(s/'fig').mkdir(exist_ok=True)
def t(i,f):return pd.read_csv(s/(f+'.csv'))
p=t(78,'paired');a=t(78,'tasks');pk=t(77,'Parker_Z')
order=['B','C','L','BSG','BUG','Parker']
names=[i+str(j) for i in order for j in (1,4)]
db=np.load(s/'Specimens.npz')
def ref(n):return db[n]
def pair(n,d,h):return db[n+'_'+'XYZ'[d]+'_'+h]
arm=pair
def data(i,k):return {'target'+str(z):db['Parker1_Z_target'+str(z)] for z in [10,20,30]}
def pts(i):
 w=t(77,'points').set_index('key')
 b=w[w.index.str.startswith(str(i)+'a')][list('XYZ')]
 return b/b.loc[str(i)+'a33220000']

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch,Rectangle
from matplotlib.lines import Line2D
ink='#132f43';blue='#235d88';teal='#057e76';orange='#cd5024';gray='#bccdd6';pore='#f9fbfc';rule='#dce4e8'
mpl.rcParams.update({'font.family':'Arial','font.size':9.4,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#6c8490','axes.labelcolor':ink,'axes.titlelocation':'left','axes.titleweight':'bold','axes.titlesize':10,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'xtick.labelsize':8.6,'ytick.labelsize':8.6,'axes.axisbelow':True,'axes.linewidth':.8,'xtick.major.size':3,'ytick.major.size':3,'legend.frameon':False,'pdf.fonttype':42})
def save(i):
 for ext,dpi in [('pdf',360),('png',370),('jpg',111)]:
  plt.savefig(s/'fig'/f'Fig{i}.{ext}',dpi=dpi,bbox_inches='tight',pad_inches=.065,facecolor='white')
 plt.close()
def section(ax,A,B,k,label):
 c=np.where(A>0,1,0)
 if B is not None:c[(B>0)&(A==0)]=3;c[(B==0)&(A>0)]=2
 ax.imshow(c[k],vmin=0,vmax=3,cmap=ListedColormap([pore,gray,orange,teal]),interpolation='nearest')
 ax.set_xticks([]);ax.set_yticks([])
 for sp in ax.spines.values():sp.set_visible(True)
 ax.set_title(label,pad=6)
 ax.add_patch(Rectangle((1.5,1.5),12,12,edgecolor=ink,lw=.65,ls='--',fc='none'))
def swatches(fig,top):
 fig.legend(handles=[Patch(fc=c,ec=ink,lw=.4,label=l) for c,l in zip([pore,gray,orange,teal],['Pore','Solid','Removed','Filled'])],ncol=4,loc='upper center',bbox_to_anchor=(.5,top),borderaxespad=0)
A=ref('Parker1');hh=pair('Parker1',2,'high');ll=pair('Parker1',2,'low')
e=t(78,'endpoints').query('name=="Parker1" and d==2').set_index('type').loc[['high','low']]
fig=plt.figure(figsize=(7.4,4.52))
for j,(B,title) in enumerate(zip([None,hh,ll],['a   Original, layer 9','b   High score','c   Low score'])):
 ax=fig.add_axes([.058+.321*j,.565,.24,.374]);section(ax,A,B,9,title)
swatches(fig,.54)
ax=fig.add_axes([.062,.115,.425,.265])
ax.set_title('d   Removals and fills in both designs',pad=8,fontsize=9.5)
ax.bar(np.arange(16)-.18,((A>0)&(hh==0)).sum((1,2)),width=.36,color=orange)
ax.bar(np.arange(16)+.18,((A==0)&(hh>0)).sum((1,2)),width=.36,color=teal)
ax.set(ylabel='Voxels',xticks=[0,2,4,6,8,9,10,12,15],yticks=[0,3,6,9,12],xlabel='Layer normal to Z',xlim=(-.6,15.6));ax.grid(axis='y',color=rule);ax.axvspan(8.5,9.5,color=ink,alpha=.09)
ax=fig.add_axes([.592,.115,.396,.265])
ax.set_title('e   Energy share and modulus reduction',pad=8,fontsize=9.5)
for i,key in enumerate(['r','g']):
 xi=np.arange(2)+(i-.5)*.35
 vals=e[key].to_numpy()*100
 ax.bar(xi,vals,.35,color=[blue,teal][i],label=['Energy at sites removed','Modulus reduction'][i])
 for xx,yy in zip(xi,vals):ax.text(xx,yy+.48,f'{yy:.2f}',ha='center',fontsize=8.5)
ax.set(xticks=[0,1],xticklabels=['High score','Low score'],ylabel='Fraction (%)',ylim=(0,18),yticks=[0,5,10,15],xlim=(-.44,1.52))
ax.legend(loc='upper right',fontsize=8,handlelength=1.15,handletextpad=.4,borderaxespad=.05)
ax.grid(axis='y',color=rule)
save(1)
P=p.set_index(['name','d']).reindex(pd.MultiIndex.from_product([names,range(3)])).reset_index()
fig,axes=plt.subplots(2,1,figsize=(7.3,5.10),sharex=True,gridspec_kw={'hspace':.36,'height_ratios':[1.12,1]})
idx=np.arange(36);ax=axes[0];ax.bar(idx,P.direct2*100,color=blue,label='Exchanged material');ax.bar(idx,P.rest2*100,bottom=P.direct2*100,color=teal,label='Retained skeleton',hatch='///',edgecolor='white',lw=.25)
ax.legend(loc='upper center',bbox_to_anchor=(.54,1.025),ncol=2);ax.set(ylabel='Reduction difference (pp)',ylim=(0,18.3),yticks=[0,4,8,12,16]);ax.set_title('a   Difference in modulus reduction between matched designs')
ax=axes[1];ax.axhline(50,c=ink,ls='--',lw=.85)
ax.set_title('b   Contribution of the retained skeleton')
for i,r in P.iterrows():
 c=orange if r.flip else ink
 ax.plot([i,i],[r.ratio1*100,r.ratio2*100],color=c,lw=1.35);ax.scatter(i,r.ratio1*100,s=23,fc='white',ec=c,zorder=4);ax.scatter(i,r.ratio2*100,s=14,c=c,marker='D',zorder=5)
ax.set(xticks=idx,xticklabels=list('XYZ')*12,ylabel='Share (%)',ylim=(20,92),yticks=[20,40,60,80])
ax.legend(handles=[Line2D([],[],label=l,color=c,marker=m,mfc=b,ls='') for l,c,m,b in [('Native',ink,'o','white'),('Refined',ink,'D',ink),('Crosses 50%',orange,'D',orange)]],ncol=3,loc='upper right',bbox_to_anchor=(1.02,1.255),columnspacing=.8,handletextpad=.2,fontsize=8)
for ax in axes:
 ax.set_xlim(-.6,35.6);ax.grid(axis='y',color=rule)
 for j in range(12):
  if j%2==0:ax.axvspan(j*3-.5,j*3+2.5,color=blue,alpha=.055)
for j,n in enumerate(names):axes[1].text(j*3+1,-.21,n.replace('Parker','P'),ha='center',transform=axes[1].get_xaxis_transform(),fontsize=9,weight='bold')
share=100*P.rest2.sum()/P.g2.sum()
count=(P.rest2>P.direct2).sum()
byrock=P.groupby('core')[['rest2','g2']].sum()
assert (byrock.rest2>byrock.g2*.5).all()
axes[1].text(0,-.42,f'Refined mesh     Retained share  {share:.1f}% overall      Above 50% in {count} of {len(P)} pairs and each of six images',transform=axes[1].transAxes,fontsize=9.05,weight='bold',color=teal)
save(2)
fig=plt.figure(figsize=(7.45,4.42))
con=np.load(s/'Controls.npz')
axes=[]
for i in range(2):
 left=.075+i*.50
 x=con[str(i)+'a33220000']
 fig.text(left,.958,['a   Family I, Z loading','b   Family II, Y loading'][i],weight='bold',fontsize=10)
 for j in range(5):
  ax=fig.add_axes([left+j*.079,.778,.073,.131])
  ax.imshow(np.where(x[j]==3,2,np.where(x[j]==2,1,0)),cmap=ListedColormap([pore,'#dd9b39',blue]),vmin=0,vmax=2,interpolation='nearest')
  ax.set(xticks=[],yticks=[])
  for v in ax.spines.values():v.set_visible(True)
  ax.set_title(str(j),loc='center',fontsize=8,pad=1.3)
 axes.append(fig.add_axes([left,.12,.39,.51]))
fig.legend(handles=[Patch(fc=c,ec=ink,lw=.5,label=l) for c,l in zip([pore,'#dd9b39',blue],['Pore','Compliant solid','Quartz'])],ncol=3,loc='center',bbox_to_anchor=(.52,.715),fontsize=9)
for i,ax in enumerate(axes):
 r=pts(i);d='ZY'[i];g=100*(1-r[d]);m=r.drop(columns=d);h=(np.maximum(m,1/m).max(axis=1)-1)*100

 ax.set_xlabel('Modulus reduction (%)');ax.set_ylabel('Transverse deviation h (%)')
 ax.axhspan(0,5,color=teal,alpha=.10)
 ax.axhline(5,color=teal,lw=1,ls='--')
 l,u=[(9.5,16.5),(4.5,11.5)][i];ax.axvspan(l,u,color=orange,alpha=.1)
 ax.add_patch(Rectangle((l,0),u-l,5,fc='none',ec=orange,lw=1.3));use=(g>=0) if not i else (g>-1000);ax.scatter(g[use],h[use],s=16,c=blue,lw=.4,ec='white',alpha=.88)
 if i:ax.set_yscale('symlog',linthresh=5);ax.set_yticks([0,2,5,10,20,50,100],['0','2','5','10','20','50','100'])
 ax.set_ylim(*[(-.3,6.8),(-.4,118)][i]);ax.set_xlim([(-.7,19),(-2.7,13)][i])
 ax.text((l+u)/2,[5.55,7][i],['13% target','8% target'][i],color=orange,ha='center',weight='bold',fontsize=8.5)
save(3)
fig,ax=plt.subplots(figsize=(7.25,2.9))
for j,n in enumerate(names):
 for d in range(3):
  for i,g in enumerate('ABCD'):
   y=3-i;x=3*j+d;r=a[(a.group==g)&(a.d==d)&(a.name==n)].iloc[0]
   if r.hit:c=teal;label='•'
   elif not r.maxm:c='#c8cdd0';label='×'
   elif r.fail_h and r.fail_g:c='#eab98f';label='2'
   elif r.fail_h:c='#dfecf4';label='T'
   else:c='#fbe6d5';label='L'
   ax.add_patch(Rectangle((x-.485,y-.46),.97,.92,color=c,lw=0));ax.text(x,y,label,ha='center',va='center',fontsize=9,color=('white' if r.hit else ink),weight='bold')
 ax.text(j*3+1,3.69,n.replace('Parker','P'),weight='bold',ha='center')
 if j:ax.axvline(j*3-.5,color=ink,lw=1 if j==6 else .55)
for sp in ax.spines.values():sp.set_visible(False)
ax.set(yticks=[3,2,1,0],yticklabels=['']*4,xticks=idx,xticklabels=list('XYZ')*12,ylim=(-.5,3.5),xlim=(-.5,35.5));ax.tick_params(length=0)
ax.axhline(1.5,color=ink,lw=1)
for pos,lab in [(-12.5,'Group'),(-8.0,'Score'),(-3.2,'Layers'),(37.7,'Pass')]:
 ax.text(pos,3.69,lab,ha='center',weight='bold')
for j,g in enumerate('ABCD'):
 for pos,lab in [(-12.5,g),(-8.,'Axial' if j%2==0 else 'Contrast'),(-3.2,'2–13' if j<2 else '3–12')]:
  ax.text(pos,3-j,lab,ha='center',va='center',weight='bold' if pos<-10 else 'normal')
for j,n in enumerate(a.groupby('group').hit.sum().loc[list('ABCD')]):ax.text(37.7,3-j,str(n)+'/36',ha='center',va='center',weight='bold')
ax.text(.35,-.25,'•  Met target      L  Drop too small      T  Transverse limit exceeded      2  Both failed      ×  No candidate',transform=ax.transAxes,ha='center')
fig.set_size_inches(7.94,2.12);save(4)
fig,axes=plt.subplots(1,3,figsize=(7.3,3.06),sharey=True,gridspec_kw={'wspace':.16})
for j,(n,d) in enumerate([('BUG1',1),('B1',0),('Parker1',2)]):
 ax=axes[j];A=ref(n)
 for k,g in enumerate('AC'):
  B=arm(n,d,g);h=np.moveaxis((A>0)&(B==0),2-d,0).sum((1,2))
  ax.bar(np.arange(16)+(-.19 if k==0 else .19),h,width=.38,color=[blue,orange][k],label=['A   Layers 2–13','C   Layers 3–12'][k])
 ax.set(xticks=[0,2,4,6,8,10,12,15],xlim=(-.5,15.5),ylim=(0,58),xlabel='Axial layer')
 ax.set_title(['a   BUG1, Y','b   B1, X','c   P1, Z'][j]);ax.grid(axis='y',color=rule)
 ax.set_yticks([0,10,20,30,40])
 for k,g in enumerate('AC'):
  r=a[(a.name==n)&(a.d==d)&(a.group==g)].iloc[0]
  ax.text(.04,.93-k*.102,f"{g}   {100*r.g:.2f}%   "+('pass' if r.hit else 'below target'),color=[blue,orange][k],weight='bold',fontsize=8.6,ha='left',va='center',transform=ax.transAxes)
axes[0].set_ylabel('Removed voxels');fig.legend(*axes[2].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.185),ncol=2,fontsize=9)
save(5)
A=ref('Parker1')
fig=plt.figure(figsize=(7.32,6.24))
u=pk[pk.k==4].sort_values('target')
for j,z in enumerate([0,10,20,30]):
 for row,layer in enumerate([9,4]):
  ax=fig.add_axes([.075+.231*j,.71-row*.255,.205,.237])
  section(ax,A,db['Parker1_Z_target'+str(z)] if z else None,layer,'')
  if row==0:ax.set_title(('Original' if not z else f'{z}% target')+'\n'+('No transfers' if not z else str(int(u.iloc[j].m))+' transfers'),fontsize=9.5,loc='center',pad=5)
  if j==0:ax.set_ylabel('Layer '+str(layer),weight='bold',labelpad=9)
swatches(fig,.448)
ax=fig.add_axes([.095,.086,.866,.283]);u=pk[pk.k==4].sort_values('target');x=np.arange(4)
z0=u.Ez.iloc[0]
for j,k in enumerate('XYZ'):
 vals=u['E'+k.lower()].values
 ax.plot(x,vals,marker='osD'[j],color=[teal,blue,orange][j],label=k,ls='none',ms=6.5)
for j,r in enumerate(u.itertuples()):
 if j:
  ax.errorbar(j+.14,z0*(1-r.target/100),yerr=z0*.035,fmt='_',capsize=3,color=ink,ms=10,lw=1.12,label='Z target and tolerance' if j==1 else None)
  ax.text(j-.02,r.Ez-1.45,f'−{r.g*100:.2f}%',ha='right',va='top',color=orange,weight='bold',fontsize=8.9)
ax.set(ylabel='Apparent modulus (GPa)',xticks=x,xticklabels=['Original','10%','20%','30%'],ylim=(17.7,46),xlim=(-.16,3.29),yticks=range(20,46,5),xlabel='Target reduction in the Z modulus')
ax.grid(axis='y',color=rule);ax.legend(loc='center',ncol=4,bbox_to_anchor=(.5,1.103),fontsize=9.2)
save(6)
