import sys,os
from pathlib import Path
src=Path.cwd()

from design import solve,valid,span,desc,ok,stepchoice,metric,expand,nd,np,pd,fe,mat
from fields77 import vector
import hashlib
def read(file):
 return pd.read_csv(src/(file+'.csv'),float_precision='round_trip')
names=sorted(read('pairs').name.unique())
def orig(n):return np.load(src/('img_'+n[:-1]+'.npz'))[n]
def sig(x):return hashlib.sha256(x.tobytes()).hexdigest()
def fine(n):
 f=read('fine_'+n)
 return f[f.k==2].set_index('key')
cols=['Ex','Ey','Ez']
def write(df,name):df.to_csv(name+'.csv',index=False,float_format='%.17g')
