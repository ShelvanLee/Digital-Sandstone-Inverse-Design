"""Conforming HEX8 voxels, small-strain isotropic elasticity, traction-free voxel voids."""
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg, spsolve, LinearOperator

CORNERS=np.array([[i,j,k] for i in range(2) for j in range(2) for k in range(2)])
def cmat(E,nu):
    G=E/(2*(1+nu))
    lam=E*nu/((1+nu)*(1-2*nu))
    C=np.diag([2*G]*3+[G]*3)
    C[:3,:3]+=lam
    return C
def strain_matrix(q):
    s=2*CORNERS-1
    g=np.array([s[:,i]*np.prod(1+s[:,[j for j in range(3) if j!=i]]*q[[j for j in range(3) if j!=i]],axis=1)/4 for i in range(3)]).T
    B=np.zeros((6,24))
    for i in range(3):B[i,i::3]=g[:,i]
    for row,(i,j) in enumerate(((0,1),(0,2),(1,2)),3):
        B[row,i::3]=g[:,j];B[row,j::3]=g[:,i]
    return B
Q=[strain_matrix(np.array(q)/np.sqrt(3)) for q in 2*CORNERS-1]
MID=strain_matrix(np.zeros(3))
def solve(labels,materials,axis,pitch,method='cg',bc='sliding',amp=1e-3,contact='face'):
    """Unit voxel operator in GPa; physical outputs m, Pa, N, J."""
    n=np.asarray(labels.shape)
    solid=labels!=0
    cc,_=ndimage.label(solid,ndimage.generate_binary_structure(3,1))
    lo=np.unique(cc.take(0,axis));hi=np.unique(cc.take(n[axis]-1,axis))
    groups=np.intersect1d(lo,hi);groups=groups[groups!=0]
    if not groups.size: return {'status':'NON_SPANNING','ignored_voxels':int(solid.sum())}
    keep=np.isin(cc,groups); xyz=np.argwhere(keep); code=labels[keep]
    nodes=xyz[:,None,:]+CORNERS[None,:,:]
    ids=np.ravel_multi_index(nodes.transpose(2,0,1),tuple(n+1))
    if contact=='legacy':
        un,inv=np.unique(ids,return_inverse=True)
        coords=np.array(np.unravel_index(un,tuple(n+1))).T
    else:
        element=np.full(tuple(n),-1,dtype=int)
        element[keep]=np.arange(len(xyz))
        occurrence=np.arange(8*len(xyz)).reshape(-1,8)
        links=[]
        for ax in range(3):
            low=[slice(None)]*3; high=low.copy()
            low[ax]=slice(None,-1); high[ax]=slice(1,None)
            a,b=element[tuple(low)],element[tuple(high)]
            both=(a>=0)&(b>=0)
            links.append((occurrence[a[both]][:,CORNERS[:,ax]==1].ravel(),
                          occurrence[b[both]][:,CORNERS[:,ax]==0].ravel()))
        left=np.concatenate([a for a,b in links]); right=np.concatenate([b for a,b in links])
        root=occurrence.ravel().copy()
        while True:
            prev=root.copy()
            np.minimum.at(root,left,prev[right])
            np.minimum.at(root,right,prev[left])
            root=root[root]
            if np.array_equal(root,prev):break
        reps,inv=np.unique(root,return_inverse=True)
        coords=nodes.reshape(-1,3)[reps]
    e=(3*inv.reshape(-1,8,1)+np.arange(3)).reshape(-1,24)
    size=3*len(coords)
    cs={int(k):cmat(*v) for k,v in materials.items()}
    kernels={int(k):sum(B.T@C@B for B in Q)/8 for k,C in cs.items()}
    entries=np.stack([kernels[int(a)] for a in code])
    K=coo_matrix((entries.ravel(),(np.repeat(e,24,axis=1).ravel(),np.tile(e,(1,24)).ravel())),shape=(size,size)).tocsr()
    del entries
    u=np.zeros(size); fixed=np.zeros(size,dtype=bool)
    bot=np.flatnonzero(coords[:,axis]==0);top=np.flatnonzero(coords[:,axis]==n[axis])
    fixed[3*np.r_[bot,top]+axis]=True
    u[3*top+axis]=-amp*n[axis]
    sides=[i for i in range(3) if i!=axis]
    if bc=='clamped':
        for i in sides:fixed[3*np.r_[bot,top]+i]=True
    else:
        components=cc[keep]
        for group in groups:
            own=np.unique(inv.reshape(-1,8)[components==group])
            face=own[coords[own,axis]==0]
            ref=face[0]
            fixed[3*ref+np.array(sides)]=True
            diff=np.abs(coords[face][:,sides]-coords[ref,sides])
            row,col=np.unravel_index(np.argmax(diff),diff.shape)
            if diff[row,col]==0: raise ArithmeticError('insufficient platen points')
            fixed[3*face[row]+sides[1-col]]=True
    free=~fixed
    A=K[free][:,free]; rhs=-(K[free]@u)
    if method=='direct': u[free]=spsolve(A,rhs); iterations=-1
    else:
        iterations=0
        def tap(_):
            nonlocal iterations
            iterations+=1
        diag=1/A.diagonal()
        uf,flag=cg(A,rhs,M=LinearOperator(A.shape,matvec=lambda x:diag*x),rtol=2e-11,maxiter=6000,callback=tap)
        if flag: raise ArithmeticError(f'CG flag {flag}')
        u[free]=uf
    assert np.isfinite(u).all()
    r=K@u
    force=abs(sum(r[3*top+axis]))
    efree=np.linalg.norm(r[free])/max(force,1e-30)
    tb=abs(sum(r[3*top+axis])+sum(r[3*bot+axis]))/max(force,1e-30)
    strain=u[e]@MID.T
    stress=np.empty_like(strain)
    for k,C in cs.items():
        ix=code==k; stress[ix]=strain[ix]@C.T
    tensor=np.empty((len(stress),3,3))
    for i in range(3):tensor[:,i,i]=stress[:,i]
    for col,(i,j) in enumerate(((0,1),(0,2),(1,2)),3):tensor[:,i,j]=tensor[:,j,i]=stress[:,col]
    princ=np.linalg.eigvalsh(tensor)
    vm=np.sqrt(.5*((princ[:,0]-princ[:,1])**2+(princ[:,1]-princ[:,2])**2+(princ[:,2]-princ[:,0])**2))
    energy=0.5*u@r
    eq=np.zeros(len(code))
    for B in Q:
        v=u[e]@B.T
        for k,C in cs.items():
            ix=code==k; eq[ix]+=np.einsum('ij,ij->i',v[ix]@C.T,v[ix])/16
    area=int(np.prod(n[sides])); mean=strain.mean(axis=0)
    return dict(status='OK',E_GPa=force/(area*amp),nu_1=mean[sides[0]]/amp,nu_2=mean[sides[1]]/amp,
                nu_transverse_axes=sides,residual=efree,reaction_imbalance=tb,
                symmetry=float(np.max(np.abs((K-K.T).data),initial=0))/float(np.max(np.abs(K.data))),
                energy_error=abs(eq.sum()-energy)/max(abs(energy),1e-30),
                top_force_N=-force*1e9*pitch**2,energy_J=energy*1e9*pitch**3,
                gross_axial_stress_Pa=-force/area*1e9,applied_strain=-amp,
                ignored_voxels=int(solid.sum()-keep.sum()),iterations=iterations,
                xyz=xyz,nodes=coords,displacement_m=u.reshape(-1,3)*pitch,
                reaction_N=r.reshape(-1,3)*1e9*pitch**2,stress_Pa=stress*1e9,strain=strain,
                vm_Pa=vm*1e9,principal_Pa=princ*1e9,energy_density=eq*1e9,
                solid_labels=code,active=keep)
