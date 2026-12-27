from base import *
from scipy.ndimage import distance_transform_edt
def lattice(o,budget,w):
 # Sample at fixed metric pitch, use only the immutable polygon as support.
 lo=o[:,:2].min(0); hi=o[:,:2].max(0);a=cv2.contourArea(o[:,:2].astype('f'))
 pitch=(a/budget)**.5
 for _ in range(30):
  N=np.ceil((hi-lo)/pitch).astype(int)+2
  def inside(p):
   m=np.zeros(tuple(N[::-1]*6),'u1')
   cv2.fillPoly(m,[np.rint((p[:,:2]-lo)/pitch*6).astype('i')],1)
   return m[3::6,3::6].astype(bool)
  sel=inside(o);y,x=np.nonzero(sel)
  if len(x)<=budget:break
  pitch*=1.002
 assert .95*budget<len(x)<=budget
 xyz=np.c_[lo+(np.c_[x,y]+.5)*pitch,np.zeros(len(x))]
 glass=inside(w)[sel] if w is not None else np.zeros(len(x),bool)
 return xyz,pitch,glass
def sample(im,uv):
 x,y=uv.T;u=x.astype(int).clip(0,1918);v=y.astype(int).clip(0,1198)
 a=(x-u).astype('f')[:,None];b=(y-v).astype('f')[:,None]
 t=((1-a)*im[v,u]+a*im[v,u+1])*(1-b)+((1-a)*im[v+1,u]+a*im[v+1,u+1])*b
 t[(x<0)|(x>1919)|(y<0)|(y>1199)]=np.nan
 return t
def median_colors(xyz,c,M):
    col=np.stack([sample(photo(g),proj(v,M[g],xyz))for g,v in c.items()])/255.
    m=np.nanmedian(col,axis=0)if np.isnan(col).any() else np.median(col,axis=0)
    assert np.isfinite(m).all()
    return m
def make():
    c,q,M,r,o,_=geo()
    p0=o[:,:2].min(0);base,p,_=lattice(o,240000,None)
    rgb=median_colors(base,c,M)
    j,i=np.rint((base[:,:2]-p0)/p-.5).astype(int).T
    h,w=(i.max()//12+1)*12,(j.max()//12+1)*12
    valid=np.zeros((h,w),'u1');valid[i,j]=1
    tile=np.zeros((h,w,3),'f');tile[i,j]=rgb
    nearest=distance_transform_edt(1-valid,return_distances=False,return_indices=True)
    tile=tile[tuple(nearest)]
    tex=cv2.GaussianBlur(tile,(3,3),.65)
    dx,dy=[cv2.Scharr(tex,-1,u,v)/32 for u,v in [(1,0),(0,1)]]
    strength=np.sqrt(np.mean(dx*dx+dy*dy,2))
    # Contrast across several RGB channels and proximity to the silhouette. No masks from scoring.
    rim=(valid-cv2.erode(valid,np.ones((3,3),'u1'),borderType=cv2.BORDER_CONSTANT,borderValue=0)).astype(bool)
    def savegrid(name,x,step,color,n,**stats):
        assert n*950<=len(x)<=n*1000 and len(np.unique(x,axis=0))==len(x) and np.isfinite(color).all()
        f=Path('inputs/grids')/(name+'.npz')
        np.savez(f,xyz=x,pitch=step,color=color)
        put(f.with_suffix('.json'),dict(name=name,count=len(x),budget=n*1000,pitch_min=min(step),pitch_max=max(step),sha=sha(f),**stats))
        print(name,len(x),stats,flush=True)
    savegrid('U240',base,np.full(len(base),p),rgb,240)
    cv2.imwrite('inputs/grids/median.png',(tile[:,:,::-1]*valid[:,:,None]*255+.5).astype('u1'))
    for b,d in [(40,4),(15,6)]:
        uni,s,_=lattice(o,b*1000,None)
        savegrid('U'+str(b),uni,np.full(len(uni),s),median_colors(uni,c,M),b)
        coarse=(i//d)*(w//d)+j//d
        ix,group,count=np.unique(coarse,return_inverse=True,return_counts=True)
        group=group.ravel()
        def pool_max(z):
            v=np.zeros(len(ix));np.maximum.at(v,group,z[i,j]);return v
        maxv=pool_max(strength);avg=np.bincount(group,weights=strength[i,j])/count
        edge=pool_max(rim)>0
        rank=.65*maxv+.35*avg+.045*edge
        # Always refine clipped tiles whose coarse center would leave the support.
        cx=ix%(w//d)*d+d/2;cy=ix//(w//d)*d+d/2
        must=~valid[cy.astype(int),cx.astype(int)].astype(bool)
        rank[must]=np.inf
        order=np.argsort(-rank,kind='stable')
        use=np.zeros(len(ix),bool)
        take=np.cumsum(count[order]-1)+len(ix)<=b*1000
        use[order[take]]=True
        assert use[must].all()
        fine=use[group];xy=p0+np.c_[cx[~use],cy[~use]]*p
        rem=np.c_[xy,np.zeros(len(xy))]
        x=np.vstack([base[fine],rem]);step=np.r_[np.full(fine.sum(),p),np.full(len(rem),p*d)]
        color=np.vstack([rgb[fine],median_colors(rem,c,M)])
        savegrid('A'+str(b),x,step,color,b,ratio=d,coarse=len(rem),subdivided=int(use.sum()),fine=int(fine.sum()),border_cells=int(edge.sum()),border_refined=int(use[edge].sum()))
        vis=np.zeros((h,w,3),'u1');vis[i,j]=np.where(fine[:,None],[50,194,252],[75,60,45]);cv2.imwrite(f'inputs/grids/A{b}.png',vis)
if __name__=='__main__':
    guard('grid','grid')
    Path('inputs/grids').mkdir()
    make()
