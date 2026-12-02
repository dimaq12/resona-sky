import numpy as np, json, csv, os
from scipy import ndimage as ndi
from astropy.io import fits; from astropy.wcs import WCS
FD='forensic'; D=os.path.expanduser('~/forensic/data')
R=json.load(open(f'{FD}/darklens_results.json')); y0,x0=map(int,open(f'{FD}/smacs_crop.txt').read().split(',')[:2])
w90=WCS(fits.Header.fromfile(f'{FD}/smacs_sci_header.fits'))
J=json.load(open(f'{FD}/spec26_dark_regions.json')); Y0,Y1,X0,X1=J['F200W']['crop']
with fits.open(f'{D}/smacs_f200w_i2d.fits',memmap=True) as h: w2=WCS(h['SCI'].header)
im90=np.load('forensic_atlas/atlas_smacs.npz')['img'].astype(float); im2=np.load('forensic_atlas/smacs_f200w_crop.npy').astype(float)
rows=[r for r in csv.DictReader(open(f'{FD}/catalog_cache/smacs_simbad.csv')) if r['otype'] in('LeG','LeI')]
ra=np.array([float(r['ra']) for r in rows]); de=np.array([float(r['dec']) for r in rows])
cra,cde=w90.pixel_to_world_values(R['truth']['bcg']['yx'][1]+x0,R['truth']['bcg']['yx'][0]+y0)
lra,lde=w90.pixel_to_world_values(R['truth']['lens_centre']['yx'][1]+x0,R['truth']['lens_centre']['yx'][0]+y0)
def shapes(img,px,py,rad):
    wing=ndi.median_filter(img,size=int(6*rad)+1)          # smooth model of cluster-galaxy wings (arcs are thinner)
    hpimg=img-wing; out=[]
    yy,xx=np.mgrid[-rad:rad+1,-rad:rad+1]
    for X,Y in zip(px,py):
        iy,ix=int(round(Y)),int(round(X))
        if iy<rad or ix<rad or iy>=img.shape[0]-rad or ix>=img.shape[1]-rad: out.append(None); continue
        T=hpimg[iy-rad:iy+rad+1,ix-rad:ix+rad+1]; W=np.clip(T,0,None)*np.exp(-(yy**2+xx**2)/(2*(rad/2)**2))
        if W.sum()<=0: out.append(None); continue
        my,mx=(W*yy).sum()/W.sum(),(W*xx).sum()/W.sum(); qyy=(W*(yy-my)**2).sum(); qxx=(W*(xx-mx)**2).sum(); qxy=(W*(yy-my)*(xx-mx)).sum()
        T_=qxx+qyy; e1,e2=(qxx-qyy)/T_,2*qxy/T_; e=np.hypot(e1,e2); ab=np.sqrt((1+e)/max(1-e,1e-6))
        r50=float(np.sqrt(T_/W.sum()))
        out.append((e1,e2,float(ab),r50,float(W.sum())))
    return out
def tang(S,px,py,cx,cy):
    S=[s[:2] if s is not None else None for s in S]
    gt,gx=[],[]
    for s,X,Y in zip(S,px,py):
        if s is None: continue
        ph=np.arctan2(Y-cy,X-cx); gt.append(-(s[0]*np.cos(2*ph)+s[1]*np.sin(2*ph))); gx.append(-(s[1]*np.cos(2*ph)-s[0]*np.sin(2*ph)))
    gt,gx=np.array(gt),np.array(gx); rng=np.random.default_rng(0)
    E=np.array([s for s in S if s is not None]); P=np.array([(X,Y) for s,X,Y in zip(S,px,py) if s is not None]); ph=np.arctan2(P[:,1]-cy,P[:,0]-cx)
    nul=[]
    for _ in range(5000):
        psi=rng.uniform(0,np.pi,len(E)); c,s_=np.cos(2*psi),np.sin(2*psi); r1=E[:,0]*c-E[:,1]*s_; r2=E[:,0]*s_+E[:,1]*c
        nul.append(np.mean(-(r1*np.cos(2*ph)+r2*np.sin(2*ph))))
    nul=np.array(nul); return dict(n=len(gt),gt=float(gt.mean()),gx=float(gx.mean()),frac_tang=float((gt>0).mean()),p=float((np.sum(nul>=gt.mean())+1)/len(nul)))
res={}; names=[r['main_id'] for r in rows]
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
for nm,img,w,oy,ox,rad in (('F090W',im90,w90,y0,x0,8),('F200W',im2,w2,Y0,X0,4)):
    px,py=w.world_to_pixel_values(ra,de); px=px-ox; py=py-oy
    S=shapes(img,px,py,rad)
    res[nm]={}
    cxl,cyl=w.world_to_pixel_values(lra,lde); cxl-=ox; cyl-=oy
    el=[i for i,s in enumerate(S) if s is not None and (s[2]>=1.8 or s[3]*(2 if nm=='F200W' else 1)>=4)]
    co=[i for i,s in enumerate(S) if s is not None and i not in el]
    for part,idx in (('вытянутые дуги (a/b ≥ 1.8 или R50 ≥ 4 px)',el),('компактные узлы',co)):
        if len(idx)>=3: res[nm][part]=tang([S[i] for i in idx],px[idx],py[idx],float(cxl),float(cyl))
    top=sorted(el,key=lambda i:-S[i][2])[:15]; tab=[]
    for i in top:
        ph=np.arctan2(py[i]-cyl,px[i]-cxl); e1,e2=S[i][:2]
        tab.append(dict(name=names[i],ab=S[i][2],R50=S[i][3],gt=float(-(e1*np.cos(2*ph)+e2*np.sin(2*ph))),gx=float(-(e2*np.cos(2*ph)-e1*np.sin(2*ph)))))
    res[nm]['top15']=tab
    # sanity check: θ segments over the 10 brightest elongated arcs
    br=sorted(el,key=lambda i:-S[i][4])[:10]
    fig,ax=plt.subplots(2,5,figsize=(15,6.4),facecolor='#0f131c')
    for a_,i in zip(ax.ravel(),br):
        X,Y=int(px[i]),int(py[i]); h=int(5*rad); T=img[Y-h:Y+h,X-h:X+h]; lo,hi=np.percentile(T,[5,99.7])
        a_.imshow(np.arcsinh(10*np.clip((T-lo)/(hi-lo),0,1)),cmap='gray',origin='upper'); a_.axis('off')
        e1,e2=S[i][:2]; th=0.5*np.arctan2(e2,e1); L=2.2*rad
        a_.plot([h-L*np.cos(th),h+L*np.cos(th)],[h-L*np.sin(th),h+L*np.sin(th)],color='#ffc35a',lw=2.2)
        ph=np.arctan2(py[i]-cyl,px[i]-cxl); a_.plot([h,h+0.8*L*np.cos(ph+np.pi/2)],[h,h+0.8*L*np.sin(ph+np.pi/2)],color='#4ef39e',lw=1.2,ls='--')
        a_.set_title(f"{names[i][:26]}\na/b {S[i][2]:.1f} · γt {-(e1*np.cos(2*ph)+e2*np.sin(2*ph)):+.2f}",color='#e8eaf0',fontsize=8)
    fig.suptitle(f'{nm}: золотой отрезок — измеренная ось θ, зелёный пунктир — касательное направление к центру дуг',color='#e8eaf0',fontsize=10)
    fig.tight_layout(); fig.savefig(f'forensic_atlas/spec27_arcs_sanity_{nm}.png',dpi=110,facecolor='#0f131c'); plt.close(fig)
    for cn,(cr,cd) in (('BCG',(cra,cde)),('центр дуг',(lra,lde))):
        cx,cy=w.world_to_pixel_values(cr,cd); res[nm][cn]=tang(S,px,py,float(cx)-ox,float(cy)-oy)
json.dump(res,open(f'{FD}/spec26_arcs.json','w'),ensure_ascii=False,indent=1,default=float); print(json.dumps(res,ensure_ascii=False))
