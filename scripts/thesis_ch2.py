"""Generate Chapter 2 teaching figures from expert labels and analytic examples."""
from pathlib import Path
import json
import sys
import os
os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE','1')
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Polygon, Ellipse
from matplotlib import font_manager, patheffects
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from generate_figures import SOURCE_PX_PER_UM
from src.data.labelme_loader import load_all_annotations,load_image_from_labelme,load_labelme_json
out=ROOT/'Thesis/sekiller'
raw=ROOT/'data/raw'
meta=json.loads((ROOT/'data/processed/grain_metadata.json').read_text())
ann=load_all_annotations(raw,filter_classes=True)
font=Path('/System/Library/Fonts/Supplemental/Times New Roman.ttf')
if font.exists(): font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':'Times New Roman' if font.exists() else 'DejaVu Serif',
    'font.size':12,'pdf.fonttype':42,'mathtext.fontset':'stix'})
ink,blue,rust,light,gold='#192d40','#116c73','#a44d27','#e3f2ef','#ffc454'
def save(fig,key):
    if len(sys.argv)>1 and key not in sys.argv[1:]:
        plt.close(fig)
        return
    fig.savefig(out/f'g_{key}.pdf',bbox_inches='tight',pad_inches=.045,dpi=360)
    plt.close(fig)
def blank(h):
    fig,ax=plt.subplots(figsize=(7.1,h))
    ax.set(xlim=(0,10),ylim=(0,h*10/7.1))
    ax.axis('off')
    fig.subplots_adjust(left=0,right=1,top=1,bottom=0)
    return fig,ax
def arrow(ax,x,y,u,v,col=ink):
    ax.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.2,color=col,shrinkA=0,shrinkB=1))
def label(ax,x,y,t,c=ink,**kw):
    ax.text(x,y,t,color=c,ha='center',va='center',**kw)
def box(ax,x,y,t,w=1.8,h=.63,accent=False):
    ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,facecolor='#fbeee3' if accent else light,edgecolor=rust if accent else blue))
    label(ax,x,y,t,fontsize=11.5)
def crop(i):
    m=meta[i];name=m['image_name'];g=ann[name][m['grain_idx']]
    assert g['label']==m['label'] and list(g['centroid'])==m['centroid']
    im=load_image_from_labelme(load_labelme_json(raw/(name+'.json')),raw)
    pts=np.array(g['points']);center=(pts.min(0)+pts.max(0))/2;r=np.ptp(pts,0).max()*.78
    x,y=(center-r).astype(int);d=int(r*2)
    assert min(x,y)>=0 and min(im.shape[1]-x,im.shape[0]-y)>=d
    return im[y:y+d,x:x+d],pts-[x,y],SOURCE_PX_PER_UM[name]
def micro(ax,i,outline=False):
    im,p,r=crop(i);d=len(im)
    ax.imshow(im);ax.axis('off')
    if outline: ax.add_patch(Polygon(p,fill=False,ec=gold,lw=1,ls=(0,(3,2))))
    ax.plot([.94*d-50*r,.94*d],[.93*d]*2,c='white',solid_capstyle='butt',lw=2.4,
            path_effects=[patheffects.withStroke(linewidth=3.6,foreground='black')])
    return p
# Schematic fabric. Draw cement rims first, then the grains bordering the pore.
fig,a=blank(3.55)
rng=np.random.default_rng(42)
a.add_patch(Rectangle((1.68,.11),6.64,4.76,fc='#d8c6ad',ec=ink))
a.scatter(rng.uniform(1.7,8.3,3400),rng.uniform(.13,4.85,3400),s=rng.uniform(.25,2,3400),color='#91765a',alpha=.62)
a.add_patch(Polygon([(3.14,3.54),(4.26,3.21),(5.09,3.41),(6.37,3.69),(7.13,3.12),
                     (6.81,2.4),(7.38,1.66),(6.85,1.11),(5.42,1.25),(4.32,1.12),(3.2,1.32)],
                    fc='#a1d6e5',ec=blue))
def grain(x,y,w,h,ang,color,rim=False,rings=False):
    u=np.linspace(0,2*np.pi,181)
    r=1+sum(rng.uniform(.015,.065)*np.cos(k*u+rng.uniform(0,6.28)) for k in range(3,8))
    pts=np.column_stack((w*r*np.cos(u),h*r*np.sin(u)))@np.array([[np.cos(ang),np.sin(ang)],[-np.sin(ang),np.cos(ang)]])
    if rim:
        edges=pts[::6]; tips=edges*rng.uniform(1.17,1.39,(len(edges),1))
        tips[-1]=tips[0]
        for j in range(len(edges)-1):
            a.add_patch(Polygon(np.array([edges[j],edges[j+1],tips[j+1],tips[j]])+[x,y],
                                fc=rng.choice(['#fff9e9','#fffdf9','#f2eada']),ec='#8e806e',lw=.65))
    a.add_patch(Polygon(pts+[x,y],fc=color,ec='#4c3933',lw=1.2))
    if rings:
        for s in [.84,.72,.59,.48,.34]:
            a.add_patch(Polygon(pts*s+[x,y],fc='#71514a' if s==.34 else 'none',ec='#815634',lw=.95))
grain(3.07,3.72,1.1,.8,.24,'#886153')
grain(3.03,1.38,1.02,.85,-.22,'#734f43',True)
grain(5.15,3.83,.81,.95,.28,'#bd8b5a',rings=True)
grain(7.18,3.67,.88,.81,.78,'#69473e')
grain(7.29,1.33,.75,1,.46,'#92624b')
grain(5.02,1.21,1,.72,.14,'#dcab73',rings=True)
for x,y,t,u,v in [(.75,3.76,'Tane',3.12,3.8),(.75,2.4,'Çimento',3.75,2.11),
                 (9.27,2.52,'Gözenek',5.86,2.52),(9.27,4.62,'Matriks',6.14,4.52)]:
    label(a,x,y,t)
    a.plot([x+(.72 if x<5 else -.72),u],[y,v],c=ink,lw=1.25,path_effects=[patheffects.withStroke(linewidth=2.6,foreground='white')])
    a.plot(u,v,'o',color=ink,mec='white',ms=5)
save(fig,'bilesen')

fig,axes=plt.subplots(4,2,figsize=(6.1,9.8))
pairs=[(1542,1014),(2249,2374),(2598,83),(1565,2299)]
for j,(t,ids) in enumerate(zip(['Peloid','Ooid','Kırık ooid','İntraklast'],pairs)):
    axes[j,0].text(-.07,.5,t,ha='right',va='center',transform=axes[j,0].transAxes,color=ink,fontsize=14)
    for ax,i in zip(axes[j],ids):
        assert meta[i]['label']==['Peloid','Ooid','Broken ooid','Intraclast'][j]
        micro(ax,i,True)
fig.subplots_adjust(wspace=.024,hspace=.024,left=.20,right=1,bottom=0,top=1)
save(fig,'taneler')
fig,a=blank(3.25)
radii=[1.28,1.14,1,.86,.72,.56]
for j,z in enumerate([0,.42,.83]):
    x=1.6+3.4*j
    for r in radii:
        if r>z:a.add_patch(Circle((x,1.66),np.sqrt(r*r-z*z),fc='#795040' if r==.56 else '#efd0a0',ec='#845029',lw=1.3))
    label(a,x,.14,['Merkezden geçen kesit','Merkeze yakın kesit','Çekirdeğin dışından geçen kesit'][j],fontsize=10.6)
    a.add_patch(Circle((x,3.8),.54,ec=ink,fc=light))
    a.add_patch(Circle((x,3.8),.54*.56/1.28,fc=blue))
    a.plot([x-.76,x+.76],[3.8+.54*z/1.28]*2,color=rust,lw=2)
label(a,1.6,1.66,'Çekirdek','white',fontsize=10)
label(a,5,2.48,'Korteks',ink,bbox=dict(fc='#efd0a0',ec='none',pad=.6),fontsize=10)
save(fig,'kesit')
fig,axes=plt.subplots(1,3,figsize=(7.3,2.6))
im,p,r=crop(2249)
for ax,n in zip(axes,[len(im),64,24]):
    ax.imshow(cv2.resize(im,(n,n),interpolation=cv2.INTER_AREA),interpolation='nearest')
    ax.axis('off');ax.set_title(f'{n} × {n} piksel')
    ax.plot([.94*n-.5-50*r*n/len(im),.94*n-.5],[.93*n-.5]*2,c='white',lw=2.5)
fig.subplots_adjust(wspace=.03)
save(fig,'olcek')
fig,axes=plt.subplots(1,3,figsize=(7.4,2.8))
for j,(ax,t) in enumerate(zip(axes,['Sınıflandırma','Nesne tespiti','Segmentasyon'])):
    p=micro(ax,2249)
    if j==1:ax.add_patch(Rectangle(p.min(0),*np.ptp(p,0),fill=False,ec=gold,lw=1.7))
    if j==2:ax.add_patch(Polygon(p,fc='#32e6cf55',ec='#73fff2',lw=1.3))
    ax.set_title(t);ax.text(.5,-.05,['Ooid','Ooidin konumu','Tanenin kapladığı alan'][j],ha='center',va='top',transform=ax.transAxes,fontsize=11)
fig.subplots_adjust(wspace=.04)
save(fig,'gorev')

# Compare responses to exactly the same input. No class predictions are used.
import torch
from flat_baseline import FlatResNet18
net=FlatResNet18(pretrained=False)
weights=torch.load(ROOT/'checkpoints/flat_baseline/best_model.pth',map_location='cpu',weights_only=True)
net.load_state_dict(weights.get('model_state_dict',weights))
model=net.eval().model
im=cv2.cvtColor(cv2.imread(str(ROOT/'data/processed/patches/grain_002374.png')),cv2.COLOR_BGR2RGB)
x=(im/255.-[.485,.456,.406])/[.229,.224,.225]
with torch.no_grad():
    f=model.relu(model.bn1(model.conv1(torch.tensor(x,dtype=torch.float).permute(2,0,1)[None])))[0].numpy()
fig,axes=plt.subplots(1,4,figsize=(7.4,2.1))
for ax,i in zip(axes,[-1,*np.argsort(f.std((1,2)))[-3:]]):
    ax.imshow(im if i<0 else f[i],cmap='magma',interpolation='nearest')
    ax.set_title('Girdi' if i<0 else f'{i+1}. kanal')
    ax.axis('off')
fig.subplots_adjust(wspace=.05,left=0,right=1)
save(fig,'kanal')

fig,a=blank(1.86)
box(a,.76,.76,'Girdi  $x$',1.45)
box(a,4.05,.76,'Öğrenilen dönüşüm  $F(x)$',3.3)
box(a,8.85,.76,'ReLU',1.9)
a.add_patch(Circle((6.8,.76),.265,fc='white',ec=blue))
label(a,6.8,.76,'+',fontsize=18)
for u,v in [(1.49,2.4),(5.7,6.53),(7.07,7.9)]:arrow(a,u,.76,v,.76)
a.plot([1.93,1.93,6.8],[.76,1.95,1.95],color=blue,lw=1.3)
arrow(a,6.8,1.95,6.8,1.03,blue)
label(a,4.33,2.25,'Kısa yol bağlantısı',blue)
label(a,6.8,.19,'$x+F(x)$',fontsize=11)
save(fig,'artik')

fig,a=blank(4.1)
label(a,2.01,5.43,'Flat model',blue,fontweight='bold',fontsize=14)
label(a,7.23,5.43,'Hiyerarşik model',blue,fontweight='bold',fontsize=14)
a.plot([4.32,4.32],[.1,5.66],c='#cad4d5',lw=1)
ys=[4.45,3.16,1.87,.58]
box(a,.76,2.52,'Tane',1.22)
a.plot([1.37,1.77],[2.52,2.52],c=ink,lw=1.15)
a.plot([1.77,1.77],[ys[0],ys[-1]],c=ink,lw=1.15)
for j,(y,t) in enumerate(zip(ys,['Peloid','İntraklast','Sağlam ooid','Kırık ooid'])):
    box(a,3.12,y,t,1.95,.68,j>=2)
    arrow(a,1.77,y,2.145,y)
    box(a,8.93,y,t,1.96,.68,j>=2)
    if j<3:
        box(a,5.86,y,['Peloid mi?','İntraklast mı?','Ooid sağlam mı?'][j],2.42,.68)
        arrow(a,7.07,y,7.95,y)
        label(a,7.51,y+.19,'Evet',blue,fontsize=10)
        arrow(a,5.86,y-.34,5.86,ys[j+1]+(.34 if j<2 else 0))
        label(a,6.38,y-.66,'Hayır',rust,fontsize=10)
arrow(a,5.86,ys[-1],7.95,ys[-1])
save(fig,'karar')

fig,a=blank(3.56)
for j,t in enumerate(['Başlangıç','Sınıf ağırlıklandırması','Oversampling']):
    x=1.65+3.35*j
    label(a,x,4.68,t,blue,fontweight='bold',fontsize=12)
    if j:a.plot([x-1.68]*2,[.13,4.86],color='#bdcdcb',lw=.8)
    for k in range(12 if j==2 else 8):
        xx=x+(k%3-1)*.84;yy=4.03-.71*(k//3)
        rare=k>=6
        a.add_patch(Circle((xx,yy),.295,ec=rust if rare else blue,fc='#fbeee3' if rare else light,ls='--' if k>=8 else '-'))
        label(a,xx,yy,('İ'+str(1+k%2)) if rare else 'P'+str(k+1),fontsize=11)
        if rare and j==1:label(a,xx,yy-.56,'×3',rust,fontsize=11)
    a.plot([x-1.45,x+1.45],[1.39]*2,c='#bdcdcb',lw=.8)
    label(a,x,1.04,'8 farklı tane',ink,fontsize=11.5)
    label(a,x,.64,['8 gösterim','8 gösterim','12 gösterim'][j],ink,fontsize=11.5)
    label(a,x,.24,'İntraklast ağırlığı ×'+('3' if j==1 else '1'),rust,fontsize=11)
save(fig,'agirlik')
