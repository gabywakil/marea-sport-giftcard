import cv2,numpy as np,json
a0=cv2.imread('src/env_closed.png');b=cv2.imread('src/env_open.png')
H,W=b.shape[:2]; DY=135
bg=np.array([229,238,246],float)
a=cv2.warpAffine(a0,np.float32([[1,0,0],[0,1,DY]]),(W,H),borderValue=tuple(int(v) for v in bg))
def alpha_bg(im,thr0=14,thr1=40):
    d=np.linalg.norm(im.astype(float)-bg,axis=2);return np.clip((d-thr0)/(thr1-thr0),0,1)
def poly_mask(pts,feather=1.2):
    m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[np.array(pts,np.int32)],255,lineType=cv2.LINE_AA)
    return cv2.GaussianBlur(m,(0,0),feather).astype(float)/255
info={}
def save(name,im,al,scale=.75):
    ys,xs=np.where(al>0.01);x0,y0,x1,y1=xs.min(),ys.min(),xs.max()+1,ys.max()+1
    rgba=np.dstack([im,(np.clip(al,0,1)*255).astype(np.uint8)])[y0:y1,x0:x1]
    rgba=cv2.resize(rgba,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    cv2.imwrite(f'out/{name}.webp',rgba,[cv2.IMWRITE_WEBP_QUALITY,86]);info[name]=[int(x0),int(y0),int(x1-x0),int(y1-y0)]
top,bot=448,1131
Lv=lambda x:472+.55*(x-150); Rv=lambda x:467-.57*(x-1080)
tx=(1082.6-389.5)/1.12; Vl=(96,Lv(96)); Vt=(tx,Lv(tx)); Vr=(1128,Rv(1128))
# seal removal: fill the seal disc with matched texture, one version for the pocket and one for the inside
sx,sy,sr=607,781,80
yy,xx=np.mgrid[0:H,0:W]
disc=np.zeros((H,W),np.uint8);cv2.circle(disc,(sx,sy),sr+18,255,-1,cv2.LINE_AA);disc=cv2.GaussianBlur(disc,(0,0),4).astype(float)/255
ring=((xx-sx)**2+(yy-sy)**2>(sr+24)**2)&((xx-sx)**2+(yy-sy)**2<(sr+50)**2)
belowV=yy>np.maximum(Lv(xx),Rv(xx))+6; aboveV=yy<np.minimum(np.maximum(Lv(xx),Rv(xx))-6,10**6)
def fill(dy,region):
    src=cv2.warpAffine(b,np.float32([[1,0,0],[0,1,dy]]),(W,H),borderMode=cv2.BORDER_REPLICATE).astype(float)
    srcring=np.roll(ring,dy,axis=0)&region  # same ring shape at the source
    tgt=b[ring&region].mean(0); sm=src[ring&region].mean(0)
    src=src+(tgt-sm)
    return np.clip(b*(1-disc[...,None])+src*disc[...,None],0,255).astype(np.uint8)
bs=fill(-190,belowV)
bi=fill(150,aboveV)
ab=alpha_bg(bs)
save('pocket',bs,ab*poly_mask([Vl,Vt,Vr,(1132,bot+8),(92,bot+8)]))
save('inner',bi,alpha_bg(bi)*poly_mask([(92,top-1),(1132,top-1),(Vr[0]+4,Vr[1]+8),(Vt[0],Vt[1]+10),(Vl[0]-4,Vl[1]+8)]))
save('flapopen',bs,ab*poly_mask([(80,0),(1150,0),(1150,top+2),(80,top+2)]))
L=lambda x:293+.76*x+DY; R=lambda x:1224-.76*x+DY; fx=931/1.52
m=poly_mask([(88,top-6),(1140,top-6),(1140,R(1140)),(fx,L(fx)),(88,L(88))])
sm=np.zeros((H,W),np.uint8);cv2.circle(sm,(608,731+DY),80,255,-1,cv2.LINE_AA);m=np.maximum(m,cv2.GaussianBlur(sm,(0,0),1).astype(float)/255)
save('flapclosed',a,alpha_bg(a)*m)
# cards
for n in ['card_front','card_back']:
    c=cv2.imread(f'src/{n}.png');g=cv2.cvtColor(c,cv2.COLOR_BGR2GRAY).astype(int)
    rb=c[...,2].astype(int)-c[...,0].astype(int)
    m=((rb<9)&(g>215))|(g<150); m=m.astype(np.uint8);m[:60]=0;m[-60:]=0
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((9,9),np.uint8))
    ys,xs=np.where(m);x0,y0,x1,y1=xs.min(),ys.min(),xs.max(),ys.max()
    rad=int((x1-x0)*0.031)
    mm=np.zeros(g.shape,np.uint8);cv2.rectangle(mm,(x0+rad,y0),(x1-rad,y1),255,-1);cv2.rectangle(mm,(x0,y0+rad),(x1,y1-rad),255,-1)
    for cx,cy in [(x0+rad,y0+rad),(x1-rad,y0+rad),(x0+rad,y1-rad),(x1-rad,y1-rad)]:cv2.circle(mm,(cx,cy),rad,255,-1,cv2.LINE_AA)
    mm=cv2.GaussianBlur(mm,(0,0),.8).astype(float)/255
    crop=np.dstack([c,(mm*255).astype(np.uint8)])[y0:y1+1,x0:x1+1]
    crop=cv2.resize(crop,(800,int(800*(y1-y0)/(x1-x0))),interpolation=cv2.INTER_AREA)
    cv2.imwrite(f'out/{n}.webp',crop,[cv2.IMWRITE_WEBP_QUALITY,88]);info[n]=[int(x0),int(y0),int(x1-x0),int(y1-y0),rad]
json.dump(info,open('out/info.json','w'));print(info)
# preview composites
def comp(layers):
    can=np.zeros((H,W,3),float)+bg
    for n in layers:
        im=cv2.imread(f'out/{n}.webp',cv2.IMREAD_UNCHANGED);x,y,w,h=info[n][:4];im=cv2.resize(im,(w,h))
        al=im[...,3:]/255;can[y:y+h,x:x+w]=can[y:y+h,x:x+w]*(1-al)+im[...,:3]*al
    return can.astype(np.uint8)
cv2.imwrite('prev_closed.png',cv2.resize(comp(['inner','pocket','flapclosed']),None,fx=.4,fy=.4))
cv2.imwrite('prev_open.png',cv2.resize(comp(['flapopen','inner','pocket']),None,fx=.4,fy=.4))
