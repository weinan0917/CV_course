import sys, json
import cv2,numpy as np
from common import SUPPORT as S,gray,small,read_image,draw_boxes,import_file

def numbers(value,n=None):
    a=np.asarray([float(v.strip()) for v in str(value).replace(';',',').split(',')])
    if n and len(a)!=n:raise ValueError(f'需要填写 {n} 个数值')
    if not np.isfinite(a).all():raise ValueError('参数必须是有限数值')
    return a

def pixels(a,b,p,r,data=None):
    a=gray(a) if p['mode']=='灰度' else a
    h,w=a.shape[:2];r.data['metrics'].update({'宽度':w,'高度':h,'通道':1 if a.ndim==2 else 3});r.image('输入图像',a)
    x,y=int(p['x']),int(p['y']);op=p['operation']
    if not (0<=x<w and 0<=y<h):raise ValueError(f'像素超出范围：x 应小于 {w}，y 应小于 {h}')
    val=np.atleast_1d(a[y,x]).tolist();r.data['pixel']={'x':x,'y':y,'values':val,'order':'灰度' if a.ndim==2 else 'B,G,R'}
    if op=='读取像素':
        out=cv2.cvtColor(a,cv2.COLOR_GRAY2BGR) if a.ndim==2 else a.copy();cv2.drawMarker(out,(x,y),(0,0,255),cv2.MARKER_CROSS,16,1);r.image('像素位置',out)
    elif op=='设置像素':
        v=numbers(p['value']);v=v[:1] if a.ndim==2 else v
        if len(v)!=(1 if a.ndim==2 else 3) or (v<0).any() or (v>255).any():raise ValueError('像素值须位于 0 到 255，彩色图需要 B,G,R 三个值')
        out=a.copy();out[y,x]=v.astype(np.uint8);r.image('设置像素后的图像',out)
    elif op=='移动 ROI':
        coords=numbers(p['roi'],4).astype(int);dest=numbers(p['destination'],4).astype(int)
        for x1,y1,x2,y2 in [coords,dest]:
            if not(0<=x1<x2<=w and 0<=y1<y2<=h):raise ValueError('ROI 起止坐标无效或超出图像边界')
        x1,y1,x2,y2=coords;dx1,dy1,dx2,dy2=dest
        if x2-x1!=dx2-dx1 or y2-y1!=dy2-dy1:raise ValueError('目标区域尺寸必须和截取区域一致')
        crop=a[y1:y2,x1:x2].copy();out=a.copy();out[dy1:dy2,dx1:dx2]=crop;r.image('截取 ROI',crop);r.image('移动 ROI 后',out)
    else:
        if a.ndim!=3:raise ValueError('灰度图没有 B、G、R 三个通道，请选择 RGB 读取')
        for name,c in zip(['B 蓝色通道','G 绿色通道','R 红色通道'],cv2.split(a)):r.image(name,c)

def transforms(a,b,p,r,data=None):
    r.image('输入图像',a);g=gray(a);r.image('灰度图',g);op=p['operation']
    if op=='灰度':return
    if op=='对数':
        base=float(p['base']);x=np.arange(256);y=np.log1p(x)/np.log(base);out=np.clip(y[g],0,255).astype(np.uint8)
        r.plot('对数映射曲线',x.tolist(),[{'name':f'log base {base}','values':y.tolist()}]);r.data['notes'].append('使用 log_b(1+x)，输出裁剪至 0–255；更换底数会改变亮度映射。')
    elif op=='伽马':out=np.clip(255*(g/255.)**float(p['gamma']),0,255).astype(np.uint8);r.plot('Gamma 映射曲线',list(range(256)),[{'name':'output','values':(255*(np.arange(256)/255.)**float(p['gamma'])).tolist()}])
    elif op=='仿射':out=cv2.warpAffine(g,numbers(p['matrix'],6).reshape(2,3),(g.shape[1],g.shape[0]))
    else:
        if b is None:raise ValueError('图像融合需要第二张图片')
        b=gray(b);b=cv2.resize(b,(g.shape[1],g.shape[0])) if b.shape!=g.shape else b
        r.image('第二张图像',b);out=cv2.addWeighted(g,float(p['alpha']),b,float(p['beta']),0)
    r.image('变换结果',out)

def filters(a,b,p,r,data=None):
    g=gray(a);k=int(p['ksize']);selected=p['operators']
    if k%2==0:raise ValueError('核尺寸需要是奇数')
    if not selected:raise ValueError('请至少选择一个算子')
    r.image('输入图像',a)
    for name in selected:
        if name=='均值':out=cv2.boxFilter(a,-1,(k,k))
        elif name=='高斯':v=cv2.getGaussianKernel(k,0);out=cv2.sepFilter2D(a,-1,v,v)
        elif name=='中值':out=cv2.medianBlur(a,k)
        elif name=='Sobel':out=cv2.magnitude(cv2.Sobel(g,cv2.CV_32F,1,0,ksize=min(k,7)),cv2.Sobel(g,cv2.CV_32F,0,1,ksize=min(k,7)))
        elif name=='Laplacian':out=np.abs(cv2.Laplacian(g,cv2.CV_32F,ksize=min(k,7)))
        else:
            if name=='Roberts':kx=np.array([[1,0],[0,-1]],np.float32);ky=np.array([[0,1],[-1,0]],np.float32)
            else:kx=np.array([[-1,0,1]]*3,np.float32);ky=kx.T
            out=cv2.magnitude(cv2.filter2D(g,cv2.CV_32F,kx),cv2.filter2D(g,cv2.CV_32F,ky))
        r.image(name,out)

def meanshift(a,b,p,r,data=None):
    from sklearn.datasets import make_blobs
    if data is not None:X=np.loadtxt(data,delimiter=',',ndmin=2)
    elif p['dataset']=='经典九点':X=np.array([[1,2],[1.5,1.8],[5,8],[8,8],[1,.6],[9,11],[8,2],[10,2],[9,3]],float)
    else:X=make_blobs(n_samples=150,centers=3 if p['dataset']=='三簇数据' else 4,random_state=42)[0]
    if X.shape[1]!=2 or len(X)>1000 or not np.isfinite(X).all():raise ValueError('CSV 需要是无表头的两列有限数值，最多 1000 行')
    radius=float(p['radius']);centers=X.copy();hist=[centers.tolist()]
    for _ in range(100):
        dist=np.linalg.norm(centers[:,None]-X[None],axis=2);nxt=np.asarray([X[d<=radius].mean(0) for d in dist]);delta=np.max(np.linalg.norm(nxt-centers,axis=1));centers=nxt;hist.append(centers.tolist())
        if delta<1e-4:break
    unique=[]
    for c in centers:
        if not unique or min(np.linalg.norm(c-v) for v in unique)>radius*.5:unique.append(c)
    c=np.asarray(unique);labels=np.linalg.norm(X[:,None]-c[None],axis=2).argmin(1)
    r.data['scatter']={'points':X.tolist(),'labels':labels.tolist(),'centers':c.tolist(),'history':hist};r.data['metrics']={'样本':len(X),'聚类中心':len(c),'迭代轮数':len(hist)-1}
    r.table('聚类中心',['中心','X','Y'],[[i+1,*np.round(v,4).tolist()] for i,v in enumerate(c)])

def cluster3d(a,b,p,r,data=None):
    from sklearn.datasets import make_blobs
    from sklearn.cluster import MeanShift
    X=np.loadtxt(data,delimiter=',',ndmin=2) if data else make_blobs(n_samples=150,centers=[[2,2,2],[7,7,7],[5,13,13]],cluster_std=float(p['cluster_std']),random_state=42)[0]
    if X.shape[1]!=3 or len(X)>2000 or not np.isfinite(X).all():raise ValueError('CSV 需要是无表头的三列有限数值，最多 2000 行')
    ms=MeanShift(bandwidth=float(p['bandwidth']),bin_seeding=True).fit(X)
    r.data['scatter']={'points':X.tolist(),'labels':ms.labels_.tolist(),'centers':ms.cluster_centers_.tolist()};r.data['metrics']={'聚类中心':len(ms.cluster_centers_),'样本':len(X)}
    r.image('输入图像',a);out=cv2.pyrMeanShiftFiltering(small(a,480),sp=float(p['bandwidth'])*8,sr=35,maxLevel=1);r.image('Mean Shift 图像分割',out)

def deconv(a,b,p,r,data=None):
    import torch
    from torch.nn.functional import conv_transpose2d
    matrix=p['source']=='矩阵示例';x=np.array([[1,2],[3,4]],np.float32) if matrix else gray(small(a,160)).astype(np.float32)
    k=int(p['kernel']);v=numbers(p['weights'])
    if len(v)==1:v=np.full(k*k,v[0],np.float32)
    if len(v)!=k*k:raise ValueError('权重数量必须为 1 或等于卷积核的元素数')
    kernel=v.reshape(k,k).astype(np.float32);out=conv_transpose2d(torch.from_numpy(x)[None,None],torch.from_numpy(kernel)[None,None],stride=int(p['stride']))[0,0].numpy()
    r.image('输入矩阵' if matrix else '输入图像',x);r.image('转置卷积输出',out);r.data['metrics']={'输入高度':x.shape[0],'输出高度':out.shape[0],'步长':int(p['stride']),'卷积核':k}
    if matrix:r.table('输出数值矩阵',[str(i) for i in range(out.shape[1])],out.tolist())
    r.data['notes'].append('输出尺寸 = (输入尺寸 − 1) × stride + kernel。使用无 padding、无额外 output_padding 的转置卷积。')

def canny(a,b,p,r,data=None):
    from scipy import ndimage
    lo,hi=float(p['low']),float(p['high'])
    if lo>=hi:raise ValueError('低阈值必须小于高阈值')
    a=small(a,640);g=gray(a);smooth=cv2.GaussianBlur(g,(0,0),float(p['sigma']));gx=cv2.Sobel(smooth,cv2.CV_32F,1,0);gy=cv2.Sobel(smooth,cv2.CV_32F,0,1);mag=cv2.magnitude(gx,gy);mag=mag/(mag.max()+1e-6)*255
    angle=(np.degrees(np.arctan2(gy,gx))+180)%180;nms=np.zeros_like(mag)
    for low,high,shift in [(0,22.5,(0,1)),(22.5,67.5,(1,1)),(67.5,112.5,(1,0)),(112.5,157.5,(1,-1)),(157.5,180,(0,1))]:
        mask=(angle>=low)&(angle<high);v1=np.roll(mag,shift,axis=(0,1));v2=np.roll(mag,(-shift[0],-shift[1]),axis=(0,1));keep=mask&(mag>=v1)&(mag>=v2);nms[keep]=mag[keep]
    nms[[0,-1],:]=0;nms[:,[0,-1]]=0
    strong=nms>=hi;weak=nms>=lo;double=np.where(strong,255,np.where(weak,80,0)).astype(np.uint8);edges=ndimage.binary_propagation(strong,structure=np.ones((3,3)),mask=weak).astype(np.uint8)*255
    closed=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8));count,regions=cv2.connectedComponents(255-closed)
    palette=np.random.default_rng(42).integers(40,230,(count,3),dtype=np.uint8);seg=palette[regions];seg[edges>0]=0
    for title,img in [('输入图像',a),('灰度图',g),('高斯平滑',smooth),('X 方向梯度',np.abs(gx)),('Y 方向梯度',np.abs(gy)),('梯度幅值',mag),('非极大值抑制',nms),('双阈值图',double),('滞后连接',edges),('边缘区域分割',seg)]:r.image(title,img)
    r.data['metrics']={'边缘像素':int((edges>0).sum()),'连通区域':count-1}

def slic_iterations(a,k,m):
    from skimage.color import rgb2lab
    lab=rgb2lab(a[:,:,::-1]);h,w=a.shape[:2];step=max(2,int(np.sqrt(h*w/k)));yy,xx=np.mgrid[:h,:w];centers=[]
    for y in range(step//2,h,step):
        for x in range(step//2,w,step):centers.append([y,x,*lab[y,x]])
    centers=np.asarray(centers);prev=None
    for loop in range(10):
        distances=np.full((h,w),np.inf);labels=np.full((h,w),-1,dtype=np.int32)
        for i,c in enumerate(centers):
            cy,cx=c[:2];y1=max(0,int(cy)-step);y2=min(h,int(cy)+step+1);x1=max(0,int(cx)-step);x2=min(w,int(cx)+step+1)
            d=((lab[y1:y2,x1:x2]-c[2:])**2).sum(-1)/(m*m)+((yy[y1:y2,x1:x2]-cy)**2+(xx[y1:y2,x1:x2]-cx)**2)/(step*step)
            mask=d<distances[y1:y2,x1:x2];distances[y1:y2,x1:x2][mask]=d[mask];labels[y1:y2,x1:x2][mask]=i
        for i in range(len(centers)):
            mask=labels==i
            if mask.any():centers[i]=[yy[mask].mean(),xx[mask].mean(),*lab[mask].mean(0)]
        change=1 if prev is None else float((labels!=prev).mean());prev=labels.copy();yield loop,labels,change

def slic(a,b,p,r,data=None):
    from skimage.segmentation import mark_boundaries
    a=small(a,240);r.image('输入图像',a);k=int(p['k']);m=float(p['m']);changes=[]
    for loop,labels,change in slic_iterations(a,k,m):
        out=(mark_boundaries(a[:,:,::-1],labels,color=(.5,1,.1))*255).astype(np.uint8)[:,:,::-1];r.image(f'loop{loop} · 边界变化 {change:.1%}',out);changes.append(change)
    r.plot('像素标签变化比例',list(range(10)),[{'name':'变化率','values':changes}]);r.data['notes'].append('每一张图来自同一次迭代的真实状态。初期边界从网格向颜色边缘移动，随后标签变化通常减少。')
    if p['compare']!='不对比':
        values=numbers(p['values'])
        if len(values)>4:raise ValueError('最多比较四组参数')
        for v in values:
            ck=k if p['compare']=='固定 K 比较 M' else int(v);cm=float(v) if p['compare']=='固定 K 比较 M' else m
            if not 16<=ck<=1000 or not 1<=cm<=80:raise ValueError('对比 K 需要在 16–1000，M 需要在 1–80')
            for _,lab,_ in slic_iterations(a,ck,cm):pass
            r.image(f'K={ck} · M={cm:g}',(mark_boundaries(a[:,:,::-1],lab,color=(.5,1,.1))*255).astype(np.uint8)[:,:,::-1])

def sift(a,b,p,r,data=None):
    operation=p['operation']
    limit=1280 if operation=='特征点匹配' else 320
    a=small(a,limit);g=gray(a);sigma=float(p['sigma']);r.image('第一张输入图像' if b is not None else '输入图像',a)
    if b is not None:r.image('第二张输入图像',small(b,limit))
    scales=[cv2.GaussianBlur(g.astype(np.float32),(0,0),sigma*2**(i/3)) for i in range(5)]
    for i,v in enumerate(scales):r.image(f'尺度空间 Gaussian {i}',v)
    for i in range(4):r.image(f'DoG {i}',scales[i+1]-scales[i])
    r.image('梯度与边缘',cv2.Canny(g,50,120))
    def extract(img):
        if p['engine']=='Python 从零实现':
            module=import_file('course_pysift',S/'sources/python_sift/pysift.py');return module.computeKeypointsAndDescriptors(img,sigma=sigma)
        return cv2.SIFT_create(sigma=sigma).detectAndCompute(img,None)
    kp,desc=extract(g);r.image('关键点与方向',cv2.drawKeypoints(a,kp,None,flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS));r.data['metrics']={'关键点':len(kp),'描述子维度':128,'使用 Python 实现':p['engine']=='Python 从零实现'}
    if desc is not None:r.image('描述子矩阵（前 64 个）',desc[:64]);r.table('描述子摘要',['编号','L2 范数','最大值'],[[i,round(float(np.linalg.norm(d)),2),round(float(d.max()),2)] for i,d in enumerate(desc[:10])])
    if p['operation']=='特征提取':return
    if b is None:raise ValueError('匹配与拼接需要第二张图像')
    b=small(b,limit);k2,d2=extract(gray(b));r.image('第二张关键点',cv2.drawKeypoints(b,k2,None,flags=4))
    if desc is None or d2 is None or len(d2)<2:raise ValueError('没有足够的描述子用于匹配')
    if operation=='特征点匹配':
        matches=sorted(cv2.BFMatcher(cv2.NORM_L1,crossCheck=True).match(desc,d2),key=lambda match:match.distance)
        best=matches[:50]
        r.image('课程双向匹配 · 前 50 对',cv2.drawMatches(a,kp,b,k2,best,None,flags=2))
        r.table('双向匹配距离',['第一张关键点','第二张关键点','L1 距离'],
                [[m.queryIdx,m.trainIdx,round(m.distance,2)] for m in best])
        r.data['metrics'].update({'双向匹配':len(matches),'展示匹配':len(best)})
        return
    matches=cv2.BFMatcher().knnMatch(desc,d2,k=2);good=[m for pair in matches if len(pair)==2 for m,n in [pair] if m.distance<float(p['ratio'])*n.distance]
    r.image('最近邻匹配',cv2.drawMatches(a,kp,b,k2,good[:60],None,flags=2));r.table('描述子距离及比率',['查询','最近距离','次近距离','比率'],[[m.queryIdx,round(m.distance,2),round(n.distance,2),round(m.distance/(n.distance+1e-6),3)] for pair in matches[:30] if len(pair)==2 for m,n in [pair]])
    if len(good)<4:raise ValueError('有效匹配不足 4 对，无法估计单应性；请放宽比率或更换图像')
    src=np.float32([kp[m.queryIdx].pt for m in good]);dst=np.float32([k2[m.trainIdx].pt for m in good]);H,mask=cv2.findHomography(dst,src,cv2.RANSAC,float(p['ransac']))
    if H is None:raise ValueError('RANSAC 无法估计稳定单应性')
    corners=np.float32([[0,0],[0,b.shape[0]],[b.shape[1],b.shape[0]],[b.shape[1],0]]).reshape(-1,1,2);corners=cv2.perspectiveTransform(corners,H);allpts=np.concatenate([corners.reshape(-1,2),np.array([[0,0],[a.shape[1],a.shape[0]]])]);low=np.floor(allpts.min(0)).astype(int);high=np.ceil(allpts.max(0)).astype(int);size=high-low
    if (size>2500).any() or (size<1).any():raise ValueError('单应性生成的画布范围异常，请更换匹配参数')
    T=np.array([[1,0,-low[0]],[0,1,-low[1]],[0,0,1]],float);out=cv2.warpPerspective(b,T@H,tuple(size));x,y=-low;out[y:y+a.shape[0],x:x+a.shape[1]]=a
    r.image('RANSAC 内点',cv2.drawMatches(a,kp,b,k2,good,None,matchesMask=mask.ravel().tolist(),flags=2));r.image('全景拼接',out);r.table('单应性矩阵',['h1','h2','h3'],np.round(H,5).tolist());r.data['metrics'].update({'有效匹配':len(good),'RANSAC 内点':int(mask.sum())})

RUNNERS={'pixels':pixels,'transforms':transforms,'filters':filters,'meanshift':meanshift,'deconv':deconv,'sift':sift,'cluster3d':cluster3d,'slic':slic,'canny':canny}
