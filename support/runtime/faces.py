import sys,re
from functools import lru_cache
import cv2,numpy as np,torch
from common import SUPPORT as S,read_image,small,gray,draw_boxes,load_json,save_json
from deep import network,evidence

@lru_cache(maxsize=1)
def retina():
    sys.path.insert(0,str(S/'sources/retinaface'))
    from detector import Detector
    return Detector(confidence=.5,device='cpu')

def aligned(a,d,size=112):
    target=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]],np.float32)*(size/112)
    matrix,_=cv2.estimateAffinePartial2D(np.asarray(d[5:]).reshape(5,2).astype(np.float32),target,method=cv2.LMEDS)
    if matrix is None:raise ValueError('五点对齐失败')
    return cv2.warpAffine(a,matrix,(size,size),borderMode=cv2.BORDER_REPLICATE)

def retinaface(a,b,p,r,data=None):
    a=small(a,960);d=retina().detect(a);d=d[d[:,4]>=float(p['confidence'])]
    from detector import annotate
    r.image('输入图像',a);r.image('人脸与五个关键点',annotate(a,d));r.table('检测人脸',['序号','置信度','XYXY'],[[i+1,round(float(v[4]),5),str(np.round(v[:4],1).tolist())] for i,v in enumerate(d)]);r.data['metrics']['检测人脸']=len(d);evidence(r,'retinaface')

@torch.inference_mode()
def face_vectors(a):
    d=retina().detect(a);d=d[d[:,4]>=.8];crops=[aligned(a,v,160) for v in d]
    if not crops:return d,crops,np.empty((0,512),np.float32)
    x=np.asarray([cv2.cvtColor(c,cv2.COLOR_BGR2RGB).transpose(2,0,1) for c in crops],np.float32);x=(x-127.5)/128
    return d,crops,network('facenet')(torch.from_numpy(x)).numpy()

def facenet(a,b,p,r,data=None):
    a=small(a,900);d,crops,v=face_vectors(a);r.image('第一张原图' if b is not None else '输入图像',a)
    if b is not None:r.image('第二张原图',small(b,900))
    r.image('第一张人脸检测' if b is not None else '多人脸检测',draw_boxes(a,d));r.data['metrics']['检测人脸']=len(d)
    for i,c in enumerate(crops[:24]):r.image(f'人脸 {i+1} · 五点对齐',c)
    if p['operation']=='单人比对':
        if b is None:raise ValueError('单人比对需要两张图片')
        b=small(b,900);d2,c2,v2=face_vectors(b);r.image('第二张人脸检测',draw_boxes(b,d2))
        if len(v)!=1 or len(v2)!=1:raise ValueError('单人比对要求每张图片恰好检测到一张人脸')
        distance=float(np.linalg.norm(v[0]-v2[0]));r.image('第二张对齐人脸',c2[0]);r.data['metrics'].update({'欧氏距离':round(distance,5),'判定':'同一身份' if distance<float(p['threshold']) else '不同身份'});r.table('距离矩阵',['图像','第一张','第二张'],[['第一张',0,round(distance,5)],['第二张',round(distance,5),0]])
        r.plot('512 维嵌入',list(range(512)),[{'name':'第一张','values':v[0].tolist()},{'name':'第二张','values':v2[0].tolist()}])
    r.data['notes'].append('FaceNet 使用原作者 VGGFace2 权重的 PyTorch 移植；检测与对齐统一由 RetinaFace 完成，因此不等同于原版 MTCNN 预处理的距离。');evidence(r,'facenet')

@lru_cache(maxsize=1)
def arc_session():
    import onnxruntime as ort
    opt=ort.SessionOptions();opt.intra_op_num_threads=4
    return ort.InferenceSession(str(S/'weights/arcface.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])

def arc_vectors(a):
    d=retina().detect(a);d=d[d[:,4]>=.8];crops=[aligned(a,v) for v in d];vectors=[];session=arc_session()
    for crop in crops:
        # This ONNX Model Zoo graph includes its own (x-127.5)/128 normalization.
        x=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB).transpose(2,0,1).astype(np.float32)[None]
        z=session.run(None,{session.get_inputs()[0].name:x})[0].reshape(-1);z=z/max(1e-8,np.linalg.norm(z));vectors.append(z)
    return d,crops,np.asarray(vectors,dtype=np.float32)

GALLERY=S/'datasets/gallery.json'
def gallery():return load_json(GALLERY,{'model':'arcface-resnet100-onnx','identities':{}})

def arcface(a,b,p,r,data=None):
    a=small(a,1000);d,crops,v=arc_vectors(a);op=p['operation'];threshold=float(p['threshold']);g=gallery();identities=g['identities']
    r.image('第一张原图' if op=='两图验证' else '查询原图' if op=='识别' else '登记原图',a)
    if not len(v):raise ValueError('没有检测到可用人脸，请换一张清晰图片')
    if op=='登记':
        name=p['identity'].strip()
        if not name or len(name)>40 or any(ord(c)<32 for c in name):raise ValueError('登记名称需要为 1 到 40 个可见字符')
        if len(v)!=1:raise ValueError('登记图片需要恰好一张人脸')
        identities.setdefault(name,[]).append(v[0].tolist());save_json(GALLERY,g);r.data['metrics'].update({'登记名称':name,'参考照片':len(identities[name])})
    elif op=='两图验证':
        if b is None:raise ValueError('两图验证需要第二张图片')
        b=small(b,1000);d2,c2,v2=arc_vectors(b)
        if len(v)!=1 or len(v2)!=1:raise ValueError('每张验证图片需要恰好一张人脸')
        r.image('第二张原图',b)
        r.image('第一张人脸位置',draw_boxes(a,d))
        r.image('第二张人脸位置',draw_boxes(b,d2))
        score=float(v[0]@v2[0])
        r.image('第一张 · 五点对齐',crops[0]);r.image('第二张 · 五点对齐',c2[0])
        r.data['metrics'].update({'余弦相似度':round(score,5),'判定阈值':threshold,'判定':'同一身份' if score>=threshold else '不同身份'})
    else:
        if b is not None:
            reference=small(b,1000)
            _,_,ref_vectors=arc_vectors(reference)
            if len(ref_vectors)!=1:raise ValueError('演示图库参考图需要恰好一张人脸')
            identities={'sample_A':ref_vectors}
            r.image('演示图库 · 参考原图',reference)
            r.data['notes'].append('本次识别使用课程参考图建立临时演示图库。')
        if not identities:raise ValueError('图库为空，请登记参考人脸或选用课程演示样例')
        labels=[];rows=[]
        for i,z in enumerate(v):
            ranked=sorted([(max(float(z@np.asarray(ref)) for ref in refs),name) for name,refs in identities.items()],reverse=True);score,name=ranked[0];accepted=score>=threshold;display=name if accepted else 'Unknown';labels.append(f'{display} {score:.3f}');rows.append([i+1,display,name,round(score,5),accepted])
        r.image('图库识别结果',draw_boxes(a,d,labels));r.table('身份匹配',['人脸','身份','最近参考','相似度','通过阈值'],rows)
    if op!='两图验证':
        for i,c in enumerate(crops[:20]):r.image(f'五点对齐人脸 {i+1}',c)
    r.data['metrics'].update({'检测人脸':len(d),'图库身份':len(identities)});r.data['notes'].append('阈值是可调演示参数，未知人脸低于阈值会拒识。图库和图片仅保存在本地 support 目录。');evidence(r,'arcface')

def haar_feature(ii,xx,yy,f):
    x,y,w,h=(f[k] for k in ['x','y','width','height']);kind=f['type']
    def box(x,y,w,h):return ii[yy+y,xx+x]+ii[yy+y+h,xx+x+w]-ii[yy+y,xx+x+w]-ii[yy+y+h,xx+x]
    if kind=='Feature2h':return box(x,y,w//2,h)-box(x+w//2,y,w-w//2,h)
    if kind=='Feature2v':return -box(x,y,w,h//2)+box(x,y+h//2,w,h-h//2)
    if kind=='Feature3h':t=w//3;return -box(x,y,t,h)+box(x+t,y,t,h)-box(x+2*t,y,w-2*t,h)
    if kind=='Feature3v':t=h//3;return -box(x,y,w,t)+box(x,y+t,w,t)-box(x,y+2*t,w,h-2*t)
    hw=w//2;hh=h//2;return box(x,y,hw,hh)-box(x+hw,y,w-hw,hh)-box(x,y+hh,hw,h-hh)+box(x+hw,y+hh,w-hw,h-hh)

def cascade_boxes(a,step=4,ratio=1.3):
    model=load_json(S/'weights/viola_jones/viola_jones_pretrained.json');g=gray(a).astype(np.float32)/255;stages=[[],[],[]];scale=1.
    while min(g.shape)/scale>=18:
        image=cv2.resize(g,None,fx=1/scale,fy=1/scale);image=(image-model['sample_mean'])/model['sample_std'];ii=cv2.integral(image);yy,xx=np.mgrid[0:image.shape[0]-15:step,0:image.shape[1]-15:step];xx=xx.ravel();yy=yy.ravel()
        for j,classifiers in enumerate(model['stages'].values()):
            score=np.zeros(len(xx));total=sum(c['alpha'] for c in classifiers)
            for c in classifiers:
                z=haar_feature(ii,xx,yy,c['feature']);h=(np.sign(c['polarity']*c['threshold']-c['polarity']*z)+1)//2;score+=c['alpha']*h
            keep=score>=.5*total;xx,yy=xx[keep],yy[keep];stages[j].extend(np.column_stack([xx,yy,xx+15,yy+15])*scale)
            if not len(xx):break
        scale*=ratio
    return [np.asarray(v).reshape(-1,4) for v in stages]

def viola(a,b,p,r,data=None):
    from torchvision.ops import nms
    a=small(a,480);stages=cascade_boxes(a,int(p['step']),float(p['scale']));r.image('输入图像',a)
    for i,boxes in enumerate(stages):
        r.image(f'第 {i+1} 级联 · {len(boxes)} 个候选',draw_boxes(a,boxes[:1000]));r.data['metrics'][f'第{i+1}级候选']=len(boxes)
    last=stages[-1]
    if len(last):keep=nms(torch.tensor(last,dtype=torch.float32),torch.tensor(np.arange(len(last),0,-1).copy(),dtype=torch.float32),.3);last=last[keep.numpy()]
    r.image('三级联 NMS 结果',draw_boxes(a,last));r.data['notes'].append('加载原课程 Notebook 保存的 2 / 10 / 25 个 Haar 弱分类器，共 37 个。逐级筛选使用同一图像金字塔候选。');evidence(r,'viola')

RUNNERS={'retinaface':retinaface,'facenet':facenet,'arcface':arcface,'viola':viola}
