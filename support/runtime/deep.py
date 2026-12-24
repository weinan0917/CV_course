import sys, json, subprocess, pickle
from functools import lru_cache
from pathlib import Path
import cv2, numpy as np, torch
from common import SUPPORT as S,read_image,small,gray,draw_boxes,load_json,save_json,import_file
from networks import LeNet,FCN,GridYoloV1
torch.set_num_threads(4)

@lru_cache(maxsize=3)
def network(name):
    if name=='lenet':net=LeNet();weight='lenet.pth'
    elif name=='cifar100':net=import_file('course_cifar',S/'sources/cifar_resnet.py').resnet18();weight='cifar100_resnet18.pth'
    elif name.startswith('fcn'):net=FCN(int(name[3:]));weight=name+'.pth'
    elif name=='yolov1':net=GridYoloV1();weight='yolov1_shapes.pth'
    elif name in ['fasterrcnn','maskrcnn']:
        from torchvision.models.detection import fasterrcnn_resnet50_fpn,maskrcnn_resnet50_fpn
        cls=fasterrcnn_resnet50_fpn if name=='fasterrcnn' else maskrcnn_resnet50_fpn
        net=cls(weights=None,weights_backbone=None,min_size=480,max_size=720);weight=name+'_coco.pth'
    elif name=='facenet':
        from facenet_pytorch import InceptionResnetV1
        # Match the shipped VGGFace2 checkpoint's classification head when
        # loading, then keep the original 512-dimensional embedding output.
        net=InceptionResnetV1(pretrained=None,classify=True,num_classes=8631);weight='facenet_vggface2.pt'
    else:raise ValueError('未知网络')
    net.load_state_dict(torch.load(S/'weights'/weight,map_location='cpu',weights_only=True),strict=True)
    if name=='facenet':net.classify=False
    return net.eval()

def evidence(r,name):
    doc=load_json(S/'reports'/f'{name}.json')
    if doc is None:r.data['notes'].append('尚无此模型的已完成实验报告。');return
    r.data['report']=doc
    if 'architecture' in doc:r.data['architecture']=doc['architecture']
    if 'parameters' in doc:r.data['metrics']['模型参数']=doc['parameters']
    if 'history' in doc and doc['history']:
        hist=doc['history'];keys=['loss','val_loss'];r.plot('训练与验证损失',[h['epoch'] for h in hist],[{'name':k,'values':[h.get(k,0) for h in hist]} for k in keys])
        keys=[k for k in ['accuracy','val_accuracy','val_pixel_accuracy','val_mean_iou'] if k in hist[0]]
        if keys:r.plot('训练与验证指标',[h['epoch'] for h in hist],[{'name':k,'values':[h[k] for h in hist]} for k in keys])
    if doc.get('scope'):r.data['notes'].append(doc['scope'])

@torch.inference_mode()
def classify(a,b,p,r,data=None,kind='lenet'):
    r.image('输入图像',a);net=network(kind)
    if kind=='lenet':
        g=gray(a)
        if np.mean(np.concatenate([g[0],g[-1],g[:,0],g[:,-1]]))>127:g=255-g
        coords=cv2.findNonZero((g>40).astype(np.uint8))
        if coords is not None:
            x,y,w,h=cv2.boundingRect(coords);roi=g[y:y+h,x:x+w];side=max(w,h);canvas=np.zeros((side+int(side*.4)+4,)*2,np.uint8);off=(canvas.shape[0]-h)//2;ox=(canvas.shape[1]-w)//2;canvas[off:off+h,ox:ox+w]=roi;g=canvas
        g=cv2.resize(g,(28,28));r.image('模型输入 28 × 28',g);x=torch.tensor((g/255.-.1307)/.3081,dtype=torch.float32)[None,None];labels=[str(i) for i in range(10)]
    else:
        a=cv2.cvtColor(cv2.resize(a,(32,32)),cv2.COLOR_BGR2RGB)/255.;a=(a-np.array([.5071,.4867,.4408]))/np.array([.2675,.2565,.2761]);x=torch.tensor(a.transpose(2,0,1),dtype=torch.float32)[None];meta=pickle.load(open(S/'datasets/cifar100/meta','rb'),encoding='bytes');labels=[s.decode() for s in meta[b'fine_label_names']]
    prob=net(x).softmax(1)[0].numpy();ids=prob.argsort()[::-1][:10];r.table('预测概率',['类别','概率'],[[labels[i],round(float(prob[i]),6)] for i in ids]);r.data['metrics'].update({'预测类别':labels[ids[0]],'置信度':f'{prob[ids[0]]:.2%}'});r.plot('类别概率',[labels[i] for i in ids],[{'name':'概率','values':prob[ids].tolist()}],kind='bar');evidence(r,kind)

def lenet(a,b,p,r,data=None):return classify(a,b,p,r,data,'lenet')
def cifar100(a,b,p,r,data=None):return classify(a,b,p,r,data,'cifar100')

@torch.inference_mode()
def fcn(a,b,p,r,data=None):
    name=p['model'].lower()
    if not (S/'weights'/f'{name}.pth').is_file():
        assets=S/'sources/Keras-FCN-main/assets'
        reference=read_image(assets/'rider.jpg')
        if not np.array_equal(a,reference):
            r.image('本次提交图像',a)
        r.image('原课程示例输入',reference)
        r.image('原课程真值标签',read_image(assets/'rider_label.png'))
        r.image(f'原课程 {name.upper()} 分割结果',read_image(assets/f'{name}.png'))
        r.data['notes'].append(f'当前缺少本地 {name.upper()} 权重。以上图像来自原课程随包示例。')
        return
    net=network(name);a=small(a,480);inp=cv2.resize(a,(128,128)).astype(np.float32)-np.array([103.939,116.779,123.68],np.float32);pred=net(torch.from_numpy(inp.transpose(2,0,1))[None])[0].argmax(0).numpy().astype(np.uint8);pred=cv2.resize(pred,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_NEAREST)
    colors=np.zeros((21,3),np.uint8)
    for i in range(21):
        c=i
        for j in range(8):
            for k in range(3):colors[i,k]|=((c>>k)&1)<<(7-j)
            c>>=3
    colored=colors[pred][:,:,::-1];r.image('输入图像',a);r.image('语义标签',colored);r.image('分割叠加',cv2.addWeighted(a,.55,colored,.45,0));r.data['metrics']['预测类别数']=len(np.unique(pred));evidence(r,name)

def iou(box,truth):
    a=np.maximum(box[:2],truth[:2]);b=np.minimum(box[2:],truth[2:]);intersection=np.maximum(0,b-a).prod();union=np.maximum(0,np.asarray(box[2:])-box[:2]).prod()+np.maximum(0,np.asarray(truth[2:])-truth[:2]).prod()-intersection;return float(intersection/(union+1e-8))

def detection_metrics(predictions,records):
    # AP integrates the precision envelope over ranked predictions; all classes count.
    cls=sorted(set(r['class'] for r in records));aps=[];tpall=fpall=0;ious=[]
    for c in cls:
        gt={i:r['box'] for i,r in enumerate(records) if r['class']==c};used=set();rank=sorted([(d['score'],i,d) for i,ds in enumerate(predictions) for d in ds if d['class']==c],reverse=True,key=lambda v:v[0]);tp=[];fp=[]
        for _,idx,d in rank:
            ov=iou(np.array(d['box']),np.array(gt[idx])) if idx in gt else 0;hit=idx not in used and ov>=.5
            tp.append(int(hit));fp.append(int(not hit))
            if hit:used.add(idx);ious.append(ov)
        tpall+=sum(tp);fpall+=sum(fp)
        if tp:
            recall=np.cumsum(tp)/max(1,len(gt));precision=np.cumsum(tp)/np.maximum(1,np.cumsum(tp)+np.cumsum(fp));rr=np.r_[0,recall,1];pp=np.r_[0,precision,0];pp=np.maximum.accumulate(pp[::-1])[::-1];aps.append(float(np.sum(np.diff(rr)*pp[1:])))
        else:aps.append(0.)
    return {'count':len(records),'mAP50':float(np.mean(aps)),'precision':tpall/max(1,tpall+fpall),'recall':tpall/max(1,len(records)),'matched_mean_iou':float(np.mean(ious)) if ious else 0,'iou_threshold':.5}

def decode_yolo1(out,threshold,w,h):
    from torchvision.ops import batched_nms
    prob=out[...,:3].softmax(-1);boxes=out[...,3:].reshape(7,7,2,5);rows=[]
    for y in range(7):
        for x in range(7):
            cls=int(prob[y,x].argmax())
            for b in boxes[y,x]:
                z=b.sigmoid();score=float(z[4]*prob[y,x,cls]);cx=(x+float(z[0]))/7;cy=(y+float(z[1]))/7;bw,bh=float(z[2]),float(z[3]);box=[max(0,(cx-bw/2)*w),max(0,(cy-bh/2)*h),min(w,(cx+bw/2)*w),min(h,(cy+bh/2)*h)]
                if score>=threshold:rows.append({'box':box,'score':score,'class':cls})
    if rows:
        keep=batched_nms(torch.tensor([d['box'] for d in rows]),torch.tensor([d['score'] for d in rows]),torch.tensor([d['class'] for d in rows]),.45);rows=[rows[i] for i in keep.tolist()]
    return rows

@torch.inference_mode()
def yolov1(a,b,p,r,data=None):
    labels=['rectangle','ellipse','triangle']
    r.image('输入图像',a)
    grid=a.copy()
    for i in range(1,7):cv2.line(grid,(i*a.shape[1]//7,0),(i*a.shape[1]//7,a.shape[0]),(75,100,100),1);cv2.line(grid,(0,i*a.shape[0]//7),(a.shape[1],i*a.shape[0]//7),(75,100,100),1)
    r.image('7 × 7 网格',grid)
    if not (S/'weights/yolov1_shapes.pth').is_file():
        demo=read_image(S/'samples/shapes/0320.png')
        h,w=demo.shape[:2]
        boxes=[];cells=[];names=[]
        annotation=S/'sources/yolov1_reference/dataset/shape/labels/9000.txt'
        for line in annotation.read_text(encoding='utf-8').splitlines():
            cls,x,y,bw,bh=map(float,line.split())
            boxes.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
            names.append(labels[int(cls)])
            cells.append([names[-1],int(x*7),int(y*7)])
        r.image('原课程样例真值框',draw_boxes(demo,boxes,names))
        r.table('样例目标的责任网格',['类别','列（从 0 起）','行（从 0 起）'],cells)
        r.data['notes'].append('当前缺少本地 YOLO v1 权重。责任网格由课程样例真值框计算。')
        return
    net=network('yolov1')
    inp=cv2.cvtColor(cv2.resize(a,(112,112)),cv2.COLOR_BGR2RGB)
    out=net(torch.from_numpy(inp.transpose(2,0,1).copy()).float()[None]/255)[0]
    rows=decode_yolo1(out,float(p['confidence']),a.shape[1],a.shape[0])
    r.image('检测结果',draw_boxes(a,[d['box'] for d in rows],[f'{labels[d["class"]]} {d["score"]:.2f}' for d in rows]));r.table('预测框',['类别','分数','XYXY'],[[labels[d['class']],round(d['score'],4),str(np.round(d['box'],1).tolist())] for d in rows]);r.data['metrics']['检测目标']=len(rows);evidence(r,'yolov1')

@torch.inference_mode()
def detect(a,b,p,r,data=None,kind='fasterrcnn'):
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
    labels=FasterRCNN_ResNet50_FPN_Weights.DEFAULT.meta['categories'];net=network(kind);a=small(a,720);x=torch.from_numpy(a[:,:,::-1].copy().transpose(2,0,1)).float()/255
    proposal={}
    handle=net.rpn.register_forward_hook(lambda mod,inp,out:proposal.update(boxes=out[0][0].detach()))
    try:out=net([x])[0]
    finally:handle.remove()
    keep=out['scores']>=float(p['confidence']);boxes=out['boxes'][keep].numpy();scores=out['scores'][keep].numpy();ids=out['labels'][keep].numpy();r.image('输入图像',a);r.image('RPN 候选区域（前 40）',draw_boxes(a,proposal['boxes'][:40].numpy()));r.image('检测结果',draw_boxes(a,boxes,[f'{labels[c]} {s:.2f}' for c,s in zip(ids,scores)]))
    if kind=='maskrcnn':
        overlay=a.copy().astype(float);masks=out['masks'][keep,0].numpy();palette=np.random.default_rng(42).integers(60,255,(len(masks),3));instance=np.zeros_like(a)
        for mask,color in zip(masks,palette):
            m=mask>=float(p['mask_threshold']);overlay[m]=.5*overlay[m]+.5*color;instance[m]=color
        r.image('实例掩膜',instance);r.image('实例叠加',overlay.astype(np.uint8))
    r.table('目标列表',['类别','置信度','XYXY'],[[labels[c],round(float(s),4),str(np.round(b,1).tolist())] for c,s,b in zip(ids,scores,boxes)]);r.data['metrics'].update({'目标数量':len(boxes),'RPN 候选':len(proposal['boxes'])});evidence(r,kind)

def fasterrcnn(a,b,p,r,data=None):return detect(a,b,p,r,data,'fasterrcnn')
def maskrcnn(a,b,p,r,data=None):return detect(a,b,p,r,data,'maskrcnn')

def yolov3(a,b,p,r,data=None):
    ip=r.folder/'input.png';cv2.imencode('.png',a)[1].tofile(str(ip));op=r.folder/'yolo.json'
    command=[sys.executable,str(S/'scripts/yolov3_worker.py'),'infer','--input',str(ip),'--output',str(op),'--confidence',str(p['confidence']),'--nms',str(p['nms'])]
    if p['model']=='几何图形自训练':
        if (S/'weights/yolov3_shapes.pth').is_file():
            command+=['--custom']
        else:
            r.image('几何图形输入',a)
            r.data['notes'].append('几何图形自训练权重缺失，当前显示输入样例。切换到 COCO 预训练可运行课程自然图像检测。')
            return
    r.table('本次权重',['权重来源'],[['几何图形自训练' if '--custom' in command else 'COCO 预训练']])
    process=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',timeout=180)
    if process.returncode:raise RuntimeError(process.stderr[-2000:])
    rows=load_json(op);r.image('输入图像',a);r.image('多尺度检测结果',draw_boxes(a,[d['box'] for d in rows],[f'{d["class"]} {d["score"]:.2f}' for d in rows]));r.table('目标列表',['类别','分数','XYXY'],[[d['class'],round(d['score'],4),str(np.round(d['box'],1).tolist())] for d in rows]);r.data['metrics']['检测目标']=len(rows);evidence(r,'yolov3')

def bovw(a,b,p,r,data=None):
    import joblib
    sys.path.insert(0,str(S/'scripts'))
    from train_all import descriptors
    chosen=p['features']
    if not chosen:raise ValueError('请至少勾选一个特征')
    if data:
        # server has validated and extracted an uploaded train/class and test/class ZIP.
        from sklearn.cluster import MiniBatchKMeans
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        from sklearn.metrics import accuracy_score
        root=Path(data);classes=sorted(f.name for f in (root/'train').iterdir() if f.is_dir());files={s:[(q,classes.index(q.parent.name)) for q in sorted((root/s).rglob('*')) if q.suffix.lower() in ['.jpg','.png','.jpeg'] and q.parent.name in classes] for s in ['train','test']}
        if len(classes)<2 or any(not v for v in files.values()):raise ValueError('数据集需要 train/类别 与 test/类别 两组图像，至少两类')
        bundle={'classes':classes,'vocab':{},'models':{}};hist={}
        for k in chosen:
            ds={s:[descriptors(read_image(q),k) for q,_ in files[s]] for s in files};mat=np.concatenate(ds['train']);km=MiniBatchKMeans(min(32,len(mat)),random_state=42,n_init=3).fit(mat[:30000]);bundle['vocab'][k]=km;hist[k]={s:np.array([np.bincount(km.predict(d),minlength=km.n_clusters)/len(d) for d in ds[s]]) for s in files}
        comparisons=[]
        for kinds in [(k,) for k in chosen]+([tuple(chosen)] if len(chosen)>1 else []):
            label='+'.join(kinds);net=make_pipeline(StandardScaler(),SVC(C=10,probability=True,random_state=42));net.fit(np.concatenate([hist[k]['train'] for k in kinds],1),[y for _,y in files['train']]);pred=net.predict(np.concatenate([hist[k]['test'] for k in kinds],1));bundle['models'][label]=net;comparisons.append([label,round(float(accuracy_score([y for _,y in files['test']],pred)),4)])
        joblib.dump(bundle,r.folder/'uploaded_bovw.joblib');r.table('上传数据的独立测试结果',['特征','准确率'],comparisons)
    else:
        bundle=joblib.load(S/'weights/bovw.joblib')
    r.image('输入图像',a);hist={}
    for k in chosen:
        d=descriptors(a,k);km=bundle['vocab'][k];h=np.bincount(km.predict(d),minlength=km.n_clusters);hist[k]=h/max(1,h.sum());r.plot(f'{k} 视觉单词频次',list(range(len(h))),[{'name':k,'values':h.tolist()}],kind='bar')
    rows=[]
    for kinds in [(k,) for k in chosen]+([tuple(chosen)] if len(chosen)>1 else []):
        key='+'.join(kinds);feature=np.concatenate([hist[k] for k in kinds]);net=bundle['models'][key];prob=net.predict_proba(feature[None])[0];idx=int(prob.argmax());rows.append([key,len(feature),bundle['classes'][int(net.classes_[idx])],round(float(prob[idx]),4)])
    r.table('单特征与联合特征对比',['特征','维度','预测类别','概率'],rows)
    if not data:evidence(r,'bovw')

def vehicle(a,b,p,r,data=None):
    from torchvision.ops import nms
    import joblib
    sys.path.insert(0,str(S/'scripts'));from train_all import vehicle_feature
    a=small(a,640);r.image('输入图像',a);boxes=[];scores=[]
    if p['method']=='模板匹配':
        if b is None:b=read_image(S/'samples/vehicle-1-0.png')
        b=small(b,100)
        if b.shape[0]>a.shape[0] or b.shape[1]>a.shape[1]:raise ValueError('模板尺寸不能大于输入图像')
        response=cv2.matchTemplate(gray(a),gray(b),cv2.TM_CCOEFF_NORMED);r.image('模板',b);r.image('模板响应图',response);ys,xs=np.where(response>=float(p['threshold']))
        for y,x in zip(ys,xs):boxes.append([x,y,x+b.shape[1],y+b.shape[0]]);scores.append(float(response[y,x]))
    else:
        model=joblib.load(S/'weights/vehicle_svm.joblib');step=int(p['step']);features=[];allboxes=[]
        for size in [64,96,128]:
            for y in range(0,a.shape[0]-size+1,step):
                for x in range(0,a.shape[1]-size+1,step):features.append(vehicle_feature(a[y:y+size,x:x+size]));allboxes.append([x,y,x+size,y+size])
        if features:
            z=model.decision_function(np.asarray(features));ids=np.where(z>0)[0];boxes=[allboxes[i] for i in ids];scores=[float(z[i]) for i in ids];r.data['metrics']['扫描窗口']=len(features)
        from skimage.feature import hog
        _,hv=hog(gray(cv2.resize(a,(256,128))),orientations=9,pixels_per_cell=(8,8),cells_per_block=(2,2),visualize=True);r.image('HOG 梯度方向',hv)
    if boxes:
        keep=nms(torch.tensor(boxes,dtype=torch.float32),torch.tensor(scores,dtype=torch.float32),.35)[:100].tolist();boxes=[boxes[i] for i in keep];scores=[scores[i] for i in keep]
    r.image('窗口检测结果',draw_boxes(a,boxes,[f'{v:.2f}' for v in scores]));r.data['metrics']['保留目标']=len(boxes);evidence(r,'vehicle')

RUNNERS={'lenet':lenet,'cifar100':cifar100,'fcn':fcn,'fasterrcnn':fasterrcnn,'maskrcnn':maskrcnn,'yolov1':yolov1,'yolov3':yolov3,'bovw':bovw,'vehicle':vehicle}
