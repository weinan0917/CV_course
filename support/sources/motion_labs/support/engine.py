"""七项实验的共享推理实现。各实验 run.py 是学生操作入口。"""
from pathlib import Path
import argparse, ast, base64, contextlib, csv, hashlib, io, json, os, re, shutil, subprocess, sys, time, types, uuid

ROOT = Path(__file__).resolve().parents[1]
_runtime=ROOT/'support/runtime'
_runtime.mkdir(exist_ok=True)
(_runtime/'yolov5').mkdir(exist_ok=True)
os.environ.setdefault('YOLOV5_CONFIG_DIR',str(_runtime/'yolov5'))
os.environ.setdefault('MPLCONFIGDIR',str(_runtime/'matplotlib'))
os.environ.setdefault('YOLOv5_AUTOINSTALL','false')
LABS = json.loads((ROOT / 'support/labs.json').read_text(encoding='utf-8'))
_CACHE = {}

def metadata(lab):
    return next(x for x in LABS if x['id'] == str(lab))

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def image_read(path):
    import cv2, numpy as np
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None: raise ValueError(f'无法读取图片：{path}')
    return image

def image_write(path, image):
    import cv2
    ok, data = cv2.imencode(Path(path).suffix or '.png', image)
    if not ok: raise RuntimeError('图片编码失败')
    data.tofile(str(path))

def device_name(requested='auto'):
    import torch
    if requested == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('加速卡不可用。请选择 cpu，或检查对应的 PyTorch 安装。')
    device = 'cuda:0' if requested != 'cpu' and torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    return torch.device(device)

def upstream(name):
    return ROOT / 'support/upstream' / name

def ffmpeg_path():
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, RuntimeError): return None

def encode_video(raw):
    """生成浏览器可播放的 H.264；编码器不可用时保留可下载的原文件。"""
    raw = Path(raw); binary = ffmpeg_path()
    if not binary: return raw
    dest = raw.with_name(raw.stem.removesuffix('_raw') + '.mp4')
    cmd = [binary, '-y', '-loglevel', 'error', '-i', str(raw), '-an', '-c:v', 'libx264',
           '-preset', 'fast', '-crf', '23', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(dest)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode:
        print('视频转码未完成，保留原视频：', result.stderr[-400:]); return raw
    raw.unlink(); return dest

def video_writer(path, fps, size):
    import cv2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps or 25, size)
    if not writer.isOpened(): raise RuntimeError(f'无法创建视频：{path}')
    return writer

def detector(requested):
    import torch
    dev = device_name(requested); key = ('detector', str(dev))
    if key not in _CACHE:
        sys.path.insert(0, str(upstream('yolov5')))
        from models.common import DetectMultiBackend
        _CACHE[key] = DetectMultiBackend(str(ROOT / 'support/pretrained/yolov5s.pt'), device=dev, fp16=False)
    return _CACHE[key], dev

def person_boxes(frame, requested, max_people=20):
    import numpy as np, torch
    model, dev = detector(requested)
    from utils.augmentations import letterbox
    from utils.general import non_max_suppression, scale_boxes
    im = letterbox(frame, 640, stride=32, auto=False)[0]
    tensor = torch.from_numpy(np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1))).to(dev).float() / 255
    with torch.inference_mode():
        det = non_max_suppression(model(tensor.unsqueeze(0)), .3, .45, classes=[0], max_det=max_people)[0]
    det = det.clone()
    if len(det): det[:, :4] = scale_boxes(tensor.shape[1:], det[:, :4], frame.shape).round()
    return det.cpu().tolist()

def pose_model(requested):
    import torch, torchvision.models as tm
    from unittest.mock import patch
    dev = device_name(requested); key = ('pose', str(dev))
    if key in _CACHE: return _CACHE[key], dev
    sys.path.insert(0, str(upstream('AlphaPose')))
    package = types.ModuleType('alphapose.models')
    package.__path__ = [str(upstream('AlphaPose') / 'alphapose/models')]
    sys.modules['alphapose.models'] = package
    from alphapose.models.fastpose import FastPose
    original = tm.resnet50
    # 后面完整加载姿态权重，因此这里不重复下载 ImageNet 权重。
    with patch.object(tm, 'resnet50', lambda **kw: original(weights=None)):
        model = FastPose(PRESET={'NUM_JOINTS': 17}, NUM_LAYERS=50)
    checkpoint = ROOT / '01_alphapose/pretrained/fast_res50_256x192.pth'
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if 'state_dict' in state: state = state['state_dict']
    model.load_state_dict({k.removeprefix('module.'): v for k, v in state.items()})
    _CACHE[key] = model.eval().to(dev)
    return _CACHE[key], dev

COCO_EDGES = [(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]

def estimate_pose(frame, requested):
    import cv2, numpy as np, torch
    model, dev = pose_model(requested)
    from alphapose.utils.bbox import _box_to_center_scale, _center_scale_to_box
    from alphapose.utils.transforms import get_affine_transform, im_to_torch, heatmap_to_coord_simple
    detections = person_boxes(frame, requested, 5); inputs = []; boxes = []; crops = []
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    for x1,y1,x2,y2,conf,cls in detections:
        if x2 <= x1 or y2 <= y1: continue
        center, scale = _box_to_center_scale(x1,y1,x2-x1,y2-y1,192/256)
        transform = get_affine_transform(center, scale, 0, [192,256])
        inp = im_to_torch(cv2.warpAffine(rgb, transform, (192,256), flags=cv2.INTER_LINEAR))
        inp[0].add_(-.406); inp[1].add_(-.457); inp[2].add_(-.480)
        inputs.append(inp); boxes.append(([x1,y1,x2,y2],conf)); crops.append(_center_scale_to_box(center,scale))
    if not inputs: return []
    with torch.inference_mode(): heatmaps = model(torch.stack(inputs).to(dev)).cpu()
    results = []
    for hm, (box,conf), crop in zip(heatmaps,boxes,crops):
        coords, scores = heatmap_to_coord_simple(hm, crop)
        results.append({'bbox':box,'detector_score':conf,'keypoints':np.concatenate([coords,scores],axis=1).tolist()})
    return results

def draw_joints(frame, kps, color=(0,255,0)):
    import cv2, numpy as np
    kps = np.asarray(kps)
    for a,b in COCO_EDGES:
        if min(kps[a,2],kps[b,2]) > .15:
            cv2.line(frame, tuple(kps[a,:2].astype(int)), tuple(kps[b,:2].astype(int)), color, 2)
    for x,y,score in kps:
        if score > .15: cv2.circle(frame,(int(x),int(y)),3,color,-1)
    return frame

def alphapose(source, out, requested, limit=0, **kwargs):
    import cv2
    records=[]
    if source.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'}:
        frame=image_read(source); people=estimate_pose(frame,requested)
        for p in people: draw_joints(frame,p['keypoints'])
        image_write(out/'pose.png',frame); records=[{'image':source.name,'people':people}]
        info={'images':1,'people':len(people)}
    else:
        cap=cv2.VideoCapture(str(source)); assert cap.isOpened(), '视频无法打开'
        w,h=int(cap.get(3)),int(cap.get(4));fps=cap.get(5) or 25
        writer=video_writer(out/'pose_raw.mp4',fps,(w,h)); n=0
        try:
            while not limit or n<limit:
                ok,frame=cap.read()
                if not ok: break
                people=estimate_pose(frame,requested);records.append({'frame':n,'people':people})
                for p in people: draw_joints(frame,p['keypoints'])
                writer.write(frame)
                if n in [0,50,100,200]: image_write(out/f'frame_{n:04}.jpg',frame)
                n+=1
                if n%25==0: print('姿态识别已处理',n,'帧',flush=True)
        finally: cap.release();writer.release()
        if not n: raise ValueError('视频没有可读取的帧')
        encode_video(out/'pose_raw.mp4');info={'frames':n,'people_frame_detections':sum(len(x['people']) for x in records)}
    write_json(out/'keypoints.json',records)
    return dict(info,model='AlphaPose FastPose ResNet50 COCO-17',detector='YOLOv5s',device=str(device_name(requested)))

def i3d(source, out, requested, limit=0, **kwargs):
    import cv2, numpy as np, torch
    sys.path.insert(0,str(upstream('i3d')))
    from pytorch_i3d import InceptionI3d
    dev=device_name(requested);key=('i3d',str(dev))
    if key not in _CACHE:
        m=InceptionI3d(400,in_channels=3)
        m.load_state_dict(torch.load(ROOT/'03_i3d/pretrained/rgb_imagenet.pt',map_location='cpu',weights_only=True))
        _CACHE[key]=m.eval().to(dev)
    model=_CACHE[key];labels=(upstream('i3d')/'label_map.txt').read_text().splitlines()
    cap=cv2.VideoCapture(str(source));assert cap.isOpened(),'视频无法打开'
    fps=cap.get(5) or 30;frames=[];allowed=min(int(fps*10),limit) if limit else int(fps*10)
    while len(frames)<allowed:
        ok,frame=cap.read()
        if not ok:break
        h,w=frame.shape[:2];s=256/min(h,w);frame=cv2.resize(frame,(round(w*s),round(h*s)))
        h,w=frame.shape[:2];frame=frame[(h-224)//2:(h-224)//2+224,(w-224)//2:(w-224)//2+224]
        frames.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:raise ValueError('视频没有可读取的帧')
    scores=[]
    with torch.inference_mode():
        for start in np.linspace(0,max(0,len(frames)-64),3).astype(int):
            idx=np.minimum(np.arange(start,start+64),len(frames)-1)
            x=np.stack([frames[i] for i in idx]).astype(np.float32)/127.5-1
            scores.append(model(torch.from_numpy(x.transpose(3,0,1,2).copy()).unsqueeze(0).to(dev)).mean(2).softmax(1).cpu()[0])
    values,indices=torch.stack(scores).mean(0).topk(5)
    top5=[{'label':labels[i],'probability':float(v)} for v,i in zip(values,indices)]
    write_json(out/'predictions.json',top5)
    cap=cv2.VideoCapture(str(source));w,h=int(cap.get(3)),int(cap.get(4));writer=video_writer(out/'classified_raw.mp4',fps,(w,h));n=0
    try:
        while not limit or n<limit:
            ok,frame=cap.read()
            if not ok:break
            cv2.rectangle(frame,(0,0),(w,38),(0,0,0),-1)
            cv2.putText(frame,top5[0]['label'],(8,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),1)
            writer.write(frame)
            if n==0:image_write(out/'prediction.jpg',frame)
            n+=1
    finally:cap.release();writer.release()
    encode_video(out/'classified_raw.mp4')
    return {'frames':n,'sampled_frames':len(frames),'top5':top5,'device':str(dev),'model':'Inception-I3D RGB Kinetics-400','sampling':'First 10 seconds; three 64-frame windows; repeat final frame for short clips'}

def optical_flow(source,out,requested,limit=0,**kwargs):
    import cv2,numpy as np
    cv2.setNumThreads(2);cap=cv2.VideoCapture(str(source));ok,first=cap.read()
    if not ok:raise ValueError('视频没有可读取的帧')
    h,w=first.shape[:2];fps=cap.get(5) or 25;writer=video_writer(out/'flow_raw.mp4',fps,(w,h))
    prev=cv2.cvtColor(first,cv2.COLOR_BGR2GRAY);mask=np.zeros_like(first);mask[...,1]=255;n=0;stats=[]
    try:
        while not limit or n<max(0,limit-1):
            ok,frame=cap.read()
            if not ok:break
            gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            flow=cv2.calcOpticalFlowFarneback(prev,gray,None,.5,3,15,3,5,1.2,0)
            magnitude,angle=cv2.cartToPolar(flow[...,0],flow[...,1])
            mask[...,0]=angle*180/np.pi/2;mask[...,2]=cv2.normalize(magnitude,None,0,255,cv2.NORM_MINMAX)
            rgb=cv2.cvtColor(mask,cv2.COLOR_HSV2BGR);writer.write(rgb)
            if n in [0,200,500]:image_write(out/f'flow_{n:04}.jpg',rgb)
            stats.append([n+1,float(magnitude.mean()),float(magnitude.max())]);prev=gray;n+=1
    finally:cap.release();writer.release()
    if not n:raise ValueError('光流至少需要两帧视频')
    encode_video(out/'flow_raw.mp4')
    with (out/'motion.csv').open('w',newline='',encoding='utf-8-sig') as f:
        c=csv.writer(f);c.writerow(['frame','mean_magnitude','max_magnitude']);c.writerows(stats)
    return {'input_frames':n+1,'output_frames':n,'algorithm':'Farneback; parameters from supplied opticalflow.ipynb','device':'CPU'}

def tracking(source,out,requested,limit=0,**kwargs):
    import cv2,torch
    from deep_sort_realtime.deepsort_tracker import DeepSort
    dev=device_name(requested)
    tracker=DeepSort(max_age=30,n_init=3,embedder='mobilenet',embedder_gpu=dev.type=='cuda',half=False,bgr=True)
    cap=cv2.VideoCapture(str(source));assert cap.isOpened(),'视频无法打开'
    w,h=int(cap.get(3)),int(cap.get(4));fps=cap.get(5) or 25;writer=video_writer(out/'tracking_raw.mp4',fps,(w,h));n=0;ids=set();rows=0
    with (out/'tracks.csv').open('w',newline='',encoding='utf-8-sig') as f:
        c=csv.writer(f);c.writerow(['frame','track_id','x1','y1','x2','y2'])
        try:
            while not limit or n<limit:
                ok,frame=cap.read()
                if not ok:break
                detections=[]
                for x1,y1,x2,y2,score,cls in person_boxes(frame,requested,100):
                    if x2>x1 and y2>y1:detections.append(([x1,y1,x2-x1,y2-y1],score,'person'))
                for track in tracker.update_tracks(detections,frame=frame):
                    if not track.is_confirmed() or track.time_since_update>0:continue
                    x1,y1,x2,y2=map(int,track.to_ltrb());tid=track.track_id;ids.add(tid);rows+=1
                    c.writerow([n,tid,x1,y1,x2,y2]);cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
                    cv2.putText(frame,f'person ID:{tid}',(x1,max(20,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,0),2)
                writer.write(frame)
                if n in [0,200,500]:image_write(out/f'frame_{n:04}.jpg',frame)
                n+=1
                if n%100==0:print('跟踪已处理',n,'帧',flush=True)
        finally:cap.release();writer.release()
    if not n:raise ValueError('视频没有可读取的帧')
    encode_video(out/'tracking_raw.mp4')
    return {'frames':n,'unique_track_ids':len(ids),'track_rows':rows,'device':str(dev),'detector':'YOLOv5s v7.0','tracker':'Deep SORT realtime 1.3.2 / MobileNetV2'}

def joint_kalman(source,out,requested,limit=0,keypoints=None,**kwargs):
    import cv2,numpy as np,importlib.util
    module=upstream('Kalman-Filter-Image')/'kalman.py'
    spec=importlib.util.spec_from_file_location('original_joint_kalman',module);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    cap=cv2.VideoCapture(str(source));assert cap.isOpened(),'视频无法打开'
    w,h=int(cap.get(3)),int(cap.get(4));fps=cap.get(5) or 25;writer=video_writer(out/'joints_raw.mp4',fps,(w*2,h))
    filters=[mod.KF2d(dt=1) for _ in range(17)];states=[np.zeros(4) for _ in range(17)];covs=[np.eye(4) for _ in range(17)]
    stored=read_json(keypoints) if keypoints else None
    if isinstance(stored,dict):stored=stored['frames']
    center=None;n=0;rows=[]
    try:
        while not limit or n<limit:
            ok,frame=cap.read()
            if not ok:break
            if stored is not None:
                if n>=len(stored):raise ValueError('关键点 JSON 帧数少于输入视频')
                people=stored[n]['people']
            else:people=estimate_pose(frame,requested)
            raw=np.zeros((17,3))
            if people:
                candidates=[np.asarray(p['keypoints'],dtype=float) for p in people]
                def mid(k):return k[k[:,2]>.15,:2].mean(0) if (k[:,2]>.15).any() else np.array([w/2,h/2])
                raw=min(candidates,key=lambda k:np.linalg.norm(mid(k)-center)) if center is not None else max(candidates,key=lambda k:k[:,2].sum())
                center=mid(raw)
            filtered=np.zeros((17,3))
            for j,z in enumerate(raw):
                valid=z[2]>.15;obs=z[:2].astype(int).astype(float) if valid else np.zeros(2)
                states[j],covs[j],point=filters[j].process(states[j],covs[j],obs)
                filtered[j]=[point[0],point[1],1 if point!=(0,0) else 0]
                rows.append([n,j,*z,*point,int(valid)])
            left=draw_joints(frame.copy(),raw,(0,0,255));right=draw_joints(frame.copy(),filtered,(0,255,0))
            cv2.putText(left,'Raw keypoints',(8,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,255),2)
            cv2.putText(right,'Kalman keypoints',(8,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,0),2)
            combined=np.hstack([left,right]);writer.write(combined)
            if n in [0,50,100,200]:image_write(out/f'comparison_{n:04}.jpg',combined)
            n+=1
    finally:cap.release();writer.release()
    if not n:raise ValueError('视频没有可读取的帧')
    encode_video(out/'joints_raw.mp4')
    with (out/'joint_trajectories.csv').open('w',newline='',encoding='utf-8-sig') as f:
        c=csv.writer(f);c.writerow(['frame','joint','raw_x','raw_y','confidence','filtered_x','filtered_y','visible']);c.writerows(rows)
    return {'frames':n,'joints':17,'filter':'Original Team-Neighborhood KF2d.process, dt=1 frame','input_keypoints':'Prepared OpenPose COCO-17 sample' if stored is not None else 'AlphaPose inference on uploaded video','device':'CPU filter; '+str(device_name(requested)) if stored is None else 'CPU'}

def openpose(source,out,requested,limit=0,openpose_bin=None,**kwargs):
    import cv2
    binary=ROOT/'02_openpose/support/openpose/bin/OpenPoseDemo.exe'
    if not binary.is_file():raise FileNotFoundError(binary)
    models=ROOT/'02_openpose/pretrained';jsondir=out/'keypoints';jsondir.mkdir()
    cmd=[str(binary),'--model_folder',str(models)+os.sep,'--model_pose','BODY_25','--display','0','--render_pose','1','--net_resolution','-1x160','--number_people_max','5','--write_json',str(jsondir)]
    if source.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'}:
        folder=out/'input';folder.mkdir();shutil.copy2(source,folder/source.name)
        rendered=out/'rendered';rendered.mkdir();cmd+=['--image_dir',str(folder),'--write_images',str(rendered)]
    else:
        if limit:
            cap=cv2.VideoCapture(str(source));w,h=int(cap.get(3)),int(cap.get(4));fps=cap.get(5) or 25
            writer=video_writer(out/'input_clip.mp4',fps,(w,h));n=0
            while n<limit:
                ok,frame=cap.read()
                if not ok:break
                writer.write(frame);n+=1
            cap.release();writer.release();source=out/'input_clip.mp4'
        cmd+=['--video',str(source),'--write_video',str(out/'pose_raw.avi')]
    env=os.environ.copy();env.setdefault('OPENBLAS_NUM_THREADS','4');env.setdefault('OMP_NUM_THREADS','4')
    blas=Path('/usr/lib/x86_64-linux-gnu/libopenblas.so')
    if sys.platform.startswith('linux') and blas.is_file():env.setdefault('LD_PRELOAD',str(blas))
    with (out/'openpose.log').open('w',encoding='utf-8') as log:
        completed=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=binary.parent,timeout=480)
    if completed.returncode:raise RuntimeError('OpenPose 运行失败，请查看本次目录的 openpose.log')
    people=0
    for p in jsondir.glob('*.json'):people+=len(read_json(p)['people'])
    if (out/'pose_raw.avi').exists():encode_video(out/'pose_raw.avi')
    return {'items':len(list(jsondir.glob('*.json'))),'people_item_detections':people,'model':'OpenPose BODY_25','net_resolution':'-1x160','device':'OpenPose native build backend','binary':str(binary)}

def kalman_notebooks(source,out,requested,notebook='Kalman-Filter-CV.ipynb',**kwargs):
    """顺序执行原作者代码单元并显式保存图像；不创建后台 Notebook 内核。"""
    import numpy as np,matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt,matplotlib.dates as mdates,datetime
    repo=upstream('Kalman');files=sorted(repo.glob('*.ipynb')) if notebook=='all' else [repo/notebook]
    allowed={p.name for p in repo.glob('*.ipynb')}
    if notebook!='all' and notebook not in allowed:raise ValueError('请选择随包提供的 Notebook 名称')
    records=[];old_ticks=(plt.xticks,plt.yticks);work=out/'work';work.mkdir()
    for p in repo.glob('*.csv'):shutil.copy2(p,work/p.name)
    def ticks(original):
        def wrapped(locations=None,labels=None,*args,**kw):
            if locations is not None and labels is not None and len(locations)!=len(labels):
                locations=np.asarray(locations)[:len(labels)] if len(locations)>=len(labels) else np.arange(len(labels))
            return original(locations,labels,*args,**kw)
        return wrapped
    def legacy_date(fmt):
        return lambda value:mdates.date2num(datetime.datetime.strptime(value.decode() if isinstance(value,bytes) else str(value),fmt))
    np.float=float;np.int=int;mdates.strpdate2num=legacy_date
    plt.xticks=ticks(old_ticks[0]);plt.yticks=ticks(old_ticks[1])
    original_cwd=Path.cwd()
    try:
        for p in files:
            print('执行原作者 Notebook：',p.name,flush=True);np.random.seed(42);nb=read_json(p);folder=out/p.stem;folder.mkdir();pictures=0;ns={'__name__':'__main__','np':np,'plt':plt,'mdates':mdates}
            os.chdir(work)
            for i,cell in enumerate(nb['cells']):
                if cell['cell_type']!='code':continue
                text=''.join(cell.get('source',[]));text='\n'.join(line for line in text.splitlines() if not line.lstrip().startswith('%'))
                text=text.replace('axisbg=','facecolor=').replace("'seaborn-whitegrid'","'seaborn-v0_8-whitegrid'")
                if p.name=='Adaptive-Kalman-Filter-CV.ipynb':text=text.replace('m/2','m//2').replace('m/4','m//4')
                cell['outputs']=[];cell['execution_count']=i+1;capture=io.StringIO();tree=ast.parse(text);last=tree.body[-1] if tree.body and isinstance(tree.body[-1],ast.Expr) else None
                class ScalarJacobian(ast.NodeTransformer):
                    def visit_Assign(self,node):
                        self.generic_visit(node)
                        if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and re.fullmatch(r'a\d{2}',node.targets[0].id):
                            node.value=ast.copy_location(ast.Call(func=ast.Name(id='float',ctx=ast.Load()),args=[node.value],keywords=[]),node.value)
                        return node
                tree=ast.fix_missing_locations(ScalarJacobian().visit(tree))
                if last:tree.body=tree.body[:-1]
                with contextlib.redirect_stdout(capture):
                    exec(compile(tree,str(p),'exec'),ns)
                    value=eval(compile(ast.Expression(last.value),str(p),'eval'),ns) if last else None
                if capture.getvalue():cell['outputs'].append({'output_type':'stream','name':'stdout','text':[capture.getvalue()]})
                if value is not None:cell['outputs'].append({'output_type':'execute_result','execution_count':i+1,'metadata':{},'data':{'text/plain':[str(value)]}})
                for number in plt.get_fignums():
                    figure=plt.figure(number);buf=io.BytesIO();figure.savefig(buf,format='png',dpi=120,bbox_inches='tight');data=buf.getvalue();pictures+=1
                    (folder/f'figure_{pictures:02}.png').write_bytes(data)
                    cell['outputs'].append({'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(data).decode(),'text/plain':['Matplotlib figure']}})
                plt.close('all')
            write_json(folder/(p.stem+'_executed.ipynb'),nb);records.append({'notebook':p.name,'figures':pictures,'code_cells':sum(c['cell_type']=='code' for c in nb['cells'])})
    finally:
        os.chdir(original_cwd);plt.xticks,plt.yticks=old_ticks;plt.close('all')
    return {'notebooks':records,'total_figures':sum(x['figures'] for x in records),'device':'CPU','repository':'balzer82/Kalman'}

RUNNERS={'01':alphapose,'02':openpose,'03':i3d,'04':optical_flow,'05':kalman_notebooks,'06':joint_kalman,'07':tracking}

def run(lab, input_path=None, output_dir=None, device='auto', max_frames=0, keypoints=None, notebook=None, openpose_bin=None):
    meta=metadata(lab);folder=ROOT/meta['folder'];start=time.time()
    source=Path(input_path).expanduser().resolve() if input_path else folder/meta['default_sample'] if meta.get('default_sample') else None
    if source and not source.is_file():raise FileNotFoundError(f'找不到输入：{source}')
    out=Path(output_dir).expanduser().resolve() if output_dir else folder/'results'/(time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
    out.mkdir(parents=True,exist_ok=False)
    if str(lab)=='06' and input_path is None and keypoints is None:keypoints=folder/'images/keypoints.json'
    kwargs={'limit':max_frames,'keypoints':keypoints,'openpose_bin':openpose_bin}
    if notebook:kwargs['notebook']=notebook
    details=RUNNERS[str(lab)](source,out,device,**kwargs)
    summary={'experiment':meta['name'],'mode':'pretrained_inference' if lab in ['01','02','03','07'] else 'classical_algorithm','input':str(source) if source else 'Original repository data','elapsed_seconds':round(time.time()-start,3),**details}
    write_json(out/'summary.json',summary)
    from report import write_report
    write_report(out,meta['name'],summary,reference=False)
    print('完成，结果目录：',out,flush=True)
    return {'output':str(out),'summary':summary}

def cli(lab):
    parser=argparse.ArgumentParser(description=metadata(lab)['name'])
    parser.add_argument('--input',help='自己的图片或视频路径；省略时使用随包样例')
    parser.add_argument('--output',help='新建的结果目录，不能指向已有目录')
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--max-frames',type=int,default=0,help='0 表示完整视频；正数用于短流程练习')
    parser.add_argument('--keypoints',help='实验06的COCO-17 JSON；上传新视频时可省略并由AlphaPose识别')
    parser.add_argument('--notebook',help='实验05的原作者Notebook名称；all表示全部10本')
    parser.add_argument('--openpose-bin',help='实验02的OpenPose原生可执行文件路径')
    args=parser.parse_args()
    if args.max_frames<0:parser.error('--max-frames 必须大于或等于0')
    run(lab,args.input,args.output,args.device,args.max_frames,args.keypoints,args.notebook,args.openpose_bin)

# Deep SORT 源码及其随包权重保留在 upstream 下。
sys.path.insert(0,str(ROOT/'support/upstream'))
