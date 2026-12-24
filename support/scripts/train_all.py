"""Reproducible CPU training/evaluation. Every report states its actual scope."""
import sys, os, time, json, zipfile, argparse, pickle
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'runtime'))
os.environ['OMP_NUM_THREADS']='4'
import torch, numpy as np, cv2
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from common import SUPPORT as S,save_json,read_image,import_file
from networks import LeNet,FCN,GridYoloV1,yolo_v1_loss
torch.set_num_threads(4)
torch.manual_seed(42); np.random.seed(42)

def report(name,data):
    save_json(S/'reports'/f'{name}.json',data)
    print(name,json.dumps({k:v for k,v in data.get('test',{}).items() if k!='confusion'}),flush=True)

def classification_eval(net,loader,classes):
    net.eval();cm=np.zeros((classes,classes),np.int64);loss=0;n=0
    with torch.inference_mode():
        for x,y in loader:
            z=net(x);loss+=nn.functional.cross_entropy(z,y,reduction='sum').item();p=z.argmax(1)
            np.add.at(cm,(y.numpy(),p.numpy()),1);n+=len(y)
    return {'loss':loss/n,'accuracy':float(np.trace(cm)/cm.sum()),'count':n,'confusion':cm.tolist()}

def lenet():
    from torchvision.datasets import MNIST
    from torchvision.transforms import Compose,ToTensor,Normalize
    tf=Compose([ToTensor(),Normalize((.1307,),(.3081,))])
    train=MNIST(S/'datasets',train=True,download=True,transform=tf)
    test=MNIST(S/'datasets',train=False,download=True,transform=tf)
    # A fixed validation split is distinct from the final test set.
    tr,va=torch.utils.data.random_split(train,[55000,5000],generator=torch.Generator().manual_seed(42))
    dl=DataLoader(tr,batch_size=128,shuffle=True);vl=DataLoader(va,batch_size=256)
    net=LeNet();opt=torch.optim.Adam(net.parameters(),lr=.001);history=[]
    for epoch in range(1,6):
        net.train();total=0;correct=0;n=0
        for x,y in dl:
            opt.zero_grad();z=net(x);loss=nn.functional.cross_entropy(z,y);loss.backward();opt.step()
            total+=loss.item()*len(y);correct+=(z.argmax(1)==y).sum().item();n+=len(y)
        v=classification_eval(net,vl,10);history.append({'epoch':epoch,'loss':total/n,'accuracy':correct/n,'val_loss':v['loss'],'val_accuracy':v['accuracy']});print('LeNet',history[-1],flush=True)
    torch.save(net.state_dict(),S/'weights/lenet.pth')
    report('lenet',{'model':'LeNet-5 PyTorch','source':'MNIST official train/test','seed':42,'train_count':55000,'validation_count':5000,'epochs':5,'history':history,'test':classification_eval(net,DataLoader(test,batch_size=256),10),'architecture':str(net),'parameters':sum(p.numel() for p in net.parameters())})

def cifar():
    m=import_file('course_cifar',S/'sources/cifar_resnet.py');net=m.resnet18()
    net.load_state_dict(torch.load(S/'weights/cifar100_resnet18.pth',map_location='cpu',weights_only=True))
    from torchvision.datasets import CIFAR100
    from torchvision.transforms import Compose,ToTensor,Normalize
    tf=Compose([ToTensor(),Normalize((.5071,.4867,.4408),(.2675,.2565,.2761))])
    test=CIFAR100(S/'datasets/_cifar',train=False,transform=tf,download=False) if (S/'datasets/_cifar/cifar-100-python').exists() else None
    # Course data is already unpacked in a stable self-contained location.
    d=pickle.load(open(S/'datasets/cifar100/test','rb'),encoding='bytes');x=d[b'data'].reshape(-1,3,32,32).astype('float32')/255
    x=(x-np.array([.5071,.4867,.4408],np.float32)[None,:,None,None])/np.array([.2675,.2565,.2761],np.float32)[None,:,None,None]
    test=TensorDataset(torch.from_numpy(x),torch.tensor(d[b'fine_labels']))
    result=classification_eval(net,DataLoader(test,batch_size=128),100)
    # Evaluate existing genuine trained checkpoint without inventing a history.
    report('cifar100',{'model':'course ResNet18','source':'existing resnet18-10-regular checkpoint; training history not supplied','checkpoint_epochs':10,'test':result,'architecture':str(net),'parameters':sum(p.numel() for p in net.parameters())})
    for i in range(20):cv2.imencode('.png',d[b'data'][i].reshape(3,32,32).transpose(1,2,0)[:,:,::-1])[1].tofile(str(S/'samples'/f'cifar-{i}.png'))

def vehicle_feature(a):
    from skimage.feature import hog
    a=cv2.resize(a,(64,64));c=cv2.cvtColor(a,cv2.COLOR_BGR2YCrCb)
    return np.concatenate([cv2.resize(c,(16,16)).ravel()/255,*[np.histogram(c[:,:,i],bins=16,range=(0,256))[0]/4096 for i in range(3)],*[hog(c[:,:,i],orientations=9,pixels_per_cell=(8,8),cells_per_block=(2,2),feature_vector=True) for i in range(3)]])

def vehicle():
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    from sklearn.metrics import accuracy_score,confusion_matrix
    import joblib
    X=[];Y=[]
    for label,name in enumerate(['non-vehicles','vehicles']):
        with zipfile.ZipFile(S/'datasets'/f'{name}.zip') as z:
            names=sorted(n for n in z.namelist() if n.lower().endswith('.png') and '__MACOSX' not in n and not Path(n).name.startswith('._'))
            for i,n in enumerate(names):
                a=cv2.imdecode(np.frombuffer(z.read(n),np.uint8),1)
                if a is None:continue
                X.append(vehicle_feature(a));Y.append(label)
                if i<3:cv2.imencode('.png',a)[1].tofile(str(S/'samples'/f'vehicle-{label}-{i}.png'))
        print(name,len(names),flush=True)
    X=np.asarray(X,dtype=np.float32);Y=np.asarray(Y)
    tr,te=train_test_split(np.arange(len(Y)),test_size=.2,stratify=Y,random_state=42)
    model=make_pipeline(StandardScaler(),LinearSVC(C=.1,max_iter=5000,dual=False,random_state=42));model.fit(X[tr],Y[tr]);pred=model.predict(X[te]);joblib.dump(model,S/'weights/vehicle_svm.joblib')
    report('vehicle',{'model':'HOG + YCrCb spatial/histogram + LinearSVC','seed':42,'train_count':len(tr),'test':{'count':len(te),'accuracy':float(accuracy_score(Y[te],pred)),'confusion':confusion_matrix(Y[te],pred).tolist()},'split_note':'stratified image split; adjacent video frames may be correlated'})

def descriptors(a,kind):
    g=cv2.cvtColor(cv2.resize(a,(160,160)),cv2.COLOR_BGR2GRAY)
    detector=cv2.SIFT_create(nfeatures=100) if kind=='SIFT' else cv2.ORB_create(nfeatures=150,edgeThreshold=8)
    _,d=detector.detectAndCompute(g,None)
    return d.astype(np.float32) if d is not None else np.zeros((1,128 if kind=='SIFT' else 32),np.float32)

def bovw():
    import joblib
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.metrics import accuracy_score,confusion_matrix
    root=S/'datasets/bovw';files={};classes=sorted(p.name for p in (root/'train').iterdir() if p.is_dir())
    for split in ['train','test']:
        files[split]=[(p,classes.index(p.parent.name)) for p in sorted((root/split).rglob('*')) if p.suffix.lower() in ['.jpg','.png','.jpeg'] and p.parent.name in classes]
    allh={};vocab={}
    for kind in ['SIFT','ORB']:
        raw={split:[descriptors(read_image(p),kind) for p,_ in files[split]] for split in files}
        matrix=np.concatenate(raw['train']); matrix=matrix[np.random.default_rng(42).choice(len(matrix),min(30000,len(matrix)),replace=False)]
        km=MiniBatchKMeans(32,random_state=42,n_init=3,batch_size=512).fit(matrix);vocab[kind]=km
        allh[kind]={split:np.asarray([np.bincount(km.predict(d),minlength=32)/len(d) for d in raw[split]]) for split in files}
    results=[];models={};yt=np.array([y for _,y in files['train']]);yv=np.array([y for _,y in files['test']])
    for kinds in [('SIFT',),('ORB',),('SIFT','ORB')]:
        label='+'.join(kinds);net=make_pipeline(StandardScaler(),SVC(C=10,kernel='rbf',probability=True,random_state=42));net.fit(np.concatenate([allh[k]['train'] for k in kinds],1),yt)
        pred=net.predict(np.concatenate([allh[k]['test'] for k in kinds],1));models[label]=net
        results.append({'features':label,'dimensions':32*len(kinds),'accuracy':float(accuracy_score(yv,pred)),'confusion':confusion_matrix(yv,pred,labels=range(len(classes))).tolist()})
    joblib.dump({'vocab':vocab,'models':models,'classes':classes},S/'weights/bovw.joblib')
    report('bovw',{'model':'visual words + SVM','classes':classes,'train_count':len(yt),'test':{'count':len(yv),'comparisons':results},'note':'codebook is fitted only on training descriptors; ORB uses float descriptors with Euclidean k-means'})

def shapes():
    from PIL import Image,ImageDraw
    rng=np.random.default_rng(42);root=S/'datasets/shapes';root.mkdir(exist_ok=True)
    records=[]
    for i in range(384):
        a=Image.new('RGB',(112,112),(24,29,38));draw=ImageDraw.Draw(a);cls=int(rng.integers(3));w,h=rng.integers(18,54,2);x=int(rng.integers(2,110-w));y=int(rng.integers(2,110-h));box=[x,y,x+int(w),y+int(h)];color=tuple(int(c) for c in rng.integers(90,256,3))
        if cls==0:draw.rectangle(box,fill=color)
        elif cls==1:draw.ellipse(box,fill=color)
        else:draw.polygon([(x+int(w)//2,y),(x,y+int(h)),(x+int(w),y+int(h))],fill=color)
        p=root/f'{i:04d}.png';a.save(p);records.append({'file':p.name,'class':cls,'box':box,'split':'train' if i<256 else 'val' if i<320 else 'test'})
    save_json(root/'annotations.json',{'seed':42,'classes':['rectangle','ellipse','triangle'],'images':records})
    return records

def yolo1():
    records=shapes();images=[];targets=[]
    for r in records:
        a=read_image(S/'datasets/shapes'/r['file']);images.append(a[:,:,::-1].copy().transpose(2,0,1)/255)
        x1,y1,x2,y2=r['box'];cx=(x1+x2)/224;cy=(y1+y2)/224;gx=min(6,int(cx*7));gy=min(6,int(cy*7));t=np.zeros((7,7,8),np.float32);t[gy,gx,r['class']]=1;t[gy,gx,3:]=[1,cx*7-gx,cy*7-gy,(x2-x1)/112,(y2-y1)/112];targets.append(t)
    X=torch.tensor(np.asarray(images),dtype=torch.float32);Y=torch.tensor(np.asarray(targets));net=GridYoloV1();opt=torch.optim.Adam(net.parameters(),lr=.001);hist=[]
    for epoch in range(1,41):
        net.train();total=0
        for ids in torch.randperm(256).split(16):
            opt.zero_grad();loss=yolo_v1_loss(net(X[ids]),Y[ids]);loss.backward();opt.step();total+=loss.item()*len(ids)
        net.eval()
        with torch.no_grad():v=yolo_v1_loss(net(X[256:320]),Y[256:320]).item()
        hist.append({'epoch':epoch,'loss':total/256,'val_loss':v})
        if epoch%5==0:print('YOLOv1',hist[-1],flush=True)
    torch.save(net.state_dict(),S/'weights/yolov1_shapes.pth')
    from deep import decode_yolo1,detection_metrics
    preds=[]
    with torch.no_grad():
        for out in net(X[320:]):preds.append(decode_yolo1(out,.15,112,112))
    report('yolov1',{'model':'compact YOLO v1 S7 B2 C3','architecture':str(net),'parameters':sum(p.numel() for p in net.parameters()),'train_count':256,'validation_count':64,'epochs':40,'history':hist,'test':detection_metrics(preds,records[320:]),'scope':'generated geometric shapes; compact CPU backbone, not original 24-layer YOLO or a COCO detector'})

def fcn():
    import h5py
    from PIL import Image
    root=S/'sources/Keras-FCN-main/data';names=sorted((root/'images_png').glob('*.jpg'))
    if not names:names=sorted((root/'images_png').glob('*'))
    names=np.random.default_rng(42).permutation(names).tolist();size=128;X=[];Y=[]
    for p in names:
        lp=root/'labels_png'/(p.stem+'.png')
        if not lp.exists():continue
        a=cv2.resize(read_image(p),(size,size)).astype(np.float32)-np.array([103.939,116.779,123.68],np.float32)
        y=np.array(Image.open(lp).resize((size,size),Image.Resampling.NEAREST)).astype(np.int64)
        X.append(a.transpose(2,0,1));Y.append(y)
    X=torch.from_numpy(np.asarray(X));Y=torch.from_numpy(np.asarray(Y));n=len(X);nt=int(n*.7);nv=int(n*.15)
    save_json(S/'datasets/fcn_split.json',{'seed':42,'train':[str(p.relative_to(S)) for p in names[:nt]],'val':[str(p.relative_to(S)) for p in names[nt:nt+nv]],'test':[str(p.relative_to(S)) for p in names[nt+nv:]]})
    base=FCN(32)
    with h5py.File(S/'weights/vgg16_encoder.h5','r') as h:
        layers=[m for m in base.encoder if isinstance(m,nn.Conv2d)]
        keys=[f'block{b}_conv{c}' for b,count in enumerate([2,2,3,3,3],1) for c in range(1,count+1)]
        for conv,k in zip(layers,keys):
            group=h[k];found={}
            group.visititems(lambda name,obj:found.update({name:obj[()]}) if isinstance(obj,h5py.Dataset) else None)
            kernel=next(v for v in found.values() if v.ndim==4);bias=next(v for v in found.values() if v.ndim==1)
            conv.weight.data.copy_(torch.from_numpy(kernel.transpose(3,2,0,1)));conv.bias.data.copy_(torch.from_numpy(bias))
    base.encoder.eval()
    for p in base.encoder.parameters():p.requires_grad=False
    cached=[[],[],[]]
    with torch.inference_mode():
        for batch in X.split(16):
            for out,f in zip(cached,base.encode(batch)):out.append(f.clone())
    feats=[torch.cat(v) for v in cached]
    weights=torch.bincount(Y[:nt][Y[:nt]!=255].flatten(),minlength=21).float();weights=1/torch.sqrt(weights.clamp(min=1));weights/=weights.mean()
    def evaluate(net,ids):
        cm=torch.zeros(21,21,dtype=torch.int64);loss=0
        with torch.inference_mode():
            for idx in ids.split(16):
                z=net.decode([f[idx] for f in feats],(size,size));loss+=nn.functional.cross_entropy(z,Y[idx],ignore_index=255).item()*len(idx)
                pred=z.argmax(1);valid=Y[idx]!=255;cm+=torch.bincount(21*Y[idx][valid]+pred[valid],minlength=441).reshape(21,21)
        c=cm.numpy();un=c.sum(0)+c.sum(1)-c.diagonal();valid=un>0
        return {'loss':loss/len(ids),'pixel_accuracy':float(c.trace()/c.sum()),'mean_iou':float((c.diagonal()[valid]/un[valid]).mean()),'count':len(ids),'confusion':c.tolist()}
    for stride in [32,16,8]:
        net=FCN(stride);net.encoder.load_state_dict(base.encoder.state_dict())
        for p in net.encoder.parameters():p.requires_grad=False
        opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=1e-4);hist=[]
        for epoch in range(1,6):
            net.train();total=0
            for idx in torch.randperm(nt).split(16):
                opt.zero_grad();z=net.decode([f[idx].clone() for f in feats],(size,size));loss=nn.functional.cross_entropy(z,Y[idx],weight=weights,ignore_index=255);loss.backward();opt.step();total+=loss.item()*len(idx)
            net.eval();v=evaluate(net,torch.arange(nt,nt+nv));hist.append({'epoch':epoch,'loss':total/nt,'val_loss':v['loss'],'val_pixel_accuracy':v['pixel_accuracy'],'val_mean_iou':v['mean_iou']});print('FCN',stride,hist[-1],flush=True)
        torch.save(net.state_dict(),S/'weights'/f'fcn{stride}.pth')
        report(f'fcn{stride}',{'model':f'VGG16 compact FCN{stride}','parameters':sum(p.numel() for p in net.parameters()),'source':'Keras-FCN supplied Pascal VOC supplementary 676 images','train_count':nt,'validation_count':nv,'epochs':5,'history':hist,'test':evaluate(net,torch.arange(nt+nv,n)),'scope':'128x128, frozen ImageNet VGG16 encoder, classifier width 256, bilinear upsampling; not full SBD training or original Keras 4096-wide FCN'})

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tasks',nargs='*',default=['lenet','cifar','vehicle','bovw','yolo1','fcn']);args=ap.parse_args()
    for name in args.tasks:
        start=time.time()
        try:globals()[name]();print('DONE',name,round(time.time()-start,1),flush=True)
        except Exception:
            import traceback;traceback.print_exc();raise
