"""Isolated namespace for the course YOLOv3 implementation."""
from pathlib import Path
import sys,argparse,json
S=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(S/'runtime'))
import torch,cv2,numpy as np
from common import read_image,save_json,load_json
from deep import detection_metrics
sys.path.insert(0,str(S/'sources/yolov3'))
from darknet import YoloNet
from utils import postprocessing
torch.set_num_threads(4);torch.manual_seed(42)

def model(custom=False):
    net=YoloNet(128 if custom else 416,numClass=3 if custom else 80)
    if custom:net.load_state_dict(torch.load(S/'weights/yolov3_shapes.pth',map_location='cpu',weights_only=True))
    else:net.loadWeight(str(S/'sources/yolov3/weights/yolov3.weights'),format='darknet')
    return net.eval()

def predict(net,a,confidence=.25,nms=.45,dim=416):
    x=cv2.cvtColor(cv2.resize(a,(dim,dim)),cv2.COLOR_BGR2RGB).transpose(2,0,1).copy();x=torch.from_numpy(x).float()[None]/255
    with torch.no_grad():out=net(x);d=postprocessing(torch.cat(out,1),net.numClass,obj_conf_thr=confidence,nms_thr=nms,is_eval=False,use_nms=True)[0]
    h,w=a.shape[:2];rows=[]
    for v in d.tolist():
        x1,y1,x2,y2,obj,prob,c=v;rows.append({'class':int(c),'score':float(obj*prob),'box':[max(0,x1*w/dim),max(0,y1*h/dim),min(w,x2*w/dim),min(h,y2*h/dim)]})
    return rows

def train():
    sys.path.insert(0,str(S/'scripts'));from train_all import shapes
    records=shapes();old=model();net=YoloNet(128,numClass=3);state=old.state_dict();net.load_state_dict({k:v for k,v in state.items() if k in net.state_dict() and net.state_dict()[k].shape==v.shape},strict=False);del old
    for param in net.parameters():param.requires_grad=False
    for head in [net.pre_det1,net.pre_det2,net.pre_det3]:
        for param in head.mlist[-1].parameters():param.requires_grad=True
    opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=.003);X=[];Y=[]
    for r in records:
        a=read_image(S/'datasets/shapes'/r['file']);X.append(cv2.cvtColor(cv2.resize(a,(128,128)),cv2.COLOR_BGR2RGB).transpose(2,0,1)/255);x1,y1,x2,y2=r['box'];t=np.zeros((90,5),np.float32);t[0]=[r['class'],(x1+x2)/224,(y1+y2)/224,(x2-x1)/112,(y2-y1)/112];Y.append(t)
    X=torch.tensor(np.array(X),dtype=torch.float32);Y=torch.tensor(np.array(Y));history=[]
    # Keep pretrained BN statistics fixed when only the detection heads train.
    net.eval()
    for epoch in range(1,16):
        total=0
        for idx in torch.randperm(256).split(8):
            opt.zero_grad();loss=net(X[idx],Y[idx]);loss.backward();opt.step();total+=loss.item()*len(idx)
        with torch.no_grad():val=sum(net(X[idx],Y[idx]).item()*len(idx) for idx in torch.arange(256,320).split(8))/64
        history.append({'epoch':epoch,'loss':total/256,'val_loss':val});print('YOLOv3',history[-1],flush=True)
    torch.save(net.state_dict(),S/'weights/yolov3_shapes.pth');net.eval();preds=[predict(net,read_image(S/'datasets/shapes'/r['file']),.05,dim=128) for r in records[320:]]
    save_json(S/'reports/yolov3.json',{'model':'full Darknet53 YOLOv3, 3 shape classes','source':'COCO initialization; three prediction layers fine-tuned locally','train_count':256,'validation_count':64,'epochs':15,'history':history,'test':detection_metrics(preds,records[320:]),'scope':'112px generated shapes resized to 128px; backbone and neck frozen; three detection output convolutions trained. COCO option uses original weights.'})

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['infer','train']);ap.add_argument('--input');ap.add_argument('--output');ap.add_argument('--custom',action='store_true');ap.add_argument('--confidence',type=float,default=.25);ap.add_argument('--nms',type=float,default=.45);a=ap.parse_args()
    if a.mode=='train':train()
    else:save_json(a.output,predict(model(a.custom),read_image(a.input),a.confidence,a.nms,128 if a.custom else 416))
