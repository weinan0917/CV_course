"""Unified PyTorch networks; no implicit network downloads at inference time."""
import torch
from torch import nn
from torch.nn import functional as F

class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1,6,5,padding=2),nn.Tanh(),nn.AvgPool2d(2),nn.Conv2d(6,16,5),nn.Tanh(),nn.AvgPool2d(2))
        self.classifier = nn.Sequential(nn.Flatten(),nn.Linear(400,120),nn.Tanh(),nn.Linear(120,84),nn.Tanh(),nn.Linear(84,10))
    def forward(self,x): return self.classifier(self.features(x))

class FCN(nn.Module):
    """VGG16 encoder, compact convolutional classifier, FCN32/16/8 skip fusion.

    Classifier width 256 replaces the original 4096 to fit CPU teaching runs.
    """
    def __init__(self, stride=8):
        super().__init__()
        from torchvision.models import vgg16
        self.encoder = vgg16(weights=None).features
        self.head = nn.Sequential(nn.Conv2d(512,256,3,padding=1),nn.ReLU(),nn.Dropout2d(.2),nn.Conv2d(256,21,1))
        self.score4 = nn.Conv2d(512,21,1)
        self.score3 = nn.Conv2d(256,21,1)
        self.stride = stride
    def encode(self,x):
        feats=[]
        for layer in self.encoder:
            x=layer(x)
            if isinstance(layer,nn.MaxPool2d): feats.append(x)
        return feats[2:]
    def decode(self,feats,size):
        p3,p4,p5=feats
        x=self.head(p5)
        if self.stride <= 16: x=F.interpolate(x,p4.shape[-2:],mode='bilinear',align_corners=False)+self.score4(p4)
        if self.stride <= 8: x=F.interpolate(x,p3.shape[-2:],mode='bilinear',align_corners=False)+self.score3(p3)
        return F.interpolate(x,size,mode='bilinear',align_corners=False)
    def forward(self,x): return self.decode(self.encode(x),x.shape[-2:])

class GridYoloV1(nn.Module):
    """CPU-width YOLO v1: S=7, B=2, C=3; same cell/box responsibilities.

    This is an explicit compact teaching architecture, not original Darknet24.
    """
    def __init__(self):
        super().__init__()
        layers=[]; c=3
        for out in [16,32,64,96]:
            layers += [nn.Conv2d(c,out,3,padding=1),nn.BatchNorm2d(out),nn.LeakyReLU(.1),nn.MaxPool2d(2)]
            c=out
        self.features=nn.Sequential(*layers)
        self.predict=nn.Conv2d(c,13,1)
    def forward(self,x):
        x=F.adaptive_avg_pool2d(self.features(x),(7,7))
        return self.predict(x).permute(0,2,3,1)

def yolo_v1_loss(pred,target):
    # Each occupied cell has one labelled object. IoU selects its responsible box.
    obj=target[...,3]>0
    boxes=pred[...,3:].reshape(*pred.shape[:3],2,5)
    truth=target[...,4:8]
    xy=torch.sigmoid(boxes[...,:2]); wh=torch.sigmoid(boxes[...,2:4])
    conf=boxes[...,4]
    gi=torch.arange(7,device=pred.device)
    yy,xx=torch.meshgrid(gi,gi,indexing='ij')
    grid=torch.stack([xx,yy],-1)[None,:,:,None,:]
    centers=(xy+grid)/7
    tc=(truth[...,:2].unsqueeze(-2)+grid)/7
    tw=truth[...,2:].unsqueeze(-2)
    lo=torch.maximum(centers-wh/2,tc-tw/2); hi=torch.minimum(centers+wh/2,tc+tw/2)
    inter=(hi-lo).clamp(min=0).prod(-1)
    iou=inter/(wh.prod(-1)+tw.prod(-1)-inter+1e-6)
    responsible=F.one_hot(iou.argmax(-1),2).bool() & obj[...,None]
    noobj=~responsible
    coord=5*((xy-truth[...,:2].unsqueeze(-2)).square().sum(-1)+(wh.sqrt()-truth[...,2:].unsqueeze(-2).clamp(min=1e-6).sqrt()).square().sum(-1))
    loss=coord[responsible].sum()+F.binary_cross_entropy_with_logits(conf[responsible],iou.detach()[responsible],reduction='sum')+.5*F.binary_cross_entropy_with_logits(conf[noobj],torch.zeros_like(conf[noobj]),reduction='sum')
    if obj.any(): loss+=F.cross_entropy(pred[...,:3][obj],target[...,:3][obj].argmax(-1),reduction='sum')
    return loss/pred.shape[0]
