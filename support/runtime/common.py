from pathlib import Path
import json, cv2, numpy as np, importlib.util
SUPPORT=Path(__file__).resolve().parents[1]

def load_json(path,default=None):
    p=Path(path)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else default

def save_json(path,data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def read_image(path):
    a=cv2.imdecode(np.fromfile(str(path),np.uint8),cv2.IMREAD_COLOR)
    if a is None: raise ValueError('无法读取图像文件')
    return a

def import_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

class Result:
    def __init__(self,job):
        self.folder=SUPPORT/'outputs'/job;self.folder.mkdir(parents=True,exist_ok=True)
        self.data={'images':[],'metrics':{},'tables':[],'plots':[],'notes':[]}
    def image(self,title,array):
        p=self.folder/f'{len(self.data["images"]):02d}.png'
        a=np.asarray(array)
        if a.dtype!=np.uint8:
            a=np.nan_to_num(a)
            a=cv2.normalize(a,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
        cv2.imencode('.png',a)[1].tofile(str(p))
        self.data['images'].append({'title':title,'url':f'/outputs/{self.folder.name}/{p.name}'})
    def table(self,title,columns,rows):self.data['tables'].append({'title':title,'columns':columns,'rows':rows})
    def plot(self,title,x,series,kind='line'):
        self.data['plots'].append({'title':title,'x':list(x),'series':series,'kind':kind})

def gray(a):return cv2.cvtColor(a,cv2.COLOR_BGR2GRAY) if a.ndim==3 else a

def small(a,limit=640):
    h,w=a.shape[:2];s=min(1,limit/max(h,w));return cv2.resize(a,(max(1,round(w*s)),max(1,round(h*s)))) if s<1 else a

def draw_boxes(a,boxes,labels=None):
    a=a.copy()
    for i,b in enumerate(boxes):
        x1,y1,x2,y2=np.rint(b[:4]).astype(int)
        cv2.rectangle(a,(x1,y1),(x2,y2),(91,221,43),2)
        if labels:cv2.putText(a,str(labels[i]),(x1,max(14,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,.45,(91,221,43),1,cv2.LINE_AA)
    return a
