"""Prepare deterministic example files. This script does not train any model."""
import sys,shutil,zipfile
from pathlib import Path
S=Path(__file__).resolve().parents[1];sys.path.insert(0,str(S/'runtime'))
from common import save_json,read_image
import numpy as np,cv2
from sklearn.datasets import make_blobs
(S/'samples/fcn').mkdir(exist_ok=True)
shutil.copy2(S/'sources/Keras-FCN-main/assets/rider.jpg',S/'samples/fcn/rider.jpg')
for i,k in enumerate([3,4]):
    X,y=make_blobs(n_samples=150,centers=k,random_state=42)
    np.savetxt(S/'datasets'/f'points-{k}.csv',X,delimiter=',',fmt='%.6f')
X,y=make_blobs(n_samples=150,centers=[[2,2,2],[7,7,7],[5,13,13]],cluster_std=.6,random_state=42)
np.savetxt(S/'datasets/points-3d.csv',X,delimiter=',',fmt='%.6f')
root=S/'samples/shapes';root.mkdir(exist_ok=True)
shutil.copy2(S/'sources/yolov1_reference/dataset/shape/images/9000.png',root/'0320.png')
for label,name in [(0,'non-vehicles'),(1,'vehicles')]:
    with zipfile.ZipFile(S/'datasets'/f'{name}.zip') as z:
        files=[n for n in z.namelist() if n.lower().endswith('.png') and '__MACOSX' not in n and not Path(n).name.startswith('._')]
        for i,n in enumerate(files[:3]):(S/'samples'/f'vehicle-{label}-{i}.png').write_bytes(z.read(n))
# Use an actual road-scene example when present, otherwise a labelled sample mosaic.
if not (S/'samples/vehicle-scene.png').exists():
    canvas=np.full((192,384,3),40,np.uint8)
    for i in range(6):
        img=read_image(S/'samples'/f'vehicle-{int(i>=3)}-{i%3}.png');img=cv2.resize(img,(128,96));canvas[(i//3)*96:(i//3+1)*96,(i%3)*128:(i%3+1)*128]=img
    cv2.imencode('.png',canvas)[1].tofile(str(S/'samples/vehicle-scene.png'))
expected=['lenet.pth','cifar100_resnet18.pth','fcn32.pth','fcn16.pth','fcn8.pth','yolov1_shapes.pth','yolov3_shapes.pth','vehicle_svm.joblib','bovw.joblib','fasterrcnn_coco.pth','maskrcnn_coco.pth','arcface.onnx','facenet_vggface2.pt']
save_json(S/'weights/manifest.json',{'note':'Missing paths reserve their final filenames. No dummy binary weights are created.','files':[{'filename':n,'status':'present' if (S/'weights'/n).exists() else 'pending_training'} for n in expected]})
print('Examples and expected weight manifest prepared; no training executed.')
