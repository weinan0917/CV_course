"""User-facing labels deliberately omit course exercise numbers."""
from sample_sets import SAMPLE_SETS, matching_examples

def number(key,label,value,lo,hi,step=1,help=''):
    return dict(key=key,label=label,type='number',value=value,min=lo,max=hi,step=step,help=help)
def choice(key,label,options,value=None,multiple=False,help=''):
    return dict(key=key,label=label,type='checks' if multiple else 'select',options=options,value=value if value is not None else options[0],help=help)
def text(key,label,value,help=''):
    return dict(key=key,label=label,type='text',value=value,help=help)

MODULES=[]
def add(id,group,title,subtitle,params,second=False,data=False,report=None):
    MODULES.append(dict(id=id,group=group,title=title,subtitle=subtitle,params=params,second=second,data=data,report=report))

add('pixels','basics','像素与图像通道','读取像素、移动 ROI，拆解 BGR 三个通道。',[
    choice('mode','读取方式',['RGB','灰度']),choice('operation','操作',['读取像素','设置像素','移动 ROI','拆分通道']),number('x','像素 x',40,0,100000),number('y','像素 y',40,0,100000),text('value','设置像素值 B,G,R','0,0,255'),text('roi','截取区域 x1,y1,x2,y2','20,20,120,120'),text('destination','目标区域 x1,y1,x2,y2','160,160,260,260')])
add('transforms','basics','灰度与几何变换','观察灰度映射曲线、仿射变换和图像融合。',[
    choice('mode','读取方式',['RGB','灰度']),choice('operation','变换',['灰度','对数','伽马','仿射','融合']),number('base','对数底数 b',2,1.01,100,.1),number('gamma','Gamma',.65,.05,8,.05),text('matrix','仿射矩阵 2×3','1,0.15,15,-0.1,1,20'),number('alpha','第一张权重',.6,0,1,.05),number('beta','第二张权重',.4,0,1,.05)],second=True)
add('filters','basics','图像平滑与梯度','自由组合滤波算子，比较细节保留与边缘响应。',[
    choice('operators','选择算子',['均值','高斯','中值','Roberts','Prewitt','Sobel','Laplacian'],['均值','高斯','Sobel'],True),number('ksize','核尺寸',3,1,31,2,'使用奇数尺寸；Roberts 为固定 2×2，Prewitt 为固定 3×3。')])
add('meanshift','basics','Mean Shift 寻找中心','调整邻域半径，观察数据点向密度中心移动。',[number('radius','邻域半径 radius',4,.1,20,.1),choice('dataset','示例数据',['经典九点','三簇数据','四簇数据'])],data=True)
add('deconv','basics','转置卷积','控制步长与卷积核，查看数值如何散布到输出网格。',[
    choice('source','输入',['矩阵示例','图像']),number('stride','步长 strides',3,1,6),number('kernel','卷积核大小',1,1,7),text('weights','卷积核权重','1','可输入单一权重，或与核元素数量一致的逗号分隔矩阵。')])
add('sift','models','SIFT 特征与全景拼接','分别运行 PythonSIFT 提取、课程特征匹配和重叠视图全景拼接。',[
    choice('engine','特征提取器',['Python 从零实现','OpenCV SIFT']),choice('operation','模式',['特征提取','特征点匹配','匹配与拼接']),number('sigma','初始 sigma',1.6,.5,3,.1),number('ratio','最近邻比率',.75,.3,.95,.05),number('ransac','RANSAC 阈值',4,.5,12,.5)],second=True)
add('bovw','models','视觉词袋分类','用课程测试集比较 SIFT、ORB 和联合特征的词频及分类表现。',[
    choice('features','特征组合',['SIFT','ORB'],['SIFT','ORB'],True)],data=True,report='bovw')
add('lenet','models','LeNet 手写数字识别','查看预测分布、网络结构与训练测试证据。',[],report='lenet')
add('cifar100','models','CIFAR-100 图像分类','用残差网络理解一百个细粒度图像类别。',[],report='cifar100')
add('cluster3d','models','三维聚类与图像分割','拖动旋转三维样本，探索带宽与聚类结果的关系。',[
    number('cluster_std','样本标准差',.6,.1,3,.1),number('bandwidth','带宽 bandwidth',2,.1,10,.1,'带宽决定均值漂移的邻域大小；越大通常聚类越少。')],data=True)
add('slic','models','SLIC 超像素','逐轮查看超像素边界，比较数量与紧致度。',[
    number('k','超像素数量 K',200,16,1000),number('m','紧致度 M',20,1,80,1,'K 控制超像素数量；M 越大越规则，越小越贴合颜色边界。'),choice('compare','对比方式',['不对比','固定 K 比较 M','固定 M 比较 K']),text('values','对比参数值','5,20,40')])
add('canny','models','Canny 边缘分割','高斯平滑、梯度、非极大值抑制与滞后连接。',[
    number('sigma','平滑 sigma',1,.1,4,.1,'较大的 sigma 抑制更多噪声，也可能模糊细节。'),number('low','低阈值',30,0,254),number('high','高阈值',60,1,255,1,'强边缘高于高阈值；相连的弱边缘由滞后连接保留。')])
add('fcn','models','全卷积语义分割','切换不同跳跃连接，比较像素准确率和 Mean IoU。',[
    choice('model','分割模型',['FCN32','FCN16','FCN8'])],report='fcn32')
add('fasterrcnn','models','Faster R-CNN 目标检测','查看候选区域、分类框及两阶段检测结果。',[
    number('confidence','置信度阈值',.65,.05,.95,.05)],report='fasterrcnn')
add('maskrcnn','models','Mask R-CNN 实例分割','同时查看目标类别、检测框和独立实例掩膜。',[
    number('confidence','置信度阈值',.65,.05,.95,.05),number('mask_threshold','掩膜阈值',.5,.1,.9,.05)],report='maskrcnn')
add('yolov3','models','YOLO v3 多尺度检测','用 COCO 权重检测课程自然图像，或加载本地几何图形模型。',[
    choice('model','权重',['COCO 预训练','几何图形自训练']),number('confidence','置信度阈值',.25,.01,.95,.01),number('nms','NMS 阈值',.45,.1,.9,.05)],report='yolov3')
add('yolov1','models','YOLO v1 网格检测','观察网格预测、责任框与几何目标的检测结果。',[
    number('confidence','置信度阈值',.15,.01,.95,.01)],report='yolov1')
add('vehicle','models','滑动窗口车辆检测','对比课程道路图的模板响应、HOG 特征和 SVM 窗口分类。',[
    choice('method','检测方法',['HOG + SVM','模板匹配']),number('step','窗口步长',24,8,64,8),number('threshold','模板阈值',.75,.1,.99,.05)],second=True,report='vehicle')
add('viola','models','Viola–Jones 级联检测','观察 Haar 特征经过三个级联阶段后的候选框。',[
    number('step','扫描步长',4,2,12,1),number('scale','图像金字塔比例',1.3,1.15,1.8,.05)],report='viola')
add('facenet','models','FaceNet 人脸嵌入','比较两张人脸的嵌入距离，或检测合照中的多个人脸。',[
    choice('operation','模式',['单人比对','多人检测']),number('threshold','欧氏距离阈值',1,0.1,2,.05)],second=True,report='facenet')
add('retinaface','models','RetinaFace 人脸检测','显示人脸检测框、置信度和五个面部关键点。',[
    number('confidence','检测置信度',.8,.1,.99,.05)],report='retinaface')
add('arcface','extension','人脸识别工作台','RetinaFace 检测与五点对齐，ArcFace 完成图库识别。',[
    choice('operation','操作',['识别','登记','两图验证'],'两图验证'),text('identity','登记名称','sample_A'),number('threshold','余弦相似度阈值',.4,.1,.95,.05)],second=True,report='arcface')
# Point-cloud, video and notebook modules use the same result and job APIs.
add('bev-registration','extension','SIFT BEV 点云配准','同一对点云上对比原版和改进版的匹配与拼接。',
    [number('window','局部纹理窗口',31,11,61,2)],second=True,report='bev_registration')
add('yolo11','extension','YOLO11 航拍目标检测','同一输入和阈值对比 VisDrone 原版和改进版。',
    [number('confidence','置信度阈值',.25,.01,.95,.01),
    number('nms','NMS 阈值',.45,.1,.9,.05)],report='yolo11')
add('fall-detection','extension','跌倒检测','以姿态骨架和时序概率展示跌倒告警。',
    [],report='fall_detection')
add('alphapose','models','AlphaPose 人体姿态','YOLOv5s 人体检测与 FastPose 17 点骨架。',
    [number('frames','视频处理帧数上限',120,2,600)])
add('openpose','models','OpenPose 人体姿态','BODY_25 关键点与骨架可视化。',
    [number('frames','视频处理帧数上限',120,2,600)])
add('i3d','models','I3D 人体行为识别','Inception-I3D 输出视频中最可能的五种动作。',
    [number('frames','处理帧数上限',240,2,600)])
add('optical-flow','models','Farnebäck 稠密光流','以颜色显示像素运动方向和速度。',
    [number('frames','处理帧数上限',150,2,600)])
add('kalman','models','卡尔曼滤波','运行随包 Notebook，绘制测量、预测和滤波估计。',[
    choice('notebook','运动模型',['Kalman-Filter-CV.ipynb','Adaptive-Kalman-Filter-CV.ipynb',
        'Kalman-Filter-CA.ipynb','Kalman-Filter-CA-Ball.ipynb'])])
add('joint-kalman','models','人体关节点卡尔曼跟踪','对比原始关键点和滤波后骨架。',
    [number('frames','处理帧数上限',120,2,600)])
add('deep-sort','models','YOLOv5 与 Deep SORT 多目标跟踪','局部视频检测与跨帧 ID 追踪。',
    [number('frames','处理帧数上限',90,2,600)])

MEDIA = {
    'bev-registration':'pcd', 'fall-detection':'video',
    'alphapose':'image-video', 'openpose':'image-video', 'i3d':'video',
    'optical-flow':'video', 'joint-kalman':'video', 'deep-sort':'video',
}
# The document specifies which numeric/model parameters the user may edit.
# Remaining algorithm settings are server-owned defaults, never form controls.
FIXED_KEYS={
    'sift':{'engine','sigma','ratio','ransac'},
    'fasterrcnn':{'confidence'}, 'maskrcnn':{'confidence','mask_threshold'},
    'yolov3':{'confidence','nms'}, 'yolov1':{'confidence'},
    'vehicle':{'step','threshold'}, 'viola':{'step','scale'},
    'facenet':{'threshold'}, 'retinaface':{'confidence'}, 'arcface':{'threshold'},
}
CONDITIONAL_FIELDS={
    'pixels':{'x':{'operation':['读取像素','设置像素']},'y':{'operation':['读取像素','设置像素']},'value':{'operation':['设置像素']},'roi':{'operation':['移动 ROI']},'destination':{'operation':['移动 ROI']}},
    'transforms':{'base':{'operation':['对数']},'gamma':{'operation':['伽马']},'matrix':{'operation':['仿射']},'alpha':{'operation':['融合']},'beta':{'operation':['融合']}},
    'slic':{'values':{'compare':['固定 K 比较 M','固定 M 比较 K']}},
    'arcface':{'identity':{'operation':['登记']}},
}
for module in MODULES:
    module['examples']=SAMPLE_SETS.get(module['id'], [])
    if module['id'] in MEDIA:module['media']=MEDIA[module['id']]
    keys=FIXED_KEYS.get(module['id'],set())
    module['defaults']={d['key']:d['value'] for d in module['params'] if d['key'] in keys}
    module['params']=[d for d in module['params'] if d['key'] not in keys]
    for field in module['params']:
        field['when']=CONDITIONAL_FIELDS.get(module['id'],{}).get(field['key'],{})
        if module['id'] not in ['slic','canny','deconv']:
            field['help']=''
    if module['id']=='cluster3d':module['data']=False
    if module['id']=='slic':
        for field in module['params']:
            if field['key']=='k':field['help']='K：目标超像素数量。'
            if field['key']=='m':field['help']='M：越大越紧凑，越小越贴合颜色边界。'
    if module['id']=='canny':
        for field in module['params']:
            if field['key']=='sigma':field['help']='sigma 越大，平滑程度越高。'
            if field['key']=='high':field['help']='高阈值确定强边缘，低阈值用于连接弱边缘。'
    selected_defaults={**module['defaults'],**{field['key']:field['value'] for field in module['params']}}
    initial_examples=matching_examples(module,selected_defaults)
    module['sample']=initial_examples[0]['path'] if initial_examples else None
BY_ID={m['id']:m for m in MODULES}
MODEL_ASSETS={
    'bev-registration':[
        f'sources/sift_bev/sample/{pair}{side}.{suffix}'
        for pair in ('','crossing/','junction/','bend/')
        for side in ('a','b') for suffix in ('pcd','yaml')
    ],
    'yolo11':['weights/yolo11/original.pt','weights/yolo11/improved.pt'],
    'fall-detection':['weights/fall/best.pt','weights/fall/pose_landmarker_full.task'],
    'alphapose':['sources/motion_labs/01_alphapose/pretrained/fast_res50_256x192.pth',
                 'sources/motion_labs/support/pretrained/yolov5s.pt'],
    'openpose':['sources/motion_labs/02_openpose/pretrained/pose/body_25/pose_iter_584000.caffemodel',
                'sources/motion_labs/02_openpose/support/openpose/bin/OpenPoseDemo.exe'],
    'i3d':['sources/motion_labs/03_i3d/pretrained/rgb_imagenet.pt'],
    'deep-sort':['sources/motion_labs/support/pretrained/yolov5s.pt'],
    'lenet':['weights/lenet.pth'], 'cifar100':['weights/cifar100_resnet18.pth'],
    'bovw':['weights/bovw.joblib'], 'fcn':['weights/fcn32.pth','weights/fcn16.pth','weights/fcn8.pth'],
    'fasterrcnn':['weights/fasterrcnn_coco.pth'], 'maskrcnn':['weights/maskrcnn_coco.pth'],
    'yolov1':['weights/yolov1_shapes.pth'], 'yolov3':['sources/yolov3/weights/yolov3.weights','weights/yolov3_shapes.pth'],
    'vehicle':['weights/vehicle_svm.joblib'], 'viola':['weights/viola_jones/viola_jones_pretrained.json'],
    'facenet':['weights/facenet_vggface2.pt','sources/retinaface/weights/mobilenet0.25_Final.pth'],
    'retinaface':['sources/retinaface/weights/mobilenet0.25_Final.pth'],
    'arcface':['weights/arcface.onnx','sources/retinaface/weights/mobilenet0.25_Final.pth'],
}
