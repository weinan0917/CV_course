# 来源与适配记录

本包用于上机实验。保留各上游项目的许可证；模型不是本包作者自行训练的模型。

| 内容 | 来源 |
|---|---|
| AlphaPose FastPose 与 ResNet50 姿态权重 | https://github.com/MVIG-SJTU/AlphaPose ; 官方 MODEL_ZOO 中 fast_res50_256x192.pth |
| OpenPose v1.7.0 与 Caffe | https://github.com/CMU-Perceptual-Computing-Lab/openpose ; https://github.com/CMU-Perceptual-Computing-Lab/caffe |
| BODY_25 权重镜像 | https://huggingface.co/camenduru/openpose |
| Inception-I3D RGB 与标签表 | https://github.com/piergiaj/pytorch-i3d ; https://github.com/google-deepmind/kinetics-i3d |
| YOLOv5 v7.0 与 yolov5s.pt | https://github.com/ultralytics/yolov5/releases/tag/v7.0 |
| Deep SORT realtime 1.3.2 | https://github.com/levan92/deep_sort_realtime ; 随包 MobileNetV2 重识别权重 |
| 卡尔曼原作者 Notebook | https://github.com/balzer82/Kalman |
| 关节点卡尔曼 KF2d | https://github.com/Team-Neighborhood/Kalman-Filter-Image |
| 人物图片和 pose.avi | OpenPose 官方 examples/media |
| vtest.avi | https://github.com/opencv/opencv/blob/master/samples/data/vtest.avi |
| 射箭视频 | https://pytorchvideo.org/docs/tutorial_torchhub_inference |
| 篮球视频 | https://github.com/bryanyzhu/tiny-ucf101 |
| opticalflow_original.ipynb | 用户提供的 Farneback 光流 Notebook |

## 适配

AlphaPose 保留官方姿态网络、权重、仿射预处理和热图解码，检测器换为 YOLOv5s；仅加载本模型所需模块，避免无关 DCN/SMPL 依赖。初始化时不重复下载 ImageNet 权重，完整姿态权重随后加载。
YOLOv5 的官方权重加载显式设置 weights_only=False，以兼容 PyTorch 2.6 以上版本；只使用已记录来源的随包权重。
关节点项目只把移除的 NumPy dtype=np.float 别名改为 dtype=float；滤波过程仍使用原版 KF2d.process。默认测量是真实 OpenPose 输出，映射到 COCO-17。
Notebook 兼容改动包括 Python 3 整数索引、矩阵元素转标量、旧日期转换和绘图刻度标签。核心滤波模型和原作者随库数据保留。
光流保持用户提供的 Farneback 参数，补齐视频结束判断，窗口显示改为保存文件。
本包不包含统一预装环境；Windows与Ubuntu需要分别安装环境。OpenPose 原生程序需按实际平台构建或另行配置。
