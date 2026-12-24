# YOLO v1 课程项目

本目录是从 GitHub 下载的 YOLO v1 项目及课程兼容性文件，项目来源：

https://github.com/willjhliang/yolo

## 目录说明

- `config.py`：训练参数、网格参数和 CPU/CUDA 设备设置。
- `dataset.py`：读取 `dataset/shape` 图片和标签，并把目标编码到 7x7 网格；提交版仅带单张演示样本。
- `model.py`：YOLO v1 网络。
- `loss.py`：边框、目标置信度、背景置信度和类别损失。
- `run.py`：训练、验证和保存 `model.pth.tar`。
- `evaluate.py`：加载权重并计算 mAP。
- `tests.py`：项目自带单元检查。
- `demo_cpu.py`：课程新增的 CPU 前向和标签可视化演示。
- `demo_cpu.py` 运行后会生成 `demo_labelled.png`；该文件不随教师提交版预置。
- `dataset/shape`：教师提交版只保留一个 CPU 演示样本（`9000.png`、`9000.txt` 和 `test.csv`），完整几何图形数据集不随归档提供。

## 从项目目录运行

在 PowerShell 中：

```powershell
Set-Location <教师提交版目录>\05-YOLOv1
python -m pip install -r .\requirements.txt
python tests.py
python demo_cpu.py
```

`demo_cpu.py` 会打印输入和输出形状、一次损失值，并生成 `demo_labelled.png`。这一步是前向流程演示，不是训练结果。

## 小规模训练

教师提交版不含完整训练图片和标签。`run.py` 仅在教师另行准备完整 `dataset/shape`（train.csv、test.csv、images、labels）后运行。单样本演示目录不能用于完整训练。先在 `config.py` 中确认 `device` 会自动选择 CPU/CUDA，设置 `enable_wandb=False`、`num_workers=0`、`pin_memory=False`，再把 `epochs` 临时改为 1。运行：

```powershell
python run.py
```

训练日志和 `model.pth.tar` 会写在当前项目目录。完整训练尚未作为本课程的已完成结果发布。
