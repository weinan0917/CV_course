## 环境配置

使用 Windows，安装 Git 和 Anaconda 或 Miniconda，在可使用 `conda` 的终端（如 Anaconda Prompt）中执行：

```shell
git clone https://github.com/weinan0917/CV_course.git
cd CV_course
```

### 可视化演示环境（默认）

```shell
.\start.cmd --setup
```

脚本在 `support/env` 下创建 Python 3.10 环境，只安装 `support/requirements_demo.txt` 中的平台和基础图像实验依赖。可打开全部页面、查看已有记录，并运行像素与通道、灰度与几何变换、滤波、Mean Shift、转置卷积、SIFT、Canny、SLIC 等基础实验；模型推理与视频模块需要完整环境。首次直接执行 `.\start.cmd` 时，如果环境不存在，也会自动完成上述配置。

### 完整环境（手动安装）

完整依赖清单仍为 `support/requirements.txt`，`start.cmd` 不会自动安装。先创建上述演示环境，再手动执行：

```shell
.\support\env\python.exe -m pip install -r .\support\requirements.txt
.\support\env\python.exe -m pip install --no-deps facenet-pytorch==2.6.0
```

FaceNet 采用单独的 `--no-deps` 安装，以保留完整清单中的 PyTorch 版本，避免其上游依赖限制冲突。若希望完全手动创建环境，可用以下命令替代 `.\start.cmd --setup`，再执行上面的安装命令：

```shell
conda create --prefix .\support\env python=3.10 pip -y
```

首次安装依赖需要联网。完整环境默认使用 CPU 版 PyTorch；运行模型前还需确认相应权重、数据及 OpenPose 等原生组件已经就绪。

## 启动方式

```shell
.\start.cmd
```

浏览器打开 <http://127.0.0.1:8000>，按 `Ctrl+C` 停止。指定其他端口或检查应用导入：

```shell
.\start.cmd 8001
.\start.cmd --check
```

自定义端口时访问 <http://127.0.0.1:8001>。启动服务不会自动训练模型。
