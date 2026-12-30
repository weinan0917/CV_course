## 环境配置

使用 Windows，安装 Git 和 Anaconda 或 Miniconda，并在可使用 `conda` 的终端（如 Anaconda Prompt）中执行：

```shell
git clone https://github.com/weinan0917/CV_course.git
cd CV_course
.\start.cmd --setup
```

脚本会在 `support/env` 中创建 Python 3.10 环境，安装 `support/requirements.txt` 中的依赖和 `facenet-pytorch`。首次配置需要联网，默认使用 CPU 版 PyTorch。

## 启动方式

在项目根目录执行：

```shell
.\start.cmd
```

浏览器打开 <http://127.0.0.1:8000>，按 `Ctrl+C` 停止服务。也可以指定其他端口，例如：

```shell
.\start.cmd 8001
```

此时访问 <http://127.0.0.1:8001>。
