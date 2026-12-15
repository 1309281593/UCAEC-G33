# 项目 Python 环境

本机使用 Conda 环境 `ucaec-camera`（Python 3.11）。在仓库根目录通过 `.\scripts\project-python.ps1` 执行 Python、安装依赖和运行测试。脚本从本机的 `.python-path.local` 读取解释器绝对路径，未设置时沿用当前 Python。

- 客户端自检用 `.\scripts\run-client.ps1 --check`。
- 单元测试用 `.\scripts\project-python.ps1 -m unittest discover -s tests`。
- 无摄像头联调用 `.\scripts\project-python.ps1 scripts\ui_e2e_check.py`。
