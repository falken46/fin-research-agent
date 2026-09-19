# run_python 沙箱镜像（docs/architecture.md §6.3）
# 运行时隔离参数（断网、只读、限资源、非 root、不自动拉取镜像）由 domain/sandbox.py 的 docker_command 给出
FROM python:3.12-slim

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

# 根文件系统只读，matplotlib 缓存写到 tmpfs；无图形界面，用 Agg 后端
ENV MPLCONFIGDIR=/tmp/matplotlib \
    MPLBACKEND=Agg \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /tmp
