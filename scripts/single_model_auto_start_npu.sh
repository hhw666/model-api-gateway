#!/bin/bash
set -e

###########################################
# 执行该脚本可实现同时启动几多个npu模型服务的进程 #
###########################################

# 安装yq工具（用于解析yaml，容器内若无则需要安装）
if ! command -v yq &> /dev/null; then
    echo "安装yq工具..."
    apt-get update && apt-get install -y wget
    # wget https://github.com/mikefarah/yq/releases/latest/download/yq_linux_arm64 -O /usr/bin/yq
    cp /home/HwHiAiUser/env/yq_linux_arm64 /usr/bin/yq
    chmod +x /usr/bin/yq
fi

# 从环境变量获取当前模型参数(由compose传入)
NAME=$MODEL_IDO
PORT=$LISTEN_PORTO
DEVICE=$ASCEND_VISIBLE_DEVICES

echo "启动模型：$NAME（设备$DEVICE，端口$PORT）..."

# 启动当前模型服务（替换为实际启动命令，确保绑定到指定端口和设备）
TEI_NPU_DEVICE=$DEVICE bash /home/HwHiAiUser/start.sh "$NAME" 0.0.0.0 "$PORT" &

# 等待服务初始化
sleep 10

echo "模型启动完成：$NAME"

# 保持容器运行（若启动命令为前台运行，可省略此句）
tail -f /dev/null