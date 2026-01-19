import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

_path_ = Path(__file__).parent.parent.resolve()
CONFIG_DIR = _path_ / "config"
load_dotenv(dotenv_path=_path_ / "config" / ".env")
# 宿主机模型文件路径
model_dir = os.getenv("HOST_MODEL_DIR")

def generate_models_compose():
    # 读取 config.yaml
    with open(Path(CONFIG_DIR) / "config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 初始化docker-compose结构
    model_compose = {
        "services": {}
    }

    # 遍历模型, 生成对应的npu,gpu模型服务配置
    for model in config["models"]:
        # model_name = model["name"]
        if model["device_type"] == "cuda-tei":
            # 未测试
            model_name = model["host"]
            model_compose["services"][model_name] = {
                "image": "ghcr.io/huggingface/text-embeddings-inference:latest-gpu",
                "deploy": {
                    "resources": {
                        "reservations": {
                            "devices": [{"driver": "nvidia",
                                         "count": "all",
                                         "capabilities": ["gpu"]}]
                        }
                    }
                },
                "environment": [
                    f"CUDA_VISIBLE_DEVICES={model['device']}",
                    f"MODEL_ID={model['fullname']}",
                    f"TASK={model['task']}",
                    f"MAX_BATCH_SIZE={model['max_batch_size']}",
                    f"QUANTIZE={model['quantize']}",
                    "SHOW_RUNNER_LOGS=true"  # 显示TEI运行日志
                ],
                "command": [
                    "--max-batch-tokens", str(model["max_batch_tokens"]),
                    "--payload-limit", str(model["payload_limit"])
                ],
                "ports": [f"{model['port']}:80"],
                "volumes": [f"{model_dir}:/data"], # 挂载模型缓存目录
                "restart": "always", # "unless-stopped" 服务异常自动重启
                "networks": ["model-network"],
                "healthcheck": {  # 健康检查（确保服务可用）
                    "test": ["CMD", "curl", "-f", f"http://localhost:80/health"],
                    "interval": "10s",
                    "timeout": "5s",
                    "retries": 3
                }
            }
        elif model["device_type"] == "npu-tei":
            model_name = model["host"]
            model_compose["services"][model_name] = {
                "image": "swr.cn-south-1.myhuaweicloud.com/ascendhub/mis-tei:7.1.T3-800I-A2-aarch64",
                # 254机器: 昇腾CANN版本8.1系列（8.1.RC1）
                "container_name": f"npu-tei-service-{model['name']}",
                "user": "root",
                "privileged": True,
                "environment": [
                    f"ASCEND_VISIBLE_DEVICES={model['device']}",
                    f"ENABLE_BOOST=True",
                    f"PROMETHEUS_PORT={model['port'] - 499}",
                    f"MAX_CONCURRENT_REQUESTS=16",
                    f"PAYLOAD_LIMIT=104857600",
                    f"AUTO_TRUNCATE=true",
                    f"MODEL_IDO={model['name']}",
                    f"LISTEN_PORTO={model['port']}"
                ],
                "devices": [
                    f"/dev/davinci{model['device']}",
                    "/dev/davinci_manager",
                    "/dev/hisi_hdc",
                    "/dev/devmm_svm"
                ],
                "volumes": [
                    "/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro",
                    "/usr/local/sbin:/usr/local/sbin:ro",
                    f"{model_dir}:/home/HwHiAiUser/model",
                    "./config:/home/HwHiAiUser/config",
                    "./scripts:/home/HwHiAiUser/scripts",
                    "./env:/home/HwHiAiUser/env"
                ],
                "ports": [f"{model['port']}:{model['port']}"],
                # "network_mode": "host",
                "networks": ["model-app-network"],
                "profiles": ["npu-tei"],
                "entrypoint": ["/home/HwHiAiUser/scripts/single_model_auto_start_npu.sh"]
            }
        elif model["device_type"] == "cpu-tei": # X86
            # 未测试
            model_name = model["host"]
            model_compose["services"][model_name] = {
                "image": "ghcr.io/huggingface/text-embeddings-inference:cpu-1.8",
                "container_name": f"cpu-tei-service-{model['name']}",
                # "environment": [
                #     f"MODEL_ID={model['fullname']}"
                #     f"TASK={model['task']}",
                #     f"AUTO_TRUNCATE=true",
                #     # f"MAX_CONCURRENT_REQUESTS=512",
                #     # f"MAX_BATCH_TOKENS=16384",
                #     # f"PAYLOAD_LIMIT=2000000",
                #     # f"PROMETHEUS_PORT={model['port'] - 499}"
                # ],
                "volumes": [
                    f"{model_dir}:/data",
                ],
                "ports": [f"{model['port']}:80"],
                "command": ["--model-id", f"{model['fullname']}"],
                # "network_mode": "host",
                "networks": ["model-app-network"],
                "profiles": ["cpu-tei"],
                "dns": ["8.8.8.8", "223.5.5.5"] # 新增 DNS 配置
            }

    # 保存生成的 docker-compose.models.yml 到根目录
    output_path = _path_ / "docker-compose.models.yml"
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.dump(model_compose, f, sort_keys=False, default_flow_style=False)

    print(f"✅ 模型服务编排文件已生成：{output_path.resolve()}")
    print(f"📦 共生成 {len(model_compose['services'])} 个模型服务")

if __name__ == '__main__':
    generate_models_compose()