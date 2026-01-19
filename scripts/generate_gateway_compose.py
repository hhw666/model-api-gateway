import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

_path_ = Path(__file__).parent.parent.resolve()
CONFIG_DIR = _path_ / "config"
load_dotenv(dotenv_path=_path_ / "config" / ".env")
# 宿主机模型文件路径
model_dir = os.getenv("HOST_MODEL_DIR")

# basic_device_type = "cpu"
# other_device_types = ["cuda", "npu"] # 有顺序, 优先cuda, 两个版本均可支持cpu

# 读取 config.yaml
with open(Path(CONFIG_DIR) / "config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

SERVICE_INFOS = {}
if "services" in config.keys():
    for service in config["services"]:
        SERVICE_INFOS[service["device_type"]] = {
            "host": service["host"],
            "port": service["port"]
        }

BASIC_COMPOSES = {
    "cpu": {
        # "build": "./gateway",
        "build": {"context": "./gateway",
                  "dockerfile": "Dockerfile.cpu"},
        # 占位: 需要配置container_name
        "volumes": [
            f"{model_dir}:/home/HwHiAiUser/model",
            "./config:/app/config",],
        "environment": [
            "CONFIG_DIR=/app/config",
            # 占位: 需要配置STRATEGY
            "OPENBLAS_NUM_THREADS=64",
            "GOTO_NUM_THREADS=64",
            "OMP_NUM_THREADS=64",],
        "deploy": {
            "resources": {"limits": {"cpus": f"{config['gateway']['cpus']}"}}},
        # 占位: 需要配置ports
        "networks": ["model-app-network"],},
    "cuda": {
        "build": {"context": "./gateway",
                  "dockerfile": "Dockerfile.cuda"},
        # 占位: 需要配置container_name
        "restart": "always",
        "volumes": [
            f"{model_dir}:/home/HwHiAiUser/model",
            "./config:/app/config",],
        "environment": [
            "CONFIG_DIR=/app/config",
            # 占位: 需要配置STRATEGY
            "NVIDIA_VISIBLE_DEVICES=all", # 可选: 环境变量(如指定CUDA可见设备), 与count:all配合,允许访问所有GPU
            ],
        "deploy": {
            "resources": {
                "reservations": {
                    "devices": [
                        {
                            "driver": "nvidia",
                            "count": "all", # 表示使用所有可用GPU(等效于 --gpus all)
                            "capabilities": ["gpu"],}]}}}, # 声明需要GPU能力
        # 占位: 需要配置ports
        "networks": ["model-app-network"]},
    "npu": {
        "build": {"context": "./gateway",
                  "dockerfile": "Dockerfile.npu"},
        # 占位: 需要配置container_name
        "volumes": [
            f"{model_dir}:/home/HwHiAiUser/model",
            "./config:/app/config",
            "/usr/local/Ascend/ascend-toolkit:/usr/local/Ascend/ascend-toolkit"  # 工具链目录
            "/usr/local/Ascend/driver:/usr/local/Ascend/driver"  # 驱动目录
            ],
        "environment": [
            "CONFIG_DIR=/app/config",
            # 占位: 需要配置STRATEGY
            # 占位: 配置CANN环境变量(与宿主机保持一致,容器内通过挂载获取)
        ],
        "devices": [
            # 占位: 需要配置device
            "/dev/davinci_manager", # NPU管理设备
            "/dev/hisi_hdc", # 昇腾调试通道
            "/dev/devmm_svm" # 共享内存设备(部分场景需要,如多卡通信)
            ],
        # 占位: 需要配置ports
        "networks": ["model-app-network"]}
}


def _get_npu_davinci_devices_():
    """原则: 必须在宿主机上执行
    获取所有 davinciN 设备（如 /dev/davinci0, /dev/davinci1）"""
    dev_dir = Path("/dev")
    # 匹配所有以 "davinci" 开头且后面跟数字的设备
    davinci_devices = [
        str(dev) for dev in dev_dir.glob("davinci[0-9]*")
        if dev.is_char_device()  # 确保是字符设备
    ]
    # 按设备号排序（如 davinci0, davinci1 而非 davinci10, davinci0）
    davinci_devices.sort(key=lambda x: int(x.split("davinci")[-1]))
    return davinci_devices


def generate_gateway_compose():
    # device_types = []
    # for model in config["models"]:
    #     device_types.append(model["device_type"])
    # device_types = set(device_types)

    service_supported_device_types =  set(SERVICE_INFOS.keys())

    # 初始化docker-compose结构
    gateway_compose = {
        "services": {}
    }

    # service
    # 目前支持cuda和npu, cpu. 检查:
    _tmp_ = service_supported_device_types - {"cpu", "cuda", "npu"}
    if len(_tmp_) > 0:
        print(f"警告: 发现services不能识别的device_type...{_tmp_}, 忽略...")

    for device_type in service_supported_device_types:
        if device_type == "cuda":
            _tmp_ = BASIC_COMPOSES[device_type]
            _tmp_["container_name"] = "model-api-service-cuda"
            _tmp_["environment"].append("STRATEGY=service")
            _tmp_["ports"] = [f"{SERVICE_INFOS[device_type]["port"]}:{config['gateway']['port']}"]

            gateway_compose["services"][SERVICE_INFOS[device_type]["host"]] = _tmp_

        if device_type == "npu":
            _tmp_ = BASIC_COMPOSES[device_type]
            _tmp_["container_name"] = "model-api-service-npu"
            _tmp_["ports"] = [f"{SERVICE_INFOS[device_type]["port"]}:{config['gateway']['port']}"]
            davinci_devices = _get_npu_davinci_devices_()
            if not davinci_devices:
                print("警告: 未检测到davinci设备, 可能宿主机未安装昇腾NPU")
                davinci_devices = [f"/dev/davinci{d}" for d in range(8)] # 第几张NPU卡, 至少添加0, 避免配置不完整
            _tmp_["devices"] = _tmp_["devices"] + davinci_devices
            _tmp_["environment"].append("STRATEGY=service")
            # 其他环境变量通过.env.npu配置

            gateway_compose["services"][SERVICE_INFOS[device_type]["host"]] = _tmp_

        if device_type == "cpu":
            _tmp_ = BASIC_COMPOSES[device_type]
            _tmp_["container_name"] = "model-api-service-cpu"
            _tmp_["environment"].append("STRATEGY=service")
            _tmp_["ports"] = [f"{SERVICE_INFOS[device_type]["port"]}:{config['gateway']['port']}"]

            gateway_compose["services"][SERVICE_INFOS[device_type]["host"]] = _tmp_


    gateway_flag = True
    # 生成gateway
    if gateway_flag:
        if "device_type" in config["gateway"].keys():
            device_type = config["gateway"]["device_type"]
            if device_type not in ["cpu", "cuda", "npu"]:
                print(f"警告: 发现gateway不能识别的device_type...{device_type}, 转用cpu模式...")
                device_type = "cpu"
        else:
            device_type = "cpu"

        _tmp_ = BASIC_COMPOSES[device_type]
        _tmp_["container_name"] = f"model-api-gateway-{device_type}"
        _tmp_["environment"].append("STRATEGY=gateway")
        _tmp_["ports"] = [f"{config['gateway']['port']}:{config['gateway']['port']}"]

        if device_type == "cuda":
            pass

        elif device_type == "npu":
            davinci_devices = _get_npu_davinci_devices_()
            if not davinci_devices:
                print("警告: 未检测到davinci设备, 可能宿主机未安装昇腾NPU")
                davinci_devices = [f"/dev/davinci{d}" for d in range(8)] # 第几张NPU卡, 至少添加0, 避免配置不完整
            _tmp_["devices"] = _tmp_["devices"] + davinci_devices

            # 其他环境变量通过.env.npu配置

        elif device_type == "cpu":
            pass

        gateway_compose["services"][f"api-gateway-{device_type}"] = _tmp_

    # 保存生成的 docker-compose.models.yml 到根目录
    output_path = _path_ / "docker-compose.gateway.yml"
    with open(output_path, "w", encoding="utf-8") as t:
        yaml.dump(gateway_compose, t, sort_keys=False, default_flow_style=False)
    print(f"✅ 网关服务编排文件已生成：{output_path.resolve()}")

if __name__ == '__main__':
    generate_gateway_compose()