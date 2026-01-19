import os
import yaml
from pathlib import Path
import multiprocessing
from model_service.utils import CONFIG_DIR, format_body_log


# ====================== 读取配置文件 ======================
def load_config():
    """读取config.yaml，获取网关端口等配置"""
    with open(Path(CONFIG_DIR) / "config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


# ====================== 动态计算workers数 ======================
def get_worker_count():
    """
    动态计算进程数：建议公式 = CPU核心数 * 2 + 1（生产环境最优）
    也可从配置文件指定，优先级：配置文件 > 自动计算
    """
    try:
        # 优先从配置文件读取workers数
        config = load_config()
        if "gunicorn" in config and "workers" in config["gunicorn"]:
            return config["gunicorn"]["workers"]
    except Exception as e:
        pass

    # 自动计算（适配不同服务器配置）
    cpu_count = multiprocessing.cpu_count()
    return cpu_count * 2 + 1

# ====================== 3. 核心配置（动态赋值） ======================
# 加载配置
# config = load_config()

# 动态绑定端口（从config.yaml读取）
# bind = f"0.0.0.0:{config['gateway']['port']}"
bind = f"0.0.0.0:8091"

# # 动态计算workers数
# workers = get_worker_count()
workers = 4  # CPU核心数*2+1
# uvicorn异步工作器（适配FastAPI异步特性）
worker_class = "uvicorn.workers.UvicornWorker"  # 必须用uvicorn异步工作器

# 其他配置
worker_connections = 1000  # 每个进程最大连接数
timeout = 60  # 请求超时时间
keepalive = 5  # 长连接保持时间
loglevel = "info"

# 日志输出到stdout/stderr（Docker日志收集最佳实践）
accesslog = "-"  # 输出到stdout（Docker日志收集）
errorlog = "-"

# 可选：进程名、最大请求数（防止内存泄漏）
proc_name = "gateway-service"
# max_requests = 10000  # 每个进程处理10000请求后重启
# max_requests_jitter = 1000  # 随机抖动，避免所有进程同时重启
# # 可选：优雅重启超时
# graceful_timeout = 30