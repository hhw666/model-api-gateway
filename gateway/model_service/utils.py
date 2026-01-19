import os
from typing import Any, Dict, List
import time
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


MODEL_DIR = "/home/HwHiAiUser/model"
# MODEL_DIR = "D:/WorkSpace/AgentEngine-Kbase/model_saved"

# 从环境变量获取配置文件路径
CONFIG_DIR = os.getenv("CONFIG_DIR", "/app/config")
# CONFIG_DIR = "D:/WorkSpace/AgentEngine-Model/config"


def format_body_log(
        body: Any,
        critical_fields: List[str],
        large_fields: Dict[str, Dict] = None,
        optional_fields: List[str] = None,
        prefix: str = "Request starting..."
) -> str:
    """
    通用日志格式化函数，适用于大请求/大响应体场景

    参数说明:
    - body: 请求/相应对象（通常是Pydantic模型实例）
    - critical_fields: 必须打印的关键字段列表（如["model", "user"]）
    - large_fields: 需要特殊处理的大字段配置，格式:
        {
            "字段名": {
                "max_samples": 展示的样本数量（默认2）,
                "max_length": 每个样本的最大长度（默认50）
            }
        }
    - optional_fields: 可选字段列表，不存在时显示默认值
    - prefix: 日志前缀文本
    """
    # 初始化默认配置
    large_fields = large_fields or {}
    optional_fields = optional_fields or []

    # 1. 提取关键字段信息
    log_data: Dict[str, Any] = {}

    # 处理必选关键字段
    for field in critical_fields:
        if hasattr(body, field):
            log_data[field] = getattr(body, field)
        else:
            log_data[field] = f"[缺失字段: {field}]"

    # 处理可选字段
    for field in optional_fields:
        if hasattr(body, field):
            value = getattr(body, field)
            log_data[field] = value if value is not None else "N/A"

    # 2. 处理大字段（如长列表、长文本）
    for field, config in large_fields.items():
        if not hasattr(body, field):
            log_data[field] = f"[缺失大字段: {field}]"
            continue

        field_value = getattr(body, field)
        max_samples = config.get("max_samples", 2)
        max_length = config.get("max_length", 50)

        # 处理列表类型（如文档列表、输入文本列表）
        if isinstance(field_value, list):
            log_data[f"{field}_count"] = len(field_value)  # 先记录总数

            # 生成样本预览
            samples = []
            for item in field_value[:max_samples]:
                # 处理文本项
                if isinstance(item, str):
                    sample = item[:max_length] + ("..." if len(item) > max_length else "")
                else:
                    # 非文本项显示类型和长度
                    sample = f"[{type(item).__name__}, len={len(str(item))}]"
                samples.append(sample)

            # 补充剩余数量提示
            if len(field_value) > max_samples:
                samples.append(f"... 还有{len(field_value) - max_samples}项")

            log_data[f"{field}_samples"] = samples
            # log_data[f"{field}"] = samples

        # 处理超长单文本
        elif isinstance(field_value, str) and len(field_value) > max_length:
            log_data[field] = field_value[:max_length] + "..."
            log_data[f"{field}_full_length"] = len(field_value)

    # 3. 组合成日志字符串
    return f"{prefix} {log_data}"

def timing_decorator(func):
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        logger.info(f"\nfunc: {func.__name__} elapsed time:{end - start:.4f}s")
        return result
    return wrapper