import os
import shutil
from pathlib import Path
import logging
import yaml

from transformers import AutoTokenizer
from optimum.onnxruntime import ORTModelForFeatureExtraction, ORTModelForSequenceClassification
from .utils import MODEL_DIR, CONFIG_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 加载配置文件
with open(Path(CONFIG_DIR) / "config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

SUPPORTED_EMBEDDING_MODELS = []
SUPPORTED_RERANKER_MODELS = []
for model in config["models"]:
    if not model["device_type"] not in ["cpu-tei", "npu-tei"]:
        if model["task"] == "embeddings":
            SUPPORTED_EMBEDDING_MODELS.append(model["fullname"])
        elif model["task"] == "reranking":
            SUPPORTED_RERANKER_MODELS.append(model["fullname"])

SUPPORTED_MODELS = SUPPORTED_EMBEDDING_MODELS + SUPPORTED_RERANKER_MODELS

def download_model(model_id, local_dir, cache_dir, source="modelscope"):
    """下载模型核心函数"""
    shutil.rmtree(cache_dir, ignore_errors=True)
    # 下载模型（仅首次运行需要）
    if source == "huggingface":
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=model_id, local_dir=cache_dir, resume_download=True, local_dir_use_symlinks=False,
                        ) # huggingface # local_dir_use_symlinks: 避免使用符号链接
    elif source == "modelscope":
        from modelscope import snapshot_download
        snapshot_download(model_id=model_id, local_dir=cache_dir)
    else:
        raise Exception(
            f"Unsupported model source: '{source}'. "
            f"Please use one of the supported sources: huggingface or modelscope"
        )
    shutil.copytree(src=cache_dir, dst=local_dir)

def has_onnx_model(model_dir):
    """检查目录中是否存在ONNX模型"""
    model_path = Path(model_dir)

    # 检查是否存在以下任一ONNX文件结构：
    # 1. 根目录下的 model.onnx
    # 2. onnx/ 子目录中的任意.onnx文件
    # 3. 其他可能的ONNX文件路径
    check_paths = [
        model_path / "model.onnx",  # 常见单文件结构
        model_path / "onnx" / "model.onnx",  # 标准HF ONNX目录结构
    ]

    # 只要发现任一目标文件存在即返回True
    flag = any(p.exists() for p in check_paths)
    if not flag:
        onnx_files = list(model_path.glob("**/*.onnx"))
        if len(onnx_files) > 0:
            flag = True
    return flag

def convert_to_onnx(model_id, model_path):
    onnx_path = model_path / "onnx"
    ort_model = None
    if model_id in SUPPORTED_EMBEDDING_MODELS:
        # 文本嵌入模型（如 BAAI/bge-base-zh-v1.5）
        ort_model = ORTModelForFeatureExtraction.from_pretrained(
            model_path,
            export=True,
            provider="CPUExecutionProvider"  # 或 "CUDAExecutionProvider"
        )
    elif model_id in SUPPORTED_RERANKER_MODELS:
        # 文本分类/重排序模型（如 BAAI/bge-reranker-base）
        ort_model = ORTModelForSequenceClassification.from_pretrained(
            model_path,
            export=True,
            provider="CPUExecutionProvider"
        )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    # 4. 保存ONNX模型和tokenizer
    ort_model.save_pretrained(onnx_path)
    tokenizer.save_pretrained(onnx_path)
    return onnx_path

def process_model(model_id):
    """主函数：下载模型并转换为ONNX（如需要）"""
    logger.info(f"Processing model: {model_id}")
    local_dir = Path(MODEL_DIR) / os.path.basename(os.path.normpath(model_id))
    cache_dir = Path(MODEL_DIR) / "modelscope_cache"
    if not (local_dir.exists() and local_dir.is_dir()):
        try:
            download_model(model_id=model_id, local_dir=local_dir, cache_dir=cache_dir)
        finally:
            shutil.rmtree(cache_dir, ignore_errors=True)
        logger.info(f"Model downloaded to: {local_dir}")

    if model_id not in SUPPORTED_MODELS:
        return

    # 检测其中是否包含onnx模型
    if has_onnx_model(model_dir=local_dir):
        # 发现现有的ONNX模型
        logger.info("ONNX model detected, skipping conversion")
    else:
        # 如果没有,则进行转换
        logger.info("Converting model to ONNX format...")
        onnx_path = convert_to_onnx(model_id, Path(local_dir))
        logger.info(f"ONNX model saved to: {onnx_path}")
        # 将onnx_path转移到根目录下

        return

if __name__ == '__main__':
    for model_id in SUPPORTED_MODELS: # + ["OpenDataLab/PDF-Extract-Kit-1.0"]:
        process_model(model_id=model_id)
