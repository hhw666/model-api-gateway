import os
from pathlib import Path
from enum import Enum
import yaml
from llama_index_lib import (
    SentenceTransformerRerankManager, OptimumEmbeddingManager, HuggingFaceEmbeddingManager, BGEM3FlagModelManager)

from .utils import MODEL_DIR, CONFIG_DIR

RerankModelType = []
EmbeddingModelType = []
with open(Path(CONFIG_DIR / "config.yaml"), "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)
for model in config["models"]:
    if model["task"] == "embeddings":
        EmbeddingModelType.append(model["fullname"])
    elif model["task"] == "reranking":
        RerankModelType.append(model["fullname"])


# 预加载模型
for member in []: # RerankModelType:
    _ = SentenceTransformerRerankManager.get_rerank(
        top_n=2,
        model=Path(Path(MODEL_DIR) / member.value).as_posix(),
        device="cpu")

for member in []: # EmbeddingModelType:
    _ = OptimumEmbeddingManager.get_embedding(
        folder_name=Path(Path(MODEL_DIR) / member.value).as_posix(),
        device="cpu")
    # _ = HuggingFaceEmbeddingManager.get_embedding(
    #     model_name=Path(Path(MODEL_DIR) / member.value).as_posix())

# _ = BGEM3FlagModelManager.get_embedding(
#     model_name_or_path=Path(Path(MODEL_DIR) / 'bge-m3').as_posix(),
#     use_fp16=True)