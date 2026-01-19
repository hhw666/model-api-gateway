from typing import Any, List, Optional
from llama_index.core.bridge.pydantic import Field, PrivateAttr

from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle
from sentence_transformers import CrossEncoder
import torch
import torch_npu  # 导入昇腾NPU适配库
import os

class NPUSentenceTransformerRerank(BaseNodePostprocessor):
    model: str = Field(description="Sentence transformer model name.")
    top_n: int = Field(description="Number of nodes to return sorted by score.")
    device: str = Field(
        default="cpu",
        description="Device to use for sentence transformer.",
    )
    _model: Any = PrivateAttr()
    _device_: torch.device = PrivateAttr()
    def __init__(
            self,
            top_n: int = 2,
            model: str = "cross-encoder/stsb-distilroberta-base",
            device: Optional[str] = None): # npu:0
        # 让 Pydantic 初始化字段
        super().__init__(top_n=top_n, model=model, device=device or "cpu")
        # 验证模型路径
        if not os.path.exists(model):
            raise FileNotFoundError(f"模型路径不存在: {model}")
        # 加载模型（先在CPU加载，再迁移到NPU）
        self._model_ = CrossEncoder(model_name_or_path=model)
        # 使用torch_npu的方式制定NPU设备
        self._device_ = torch.device(self.device)
        self._model_.model = self._model_.model.to(self._device_)
        self._model_.eval()
    def _postprocess_nodes(
            self,
            nodes: List[NodeWithScore],
            query_bundle: Optional[QueryBundle] = None,
    ) -> List[NodeWithScore]:
        if not nodes:
            return []
        query = query_bundle.query_str
        pairs = [(query, node.text) for node in nodes]
        # 在NPU上推理(输入设备自动迁移到设备)
        with torch.no_grad():
            scores = self._model_.predict(pairs) # device=self._device_
        # 赋值分数并排序
        for node, score in zip(nodes, scores):
            node.score = score
        return sorted(nodes, key=lambda x: x.score, reverse=True)[:self.top_n]


