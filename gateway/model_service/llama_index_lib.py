import copy
import logging
from llama_index.core.postprocessor import SentenceTransformerRerank, SimilarityPostprocessor
from llama_index.embeddings.huggingface_optimum import OptimumEmbedding
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from sentence_transformers import SentenceTransformer
# from sentence_transformers.util import get_device_name

from typing import Dict, Tuple, Any, Optional, Union, List
from cachetools import FIFOCache
import asyncio
logger = logging.getLogger(__name__)


# 用于缓存已加载的模型实例
_sentence_transformer_rerank_model_cache = FIFOCache(maxsize=3)
# 可选：为异步场景添加锁，避免多异步任务同时加载同一个模型（缓存击穿）
_sentence_transformer_rerank_model_load_lock = asyncio.Lock()
# 替换为带最大容量的有序字典，超出时淘汰最早使用的实例
class SentenceTransformerRerankManager:
    @staticmethod
    def get_rerank(top_n: int, model: str, device: str):
        """获取reranker实例，使用缓存避免重复加载模型"""
        # 检查模型是否已在缓存中
        if model not in _sentence_transformer_rerank_model_cache:
            # 首次加载模型并缓存
            _sentence_transformer_rerank_model_cache[model] = SentenceTransformerRerank(
                top_n=top_n,  # 首次加载时的top_n不影响，后续可动态调整
                model=model,
                device=device,
            )

        # 从缓存获取模型并更新top_n
        reranker = _sentence_transformer_rerank_model_cache[model]
        reranker.top_n = top_n  # 动态调整top_n
        return reranker

    @staticmethod
    async def aget_rerank(top_n: int, model: str, device: str):
        """获取reranker实例，使用缓存避免重复加载模型"""
        # 检查模型是否已在缓存中
        if model not in _npu_sentence_transformer_rerank_model_cache:
            # 首次加载模型并缓存
            async with _sentence_transformer_rerank_model_load_lock:
                loop = asyncio.get_running_loop()
                _npu_sentence_transformer_rerank_model_cache[model] = await loop.run_in_executor(
                    None,  # 使用默认线程池
                    lambda: SentenceTransformerRerank(top_n=top_n, model=model, device=device)
                )

        # 从缓存获取模型并更新top_n
        reranker = _npu_sentence_transformer_rerank_model_cache[model]
        reranker.top_n = top_n  # 动态调整top_n
        return reranker

_npu_sentence_transformer_rerank_model_cache = FIFOCache(maxsize=3)
_npu_sentence_transformer_rerank_model_load_lock = asyncio.Lock()
# 替换为带最大容量的有序字典，超出时淘汰最早使用的实例
class NPUSentenceTransformerRerankManager:
    @staticmethod
    def get_rerank(top_n: int, model: str, device: str):
        """获取reranker实例，使用缓存避免重复加载模型"""
        from .npu_sbert_rerank import NPUSentenceTransformerRerank
        # 检查模型是否已在缓存中
        if model not in _npu_sentence_transformer_rerank_model_cache:
            # 首次加载模型并缓存
            _npu_sentence_transformer_rerank_model_cache[model] = NPUSentenceTransformerRerank(
                top_n=top_n,  # 首次加载时的top_n不影响，后续可动态调整
                model=model,
                device=device,
            )

        # 从缓存获取模型并更新top_n
        reranker = _npu_sentence_transformer_rerank_model_cache[model]
        reranker.top_n = top_n  # 动态调整top_n
        return reranker

    @staticmethod
    async def aget_rerank(top_n: int, model: str, device: str):
        """获取reranker实例，使用缓存避免重复加载模型"""
        from .npu_sbert_rerank import NPUSentenceTransformerRerank
        # 检查模型是否已在缓存中
        if model not in _npu_sentence_transformer_rerank_model_cache:
            # 首次加载模型并缓存
            async with _npu_sentence_transformer_rerank_model_load_lock:
                loop = asyncio.get_running_loop()
                _npu_sentence_transformer_rerank_model_cache[model] = await loop.run_in_executor(
                    None,  # 使用默认线程池
                    lambda: NPUSentenceTransformerRerank(top_n=top_n, model=model, device=device)
                )

        # 从缓存获取模型并更新top_n
        reranker = _npu_sentence_transformer_rerank_model_cache[model]
        reranker.top_n = top_n  # 动态调整top_n
        return reranker


_optimum_embedding_model_cache = FIFOCache(maxsize=3)
_optimum_embedding_model_load_lock = asyncio.Lock()
class OptimumEmbeddingManager:
    @staticmethod
    def get_embedding(folder_name: str, device: Optional[str] = None):
        if folder_name not in _optimum_embedding_model_cache:
            _optimum_embedding_model_cache[folder_name] = OptimumEmbedding(
                folder_name=folder_name, device=device)
        return _optimum_embedding_model_cache[folder_name]

    @staticmethod
    async def aget_embedding(folder_name: str, device: Optional[str] = None):
        """
        异步获取Optimum嵌入模型（用于异步流程，无阻塞）
        :param folder_name: 模型文件夹路径
        :param device: 运行设备（cpu/cuda等）
        :return: 缓存的OptimumEmbedding实例
        """
        if folder_name in _optimum_embedding_model_cache:
            return _optimum_embedding_model_cache[folder_name]
        async with _optimum_embedding_model_load_lock:
            # 双重检查: 避免锁释放前其他任务已加载完成
            loop = asyncio.get_running_loop()
            embedding_model = await loop.run_in_executor(
                None,  # 使用默认线程池
                lambda: OptimumEmbedding(folder_name=folder_name, device=device)
            )
            # 存入缓存
            _optimum_embedding_model_cache[folder_name] = embedding_model
            return embedding_model


_huggingface_embedding_model_cache = FIFOCache(maxsize=3)
_huggingface_embedding_model_load_lock = asyncio.Lock()
class HuggingFaceEmbeddingManagerCore:
    def __init__(self):
        self._huggingface_embedding_model_cache = _huggingface_embedding_model_cache

    def get_embedding(self,model_name: str, device: Optional[str] = None):
        if model_name not in self._huggingface_embedding_model_cache:
            self._huggingface_embedding_model_cache[model_name] = HuggingFaceEmbedding(model_name, device)
        return self._huggingface_embedding_model_cache[model_name]

    async def aget_embedding(self,model_name: str, device: Optional[str] = None):
        if model_name not in self._huggingface_embedding_model_cache:
            async with _huggingface_embedding_model_load_lock:
                # 双重检查: 避免锁释放前其他任务已加载完成
                loop = asyncio.get_running_loop()
                self._huggingface_embedding_model_cache[model_name] = await loop.run_in_executor(
                    None,  # 使用默认线程池
                    lambda: HuggingFaceEmbedding(model_name, device)
                )
        return self._huggingface_embedding_model_cache[model_name]
HuggingFaceEmbeddingManager = HuggingFaceEmbeddingManagerCore()


_bgem3_flag_model_cache = FIFOCache(maxsize=3)
_bgem3_flag_model_load_lock = asyncio.Lock()
class BGEM3FlagModelManager:
    @staticmethod
    def get_embedding(model_name_or_path: str, use_fp16: bool = True, devices: Optional[Union[str, List[str]]] = None):
        if model_name_or_path not in _bgem3_flag_model_cache:
            from FlagEmbedding import BGEM3FlagModel
            _bgem3_flag_model_cache[model_name_or_path] = BGEM3FlagModel(
                model_name_or_path, use_fp16=use_fp16, devices=devices)
        return _bgem3_flag_model_cache[model_name_or_path]

    @staticmethod
    async def aget_embedding(model_name_or_path: str, use_fp16: bool = True, devices: Optional[Union[str, List[str]]] = None):
        if model_name_or_path not in _bgem3_flag_model_cache:
            from FlagEmbedding import BGEM3FlagModel
            async with _bgem3_flag_model_load_lock:
                # 双重检查: 避免锁释放前其他任务已加载完成
                loop = asyncio.get_running_loop()
                _bgem3_flag_model_cache[model_name_or_path] = await loop.run_in_executor(
                    None,  # 使用默认线程池
                    lambda: BGEM3FlagModel(model_name_or_path, use_fp16=use_fp16, devices=devices))
        return _bgem3_flag_model_cache[model_name_or_path]

_sentence_transformer_cache = FIFOCache(maxsize=3)
_sentence_transformer_load_lock = asyncio.Lock()
class SentenceTransformerManager:
    @staticmethod
    def get_embedding(model_name_or_path: str, device: str):
        if model_name_or_path not in _sentence_transformer_cache:
            _sentence_transformer_cache[model_name_or_path] = SentenceTransformer(
                model_name_or_path=model_name_or_path, device=device)
        return _sentence_transformer_cache[model_name_or_path]

    @staticmethod
    async def aget_embedding(model_name_or_path: str, device: str):
        if model_name_or_path not in _sentence_transformer_cache:
            async with _sentence_transformer_load_lock:
                # 双重检查: 避免锁释放前其他任务已加载完成
                loop = asyncio.get_running_loop()
                _sentence_transformer_cache[model_name_or_path] = await loop.run_in_executor(
                    None,  # 使用默认线程池
                    lambda: SentenceTransformer(model_name_or_path=model_name_or_path, device=device))
        return _sentence_transformer_cache[model_name_or_path]