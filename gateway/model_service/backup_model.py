# local model, llama_index
import os
os.environ["OPENBLAS_NUM_THREADS"] = "128"
from typing import List, Union
from llama_index.core.schema import TextNode, NodeWithScore, QueryBundle
from llama_index.core.postprocessor import SimilarityPostprocessor
from optimum.onnxruntime import ORTModelForSequenceClassification  # type: ignore
import torch
from transformers import AutoTokenizer
import torch.nn.functional as F
import onnxruntime as ort
import asyncio

session_options = ort.SessionOptions()
session_options.intra_op_num_threads = 8  # 设置内部操作线程数
session_options.inter_op_num_threads = 8  # 设置并行操作线程数
session_options.execution_mode = ort.ExecutionMode.ORT_PARALLEL

from .utils import MODEL_DIR
from .llama_index_lib import (
    SentenceTransformerRerankManager,
    OptimumEmbeddingManager, SentenceTransformerManager, BGEM3FlagModelManager)

# torch.npu.empty_cache()  # NPU 环境

def logits_to_score_batch(logits):
    """
    将批量logits转换为scores

    Args:
        logits: tensor, 形状为 [batch_size, 2] 的logits张量

    Returns:
        scores: 正类的概率分数列表，范围在0-1之间
    """
    # 使用softmax将logits转换为概率
    probabilities = F.sigmoid(logits)

    # 返回所有样本的正类概率

    return probabilities


def sync_reranker(
        model: str,
        query: str,
        texts: List[str],
        score_threshold: float = 0.0,
        top_n: int = None,
        device: Union[str, int] = "cpu"
    ):
    """同步加载rerank模型（线程池执行）"""

    if device == "npu":
        from .llama_index_lib import NPUSentenceTransformerRerankManager
        nodes = [NodeWithScore(node=TextNode(text=text), score=0.0) for text in texts]
        indexes = {nodes[i].node_id: i for i in range(len(nodes))}

        query_bundle = QueryBundle(query)

        sentence_transformer_rerank = NPUSentenceTransformerRerankManager.get_rerank(
            top_n=top_n, model=model, device=device)
        nodes = sentence_transformer_rerank.postprocess_nodes(
            nodes=nodes, query_bundle=query_bundle)
        res = [{"index": indexes[node.node_id], "score": float(node.score)} for node in nodes]
        return res
    elif device == "cuda":
        return _sync_reranker_v1_(model, query, texts, score_threshold, top_n, device)
    elif device == "cpu":
        # 说明: 在254环境上v1会比v2更快
        return _sync_reranker_v1_(model, query, texts, score_threshold, top_n, device)
    else:
        return _reranker_cpu_v2_(model, query, texts, score_threshold, top_n, device)

async def async_reranker(
        model: str,
        query: str,
        texts: List[str],
        score_threshold: float = 0.0,
        top_n: int = None,
        device: Union[str, int] = "cpu"
    ):
    """同步加载rerank模型（线程池执行）"""

    if device == "npu":
        from .llama_index_lib import NPUSentenceTransformerRerankManager

        nodes = [NodeWithScore(node=TextNode(text=text), score=0.0) for text in texts]
        indexes = {nodes[i].node_id: i for i in range(len(nodes))}

        query_bundle = QueryBundle(query)

        sentence_transformer_rerank = await NPUSentenceTransformerRerankManager.aget_rerank(
            top_n=top_n, model=model, device=device)
        nodes = await sentence_transformer_rerank.apostprocess_nodes(
            nodes=nodes, query_bundle=query_bundle)
        similarity_post_processor = SimilarityPostprocessor(similarity_cutoff=score_threshold)
        nodes = await similarity_post_processor.apostprocess_nodes(nodes)

        res = [{"index": indexes[node.node_id], "score": float(node.score)} for node in nodes]
        return res
    elif device == "cuda":
        return await _async_reranker_v1_(model, query, texts, score_threshold, top_n, device)
    elif device == "cpu":
        try:
            # 说明: 在254环境上v1会比v2更快
            return await _async_reranker_v1_(model, query, texts, score_threshold, top_n, device)
        except Exception as e:
            return _reranker_cpu_v2_(model, query, texts, score_threshold, top_n, device)
    else:
        return await _async_reranker_v1_(model, query, texts, score_threshold, top_n, device)


def _reranker_cpu_v2_(
        model, query, texts,
        score_threshold: float = 0.0,
        top_n: int = None,
        device="cpu"):
    if not top_n:
        top_n = len(texts)
    tokenizer = AutoTokenizer.from_pretrained(
        str(os.path.join(MODEL_DIR, model)).replace("\\", "/"))
    # model = AutoModelForSequenceClassification.from_pretrained(
    #     str(os.path.join(MODEL_DIR, model)).replace("\\", "/"))
    model_ort = ORTModelForSequenceClassification.from_pretrained(
        str(os.path.join(MODEL_DIR, model)).replace("\\", "/"), session_options=session_options)

    pairs = [[query, text] for text in texts]
    # Tokenize sentences
    encoded_input = tokenizer(pairs, padding=True, truncation=True, return_tensors='pt')

    # scores_ort = model_ort(**encoded_input, return_dict=True).logits.view(-1, ).float()
    # Compute token embeddings
    with torch.inference_mode():
        scores = model_ort(**encoded_input, return_dict=True).logits.view(1, -1).float()

    scores = logits_to_score_batch(scores)
    scores = scores.tolist()[0]
    sorted_indices_desc = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_n]
    resp = [{"index": i, "score": scores[i]} for i in sorted_indices_desc if scores[i] > score_threshold]
    return resp


def _sync_reranker_v1_(
        model, query, texts,
        score_threshold: float = 0.0,
        top_n: int = None,
        device="cpu"):
    if not top_n:
        top_n = len(texts)

    nodes = [NodeWithScore(node=TextNode(text=text), score=0.0) for text in texts]
    indexes = {nodes[i].node_id: i for i in range(len(nodes))}

    query_bundle = QueryBundle(query)

    sentence_transformer_rerank = SentenceTransformerRerankManager.get_rerank(
        top_n=top_n,
        model=str(os.path.join(MODEL_DIR, model)).replace("\\", "/"),
        device=device)
    nodes = sentence_transformer_rerank.postprocess_nodes(nodes, query_bundle) # apostprocess_nodes

    similarity_post_processor = SimilarityPostprocessor(similarity_cutoff=score_threshold)
    nodes = similarity_post_processor.postprocess_nodes(nodes)

    resp = [{"index": indexes[node.node_id], "score": float(node.score)} for node in nodes]
    return resp


async def _async_reranker_v1_(
        model, query, texts,
        score_threshold: float = 0.0,
        top_n: int = None,
        device="cpu"):
    if not top_n:
        top_n = len(texts)

    nodes = [NodeWithScore(node=TextNode(text=text), score=0.0) for text in texts]
    indexes = {nodes[i].node_id: i for i in range(len(nodes))}

    query_bundle = QueryBundle(query)

    sentence_transformer_rerank = await SentenceTransformerRerankManager.aget_rerank(
        top_n=top_n,
        model=str(os.path.join(MODEL_DIR, model)).replace("\\", "/"),
        device=device)
    nodes = await sentence_transformer_rerank.apostprocess_nodes(nodes, query_bundle)

    similarity_post_processor = SimilarityPostprocessor(similarity_cutoff=score_threshold)
    nodes = await similarity_post_processor.apostprocess_nodes(nodes)

    resp = [{"index": indexes[node.node_id], "score": float(node.score)} for node in nodes]
    return resp


def sync_embedder(model, inputs, device, return_sparse: bool = False):
    if return_sparse:
        # 稀疏模型
        return _sync_sparse_embedder(model, inputs, device)
    else:
        # 稠密模型
        return _sync_dense_embedder(model, inputs, device)

async def async_embedder(model, inputs, device, return_sparse: bool = False):
    if return_sparse:
        # 稀疏模型
        return await _async_sparse_embedder(model, inputs, device)
    else:
        # 稠密模型
        return await _async_dense_embedder(model, inputs, device)

def _sync_dense_embedder(model, inputs, device):
    try:
        # method 1
        # from sentence_transformers import SentenceTransformer
        # embed_model = SentenceTransformer(
        #     model_name_or_path=str(os.path.join(MODEL_DIR, model)).replace("\\", "/"),
        #     device=device)
        embed_model = SentenceTransformerManager.get_embedding(
            model_name_or_path=str(os.path.join(MODEL_DIR, model)).replace("\\", "/"),
            device=device)
        if isinstance(inputs, list):
            return embed_model.encode(sentences=inputs).tolist()
        elif isinstance(inputs, str):
            return [embed_model.encode(sentences=inputs).tolist()]
        else:
            raise Exception(f"unrecognized type of 'inputs'.")
    except Exception as e0:
        try:
            # method 2
            # from llama_index.embeddings.huggingface_optimum import OptimumEmbedding
            # embed_model = OptimumEmbedding(
            #     folder_name=str(os.path.join(MODEL_DIR, model)).replace("\\", "/"),
            #     device=device)
            embed_model = OptimumEmbeddingManager.get_embedding(
                folder_name=str(os.path.join(MODEL_DIR, model)).replace("\\", "/"),
                device=device)
            if isinstance(inputs, list):
                return [embed_model.get_text_embedding(_input_) for _input_ in inputs]
            elif isinstance(inputs, str):
                return [embed_model.get_text_embedding(inputs)]
            else:
                raise Exception(f"unrecognized type of 'inputs'.")
        except Exception as e1:
            raise Exception(f"something error with embedding...{e0} & {e1}")

def _sync_sparse_embedder(model, inputs, device):
    try:
        embed_model = BGEM3FlagModelManager.get_embedding(
            model_name_or_path=str(os.path.join(MODEL_DIR, model)).replace("\\", "/"),
            use_fp16=True,
            devices=device)
        if isinstance(inputs, list):
            return embed_model.encode(
                inputs, return_dense=False, return_sparse=True, return_colbert_vecs=False
            )["lexical_weights"]
        elif isinstance(inputs, str):
            return [embed_model.encode(
                inputs, return_dense=False, return_sparse=True, return_colbert_vecs=False
            )["lexical_weights"]]
        else:
            raise Exception(f"unrecognized type of 'inputs'.")
    except Exception as e:
        raise Exception(f"something error with embedding...{e}")

def _sync_dense_encode_(embed_model, inputs):
    if isinstance(inputs, list):
        return embed_model.encode(sentences=inputs).tolist()
    elif isinstance(inputs, str):
        return [embed_model.encode(sentences=inputs).tolist()]
    else:
        raise Exception(f"unrecognized type of 'inputs'.")


async def _async_dense_embedder(model, inputs, device):

    try:
        # method 1
        # from sentence_transformers import SentenceTransformer
        # embed_model = SentenceTransformer(
        #     model_name_or_path=str(os.path.join(MODEL_DIR, model)).replace("\\", "/"),
        #     device=device)
        embed_model = await SentenceTransformerManager.aget_embedding(
            model_name_or_path=str(os.path.join(MODEL_DIR, model)).replace("\\", "/"),
            device=device)
        return await asyncio.to_thread(_sync_dense_encode_, embed_model, inputs)

    except Exception as e0:
        try:
            # method 2
            # from llama_index.embeddings.huggingface_optimum import OptimumEmbedding
            # embed_model = OptimumEmbedding(
            #     folder_name=str(os.path.join(MODEL_DIR, model)).replace("\\", "/"),
            #     device=device)
            embed_model = await OptimumEmbeddingManager.aget_embedding(
                folder_name=str(os.path.join(MODEL_DIR, model)).replace("\\", "/"),
                device=device)
            if isinstance(inputs, list):
                # return await asyncio.gather(
                #     *[embed_model.aget_text_embedding(_input_) for _input_ in inputs]
                # )
                return await embed_model.aget_text_embedding_batch(inputs)
            elif isinstance(inputs, str):
                return [await embed_model.aget_text_embedding(inputs)]
            else:
                raise Exception(f"unrecognized type of 'inputs'.")
        except Exception as e1:
            raise Exception(f"something error with embedding...{e0} & {e1}")

def _sync_sparse_encode_(embed_model, inputs):
    if isinstance(inputs, list):
        return embed_model.encode(
            inputs, return_dense=False, return_sparse=True, return_colbert_vecs=False
        )["lexical_weights"]
    elif isinstance(inputs, str):
        return [embed_model.encode(
            inputs, return_dense=False, return_sparse=True, return_colbert_vecs=False
        )["lexical_weights"]]
    else:
        raise Exception(f"unrecognized type of 'inputs'.")

async def _async_sparse_embedder(model, inputs, device):
    try:
        embed_model = await BGEM3FlagModelManager.aget_embedding(
            model_name_or_path=str(os.path.join(MODEL_DIR, model)).replace("\\", "/"),
            use_fp16=True,
            devices=device)
        return await asyncio.to_thread(_sync_sparse_encode_, embed_model, inputs)
    except Exception as e:
        raise Exception(f"something error with embedding...{e}")