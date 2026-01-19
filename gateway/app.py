import time
import asyncio
import aiohttp
import httpx
from copy import deepcopy
from fastapi import FastAPI, HTTPException, Request
from fastapi.openapi.docs import (
    get_swagger_ui_html,
)
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import os

# 最开头设置，确保在加载PyTorch/NumPy前生效
os.environ["OPENBLAS_NUM_THREADS"] = "128"
from pathlib import Path
import traceback
import yaml
import statistics
from contextlib import asynccontextmanager
from typing import Dict, Any, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import uuid
import logging
import logging.config

from model_service.utils import CONFIG_DIR, format_body_log
from model_service.log_core import init_async_logging, shutdown_async_logging

init_async_logging(Path(CONFIG_DIR) / "log.yaml")

from model_service.model_downloader import process_model, SUPPORTED_MODELS
from model_service.schema import (
    CreateEmbeddingRequest, CreateEmbeddingResponse, Embedding, Usage,
    CreateRerankRequest, CreateRerankResponse, Rerank)
from model_service.inference import backup_model_service, tei_api_service, vllm_api_service, device_api_service
from model_service.backend_monitor import backend_monitor
from model_service.http_client import AsyncHTTPTransportManager, AsyncHTTPClientPool
# 导入资源监控
from model_service.resource_monitor import ResourceMonitor, start_global_monitor, stop_global_monitor
from model_service.error_service import ServiceError
from model_service.executor_cpu import run_cpu_sync_in_executor

logger = logging.getLogger(__name__)


# -------------------------- 其他待优化点 --------------------------
# 多实例部署, 负载均衡, 多实例资源隔离
# 健康检查
# 任务队列（前端也需要改造轮询获取结果？？？）

# 全局并发限流（按任务类型）
# 根据TEI服务能力调整：embeddings耗资源多，限流更严格


# 待优化, 除了任务分批处理之外，是不是也可以做批量任务和并？？

# 加载配置文件
with open(Path(CONFIG_DIR) / "config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)
strategy = os.getenv("STRATEGY", "gateway") # gateway/service

# 动态生成模型端点映射（从配置文件读取）
MODEL_ENDPOINTS = {}
RERANK_MODEL_ENDPOINTS = {}
EMBED_MODEL_ENDPOINTS = {}
EMBED_S_MODEL_ENDPOINTS = {}
for model in config["models"]:
    model_name = model["name"]
    task_name = model["task"]
    if model["device_type"] in ["cpu-tei", "npu-tei", "npu-vllm"]:
        endpoint_url = f"http://{model['host']}:{model['port']}{model['endpoint']}"
        endpoint_info = {
            "url": endpoint_url,
            "task": model["task"],  # 记录模型类型（rerank/embed）
            "device_type": model["device_type"], # 调用方式
            "fullname": model["fullname"]
        }
    elif model["device_type"] in ["cuda", "npu"]:
        endpoint_info = {
            "task": model["task"],
            "device_type": f"{model['device_type']}:{model['device']}" if "device" in model.keys() else model["device_type"],
            "fullname": model["fullname"]
        }
    else:
        endpoint_info = {
            "task": model["task"],
            "device_type": model["device_type"],
            "fullname": model["fullname"]
        }
    MODEL_ENDPOINTS[(model_name, task_name)] = endpoint_info
    if task_name == "reranking":
        RERANK_MODEL_ENDPOINTS[(model_name, task_name)] = endpoint_info
    elif task_name == "embeddings":
        EMBED_MODEL_ENDPOINTS[(model_name, task_name)] = endpoint_info
    elif task_name == "sparse embeddings":
        EMBED_S_MODEL_ENDPOINTS[(model_name, task_name)] = endpoint_info

SERVICE_INFOS = {}
if "services" in config.keys():
    for service in config["services"]:
        device_type = service["device_type"]
        SERVICE_INFOS[device_type] = {
            "host": service["host"],
            "port": service["port"]
        }

# ==================== 企业级队列配置 ====================
@dataclass
class QueueTask:
    """队列任务封装"""
    task_id: str
    request: Any
    model_info: Dict[str, Any]
    service_key: Tuple[str, str]
    future: asyncio.Future  # 用于异步返回结果
    create_time: float = field(default_factory=time.time)

# 队列配置
INSTANCE_QUEUE_CONFIG = {
    "max_queue_size": 500,          # 每个队列最大容量
    "task_timeout": 300,            # 任务最大等待时间（秒）
    "batch_consume_size": 10,       # 消费者批量拉取任务数
    "batch_consume_timeout": 0.5,   # 批量消费等待超时（秒）
}
# 每个模型的并发限制
INSTANCE_CONCURRENCY_LIMITS = {
    "reranking": 100, # 16
    "embeddings": 500, # 4, vllm 测试 500并发也没有报错
    "sparse_embeddings": 50 # 2
}

# 按模型类型 + 模型 ID 限流
INSTANCE_SEMAPHORES: Dict[str, asyncio.Semaphore] = defaultdict(
    lambda: asyncio.Semaphore(10)
)

# 模型独立队列
INSTANCE_TASK_QUEUES: Dict[str, asyncio.Queue] = defaultdict(
    lambda: asyncio.Queue(maxsize=500)
)

# ===== 初始化模型实例限流和队列 =====
def init_model_limits_and_queues(model_endpoints: Dict[Tuple[str, str], Dict[str, Any]]):
    """初始化模型限流和队列"""
    for (model_name, task_name), _ in model_endpoints.items():
        limit = INSTANCE_CONCURRENCY_LIMITS.get(task_name, 10)
        INSTANCE_SEMAPHORES[f"{model_name}:{task_name}"] = asyncio.Semaphore(limit)
        INSTANCE_TASK_QUEUES[f"{model_name}:{task_name}"] = asyncio.Queue(
            maxsize=INSTANCE_QUEUE_CONFIG["max_queue_size"])

init_model_limits_and_queues(MODEL_ENDPOINTS)

# -------------------------- 应用初始化 --------------------------
for model_id in SUPPORTED_MODELS: # + ["OpenDataLab/PDF-Extract-Kit-1.0"]:
    is_main_process = True # os.getpid() == 1
    if is_main_process:
        process_model(model_id=model_id)

# ===== 消费者协程（批量处理任务） =====
async def task_consumer(queue_key: str, batch_size: int = 5):
    """
    任务消费者协程: 后台消费队列任务
    """
    semaphore = INSTANCE_SEMAPHORES[queue_key]
    queue = INSTANCE_TASK_QUEUES[queue_key]
    logger.info(f"✅ 启动模型队列消费者: {queue_key}")
#     while True:
#         batch = []
#         # 累积 batch_size 个任务
#         for _ in range(batch_size):
#             try:
#                 task_func, args = await asyncio.wait_for(queue.get(), timeout=0.5)
#                 batch.append((task_func, args))
#             except asyncio.TimeoutError:
#                 break
#
#         if batch:
#             # 并发执行批次任务
#             results = await asyncio.gather(
#                 *[task_func(*args) for task_func, args in batch],
#                 return_exceptions=True
#             )
#             # 标记任务完成
#             for _ in batch:
#                 queue.task_done()
#
#             # 处理结果（例如记录成功/失败数）
#             success_count = sum(1 for r in results if not isinstance(r, Exception))
#             logger.info(f"队列 {queue_name} 处理 {len(batch)} 个任务，成功 {success_count} 个")


# ===== 推理任务入队 =====
async def submit_task_to_queue(
        service_key: Tuple[str, str],
        batch_request,
        model_info):
    """"""
    queue_key = f"{service_key[0]}:{service_key[1]}"
    queue = INSTANCE_TASK_QUEUES[queue_key]
#     try:
#         # 非阻塞入队，如果队列满则抛出异常
#         queue.put_nowait((_inference_single_batch, (batch_request, model_info, service_key)))
#         logger.info(f"任务已入队: {queue_key}")
#     except asyncio.QueueFull:
#         logger.warning(f"队列已满: {queue_key}")
#         raise HTTPException(status_code=503, detail="服务繁忙，请稍后再试")

async def _inference_(request, model_type, task_id):
    # ========== 模型验证 ==========
    start_time = time.time()
    if model_type == "reranking":
        rerank_model_list = list({key[0] for key in RERANK_MODEL_ENDPOINTS.keys()})
        if request.model not in rerank_model_list:
            raise HTTPException(
                status_code=400,
                detail=f"模型不存在，支持的模型：{rerank_model_list} + {model_type}"
            )
        model_info = RERANK_MODEL_ENDPOINTS[(request.model, model_type)]
    elif model_type == "embeddings":
        embed_model_list = list({key[0] for key in EMBED_MODEL_ENDPOINTS.keys()})
        if request.model not in embed_model_list:
            raise HTTPException(
                status_code=400,
                detail=f"模型不存在，支持的模型：{embed_model_list} + {model_type}"
            )
        model_info = EMBED_MODEL_ENDPOINTS[(request.model, model_type)]
    elif model_type == "sparse embeddings":
        embed_s_model_list = list({key[0] for key in EMBED_S_MODEL_ENDPOINTS.keys()})
        if request.model not in embed_s_model_list:
            raise HTTPException(
                status_code=400,
                detail=f"模型不存在，支持的模型：{embed_s_model_list} + {model_type}"
            )
        model_info = EMBED_S_MODEL_ENDPOINTS[(request.model, model_type)]
    else:
        raise HTTPException(status_code=400, detail=f"invalid model task [{task_id}]...")

    # ========== 模型类型验证参数 ==========
    if model_type == "reranking": # npu-tei的调用
        if not request.top_n:
            request.top_n = len(request.documents)
        if not request.query or not request.documents:
            raise HTTPException(status_code=400, detail="rerank模型需要query和documents参数")
    elif model_type == "embeddings":  # embed类型
        if not request.input:
            raise HTTPException(status_code=400, detail="embedding模型需要input参数")
    elif model_type == "sparse embeddings":
        if not request.input:
            raise HTTPException(status_code=400, detail="embedding模型需要input参数")
    else:
        raise ValueError(f"不支持的任务类型：{model_type}")

    # ========== 动态分批 ==========
    # 新增: 生成后台服务标识（用于动态监控 及 获取最优批次）
    service_key = (request.model, model_type)
    # 获取基础最优批次
    device_type = model_info.get("device_type", "cpu")
    batch_size = await backend_monitor.get_optimal_batch_size(service_key)
    # 判断是否需要分批
    is_batch_needed = False
    input_list = []
    if model_type in ["embeddings", "sparse embeddings"]:
        input_list = request.input if isinstance(request.input, list) else [request.input]
        is_batch_needed = len(input_list) > batch_size
    elif model_type == "reranking":
        input_list = request.documents if isinstance(request.documents, list) else [request.documents]
        is_batch_needed = len(input_list) > batch_size

    # 分批处理（核心逻辑）
    if is_batch_needed:
        logger.warning(f"[{task_id}][{model_name} - {model_type}] 动态拆分批次：部署类型={device_type}, 原始数量={len(input_list)}, 批次大小={batch_size}")
        batches = [input_list[i:i + batch_size] for i in range(0, len(input_list), batch_size)]
        # 构建子请求任务
        tasks = []
        for batch_idx, batch in enumerate(batches):
            batch_request = deepcopy(request)
            if model_type in ["embeddings", "sparse embeddings"]:
                batch_request.input = batch
            elif model_type == "reranking":
                batch_request.documents = batch
                batch_top_n = request.top_n if request.top_n is not None else len(batch)
                batch_request.top_n = min(batch_top_n, len(batch))  # 批次内top_n适配
            # 调用子推理逻辑(内部无分批) -> 创建task, 立即调度
            # tasks.append(_inference_single_batch(batch_request, model_info, service_key))
            task = asyncio.create_task(wrapped_task(batch_idx, batch_request, model_info, service_key, task_id))
            tasks.append(task)

        # 待优化: 限制网关并发数(避免压垮TEI)
        # 并发转发批次（最大化利用后台算力）
        batch_responses = await asyncio.gather(*tasks, return_exceptions=False)
        batch_responses = sorted(batch_responses, key=lambda x: x[0])
        # 合并结果(优化异常处理和日志)
        all_resp = []
        base_index = 0
        for batch_idx, (idx, resp, err) in enumerate(batch_responses):
            if err is not None:
                logger.error(
                    f"[task_id={task_id}, batch={idx}] 批次执行失败，触发500错误：{str(err)}, 堆栈信息：{traceback.format_exc()}",
                    extra={"task_id": task_id}
                )
                if isinstance(err, ServiceError):
                    raise HTTPException(status_code=err.status_code, detail=err.detail)
                elif isinstance(err, HTTPException):
                    raise err # 抛出原始状态码
                else:
                    raise HTTPException(status_code=500, detail=f"[task={task_id},batch={idx}]执行失败：{str(err)}, 详细堆栈：{traceback.format_exc()}")
            elif resp is None or len(resp) == 0:
                logger.error(f"[task={task_id},batch={idx}] 无异常但返回结果为空，resp={resp}")
                raise HTTPException(status_code=500, detail=f"[task={task_id},batch={idx}] TEI返回空结果，无异常信息")

            if model_type == "reranking":
                # rerank 需要修正索引（批次内索引->全局索引）
                for item in resp:
                    item["index"] += base_index
                base_index += len(batches[batch_idx])
            all_resp.extend(resp)
        # rerank最终截取top_n
        if model_type == "reranking" and request.top_n and len(all_resp) > request.top_n:
            all_resp.sort(key=lambda x: x["score"], reverse=True)
            all_resp = all_resp[:request.top_n]
            # import heapq
            # all_resp = heapq.nlargest(request.top_n, all_resp, key=lambda x: x["score"])
        return all_resp
    else:
        # 小批次直接执行单批次推理
        resp = await _inference_single_batch(request, model_info, service_key, task_id)
        return resp

# 包装任务, 单独捕获异常
async def wrapped_task(b_idx, batch_request, model_info, service_key, task_id):
    try:
        result = await _inference_single_batch(
            request=batch_request,
            model_info=model_info,
            service_key=service_key,
            task_id=task_id)
        return b_idx, result, None
    except ServiceError as e:
        logger.error(
            f"[task_id={task_id}, batch={b_idx}]任务ServiceError：{e.detail}, 状态码：{e.status_code}",
            extra={"task_id": task_id}
        )
        return b_idx, None, e
    except HTTPException as e:
        logger.error(
            f"[task_id={task_id}, batch={b_idx}]任务HTTPException：{e.detail}, 状态码：{e.status_code}",
            extra={"task_id": task_id}
        )
        return b_idx, None, e
    except Exception as e:
        logger.error(
            f"[task_id={task_id}, batch={b_idx}]任务异常：{str(e)}, 堆栈信息：{traceback.format_exc()}",
            extra={"task_id": task_id}
        )
        return b_idx, None, e

async def _inference_single_batch(request, model_info, service_key, task_id):
    """单批次推理逻辑"""
    # 待优化: model_info 与 model_type是否合并
    model_type = model_info["task"]
    # 并发限流（避免请求过载）
    # semaphore = SEMAPHORES.get(model_type, asyncio.Semaphore(5))
    semaphore = INSTANCE_SEMAPHORES[f"{service_key[0]}:{service_key[1]}"]
    start_time = time.time()
    async with semaphore:
        end_time = time.time()
        logger.info(f"[{task_id}]批次执行排队等待耗时: {(end_time - start_time):.4f}s")
        # 新增: 标记后台活跃请求数+1
        start_time = time.time()
        await backend_monitor.inc_active_requests(service_key)
        # 转发请求
        try:
            # logger.info(f"执行{strategy}模式...")
            if strategy == "gateway":
                if model_info["device_type"] in ["cpu-tei", "npu-tei"]:
                    try:
                        # 动态超时: 基于历史响应耗时(避免固定超时)
                        avg_cost = statistics.mean(backend_monitor.response_times[service_key]
                                                   ) if backend_monitor.response_times.get(service_key) else 300
                        # 超时规则: 历史平均*3 或 保底120s, 封顶300s
                        _total_ = max(min(avg_cost * 3, 300), 60)
                        timeout = aiohttp.ClientTimeout(
                            connect=20,        # 连接超时10s（快速检测网络问题）
                            sock_read=_total_,  # 读取超时（核心）
                            total=_total_ + 20, # 总超时留余量
                            # cancel_on_timeout=False  # 禁用超时取消
                        )
                        # 核心转发
                        _start_time_ = time.time()
                        resp = await tei_api_service(
                            model_info=model_info, request=request, timeout=timeout)
                        if model_type == "sparse embeddings":
                            resp = [{str(item["index"]): item["value"] for item in sparse_list} for sparse_list in resp]

                        # 新增: 记录响应耗时(用于动态调整)
                        end_time = time.time()
                        logger.info(
                            f"[{task_id}]{model_type}请求成功, 耗时：{end_time - start_time:.4f}s, 核心耗时{end_time - _start_time_:.4f}, 结果：{str(resp)[0:10]}...")  # debug
                        await backend_monitor.record_response_time(service_key, end_time - start_time)
                        return resp
                    except ServiceError as e:
                        raise e
                    except Exception as e0:
                        # try:
                        #     traceback.print_exc()
                        #     logger.info(f"调用模型服务(device_type: {model_info['device_type']}, "
                        #                 f"url: {model_info['url']})计算失败,"
                        #                 f"转为使用备用CPU资源计算") # 调用gateway的cpu服务
                        #     # # 降级逻辑, 异步执行
                        #     # loop = asyncio.get_event_loop()
                        #     # return await loop.run_in_executor(
                        #     #     None, lambda: backup_model_service(model_info=model_info, request=request, device="cpu")
                        #     # ) # backup_model_service为同步方法
                        #     return await backup_model_service(model_info=model_info, request=request, device="cpu") # 性能与注释方案一致
                        # except Exception as e1:
                        #     traceback.print_exc()
                        #     raise Exception(f"调用失败：{str(e0)} & {str(e1)}")
                        # traceback.print_exc()
                        logger.error(
                            f"[{task_id}调用模型服务(device_type: {model_info['device_type']},"
                            f"url: {model_info['url']})计算失败{str(e0)}, 堆栈信息：{traceback.format_exc()}",
                            extra={"task_id": task_id}
                        )
                        raise Exception(f"[{task_id}]调用模型服务(device_type: {model_info['device_type']}, "
                                    f"url: {model_info['url']})计算失败, 详细信息: {traceback.format_exc()}")
                elif model_info["device_type"] in ["npu-vllm"]:
                    try:
                        avg_cost = statistics.mean(backend_monitor.response_times[service_key]
                                                   ) if backend_monitor.response_times.get(service_key) else 300
                        _total_ = max(min(avg_cost * 3, 300), 60)

                        _start_time_ = time.time()
                        resp = await vllm_api_service(
                            model_info=model_info, request=request)
                        end_time = time.time()
                        logger.info(
                            f"[{task_id}]{model_type}请求成功, 耗时：{end_time - start_time:.4f}s, 核心耗时{end_time - _start_time_:.4f}, 结果：{str(resp)[0:10]}...")  # debug
                        await backend_monitor.record_response_time(service_key, end_time - start_time)
                        return resp
                    except ServiceError as e:
                        raise e
                    except Exception as e0:
                        logger.error(
                            f"[{task_id}调用模型服务(device_type: {model_info['device_type']},"
                            f"url: {model_info['url']})计算失败{str(e0)}, 堆栈信息：{traceback.format_exc()}",
                            extra={"task_id": task_id}
                        )
                        raise Exception(f"[{task_id}]调用模型服务(device_type: {model_info['device_type']}, "
                                    f"url: {model_info['url']})计算失败, 详细信息: {traceback.format_exc()}")
                elif (model_info["device_type"].startswith(("cuda", "npu", "cpu")) and
                    model_info["device_type"].startswith(tuple(SERVICE_INFOS.keys()))):
                    try:
                        # 在另外一个容器服务上执行的服务
                        service_info = SERVICE_INFOS[model_info["device_type"].split(":")[0]]
                        # loop = asyncio.get_event_loop()
                        # return await loop.run_in_executor(
                        # None, lambda: device_api_service(service_info=service_info, request=request.model_dump(),
                        #                                 model_type=model_type)
                        # )
                        resp = await device_api_service(
                            service_info=service_info, request=request.model_dump(), model_type=model_type)
                        cost = time.time() - start_time
                        logger.info(f"[{task_id}]{model_type}请求成功, 耗时：{cost:.4f}s, 结果：{str(resp)[0:10]}...") # debug
                        return resp
                    except Exception as e:
                        logger.info(f"[{task_id}]调用模型服务(device_type: {model_info['device_type']})计算失败,"
                                    f"转为使用备用CPU资源计算, 详细信息: {traceback.format_exc()}")
                        resp = await backup_model_service(
                            model_info=model_info, request=request, device="cpu")
                        return resp
                elif model_info["device_type"] != "cpu":
                    # 执行在本容器内
                    try:
                        resp = await backup_model_service(
                            model_info=model_info, request=request, device=model_info["device_type"])
                        return resp
                    except Exception as e:
                        logger.info(f"[{task_id}]调用模型服务(device_type: {model_info['device_type']})计算失败,"
                                    f"转为使用备用CPU资源计算, 详细信息: {traceback.format_exc()}")
                        resp = await backup_model_service(
                            model_info=model_info, request=request, device="cpu")
                        return resp
                else:
                    resp = await backup_model_service(
                        model_info=model_info, request=request, device=model_info["device_type"])
                    return resp
            else: # service:
                # loop = asyncio.get_event_loop()
                # return await loop.run_in_executor(
                # None,
                #     lambda: backup_model_service(model_info=model_info, request=request, device=model_info["device_type"])
                # ) # backup_model_service为同步方法
                resp = await backup_model_service(
                    model_info=model_info, request=request, device=model_info["device_type"])
                return resp
        except Exception as e:
            logger.error(f"[{task_id}]推理批次失败：{str(e)}, 堆栈信息：{traceback.format_exc()}")
            raise  # 向上抛出，便于上层统一处理500错误
        finally:
            # 新增：标记后台活跃请求数-1（无论成功/失败）
            await backend_monitor.dec_active_requests(service_key)
            # if 'resp' in locals() and resp is not None:
            #     del resp
            # 记录总耗时
            # total_cost = time.time() - start_time
            # logger.info(f"批次处理完成（最终状态：{'成功' if 'resp' in locals() else '失败'}），总耗时：{total_cost:.4f}s")

# -------------------------- 应用生命周期 --------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动/关闭时初始化/释放资源
    Lifespan context manager to handle startup and shutdown events.
    """
    is_main_process = True

    if is_main_process:
        # ========== 启动阶段 ==========
        logger.info("🚀 服务启动中...")
        # 初始化异步HTTP客户端
        # await AsyncHTTPTransportManager.get_transport()
        app.state.pool = AsyncHTTPClientPool(instances=[])
        await app.state.pool.init()

        # 记录初始资源状态
        ResourceMonitor.log_resource_usage("📊 [启动时] ")
        # 启动定期资源监控（每60秒）
        start_global_monitor(interval=60)
        # # 启动所有模型的消费者
        # for queue_name in INSTANCE_QUEUES.keys():
        #     asyncio.create_task(task_consumer(queue_name, batch_size=5))
        logger.info("✅ 服务启动完成")
    yield
    if is_main_process:
        # ========== 关闭阶段 ==========
        # 停止资源监控
        stop_global_monitor()
        logger.info("🛑 服务关闭中...")
        # RabbitMQPool.close()
        # await AIORabbitMQPool.close()
        # await AIORedisPool.close()
        # 记录最终资源状态
        ResourceMonitor.log_resource_usage("📊 [关闭时] ")
        # 关闭异步HTTP客户端
        # await AsyncHTTPTransportManager.close()
        await app.state.pool.close()

        shutdown_async_logging()
        logger.info("✅ 服务已关闭")


app = FastAPI(title="TEI Dynamic Gateway",
              description="嵌入及重排推理服务",
              version="2.0.0",
              docs_url=None,  # 关闭默认的/docs
              redoc_url=None,  # 可选：如果使用ReDoc也关闭
              lifespan=lifespan,
              )
# 配置静态文件目录（关键：让FastAPI能访问本地静态资源）
# 确保静态目录存在
static_dir = Path(__file__).parent / "static"
if not static_dir.exists():
    static_dir.mkdir(parents=True, exist_ok=True)

app.mount(
    "/static",  # 访问路径前缀
    StaticFiles(directory=static_dir),  # 本地目录
    name="static"
)

# 浏览器跨域访问中间件CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许所有来源，生产环境改成具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# # 注册路由
# app.include_router(websocket_api.router)
# app.include_router(health_api.router)

# -------------------------- Swagger配置 --------------------------
@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui_html():
    print(f"static_dir: {static_dir}")
    return get_swagger_ui_html(
        openapi_url=app.openapi_url, # 自动指向/openapi.json
        title=app.title,
        # oauth2_redirect_url=app.swagger_ui_oauth2_redirect_url,
        swagger_js_url="/static/swagger-ui/swagger-ui-bundle.js",
        swagger_css_url="/static/swagger-ui/swagger-ui.css",
        swagger_favicon_url="/static/swagger-ui/favicon.png",
    )

# -------------------------- 全局无阻塞转发中间件 --------------------------
@app.middleware("http")
async def no_block_middleware(request: Request, call_next):
    """
    无固定超时：Gateway仅负责投递请求，不限制转发时间
    后台处理多久，Gateway就等多久（但通过动态策略避免后台过载）
    待优化: gateway层添加并发限流，防止通过处理过多推理请求
    """
    try:
        response = await call_next(request)  # 无超时限制，完全跟随后台
        return response
    except Exception as e:
        logger.error(f"转发异常: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={"error": "Gateway Error", "message": str(e)}
        )

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """全局异常处理：保留原始错误码，输出完整错误日志"""
    # 提取原始状态码
    if isinstance(exc, HTTPException):
        status_code = exc.status_code
        detail = exc.detail
    elif isinstance(exc, ServiceError):
        status_code = exc.status_code
        detail = exc.detail
    else:
        # 真正的未知异常，才返回500
        status_code = 500
        detail = f"未知错误：{str(exc)}"

    # 强制输出错误日志（包含关键字+堆栈）
    error_log = f"""
    ==================== ERROR LOG START ====================
    请求路径: {request.url.path}
    请求方法: {request.method}
    错误时间: {time.strftime('%Y-%m-%d %H:%M:%S')}
    错误状态码: {status_code}
    错误详情: {detail}
    完整堆栈: {traceback.format_exc()}
    ==================== ERROR LOG END ====================
    """
    logger.error(error_log)  # 一定会输出到日志文件/控制台

    # 返回原始状态码，而非统一500
    return JSONResponse(
        status_code=status_code,
        content={
            "detail": detail,
            "error_type": type(exc).__name__,
            "request_id": getattr(request.state, "task_id", "unknown")  # 绑定task_id
        }
    )

# -------------------------- 核心接口：Embedding（动态适配） --------------------------
@app.post("/v1/embeddings", response_model=CreateEmbeddingResponse)
async def get_embedding(request: CreateEmbeddingRequest):
    start_time = time.time()
    task_id = str(uuid.uuid4())
    _tmp_ = format_body_log(
        body=request, critical_fields=["model"],
        large_fields={"input": {"max_samples": 2, "max_length": 5}},
        prefix=f"embedding starting[{task_id}]...")
    logger.info(f"{_tmp_}, elapsed_time: {(time.time() - start_time):.4f}s")

    try:
        model_type = "sparse embeddings" if request.return_sparse else "embeddings"
        resp = await _inference_(request, model_type=model_type, task_id=task_id)

        # 输出结果组装成标准格式
        if request.return_sparse:
            output = {"object": "list",
                      "data": [Embedding(object="sparse_embedding", embedding=item, index=idx)
                               for idx, item in enumerate(resp)],
                      "model": request.model,
                      "usage": Usage(prompt_tokens=None, total_tokens=None)}
        else:
            output = {"object": "list",
                      "data": [Embedding(object="embedding", embedding=item, index=idx)
                               for idx, item in enumerate(resp)],
                      "model": request.model,
                      "usage": Usage(prompt_tokens=None, total_tokens=None)}
        logger.info(f"embedding completed[{task_id}]. elapsed_time: {(time.time() - start_time):.4f}s")
        logger.info(f"results: {str(output)[0:20]}...") # debug
        return output
    except HTTPException as e:
        logger.error(f"[Embedding失败] task_id={task_id}, 状态码={e.status_code}, 详情={e.detail}")
        raise # 抛出原始状态码（如408/429/400）
    except ServiceError as e:
        logger.error(f"[Embedding失败] task_id={task_id}, 状态码={e.status_code}, 详情={e.detail}")
        raise HTTPException(status_code=e.status_code, detail=f"[task_id={task_id}] {e.detail}")
    except Exception as e:
        # traceback.print_exc()
        error_detail = f"[task_id={task_id}] Embedding处理失败：{str(e)}，堆栈信息：{traceback.format_exc()}"
        logger.error(f"[Embedding失败] {error_detail}")
        raise HTTPException(status_code=500, detail=error_detail)

@app.post("/v1/rerank", response_model=CreateRerankResponse)
async def get_rerank(request: CreateRerankRequest):
    start_time = time.time()
    task_id = str(uuid.uuid4())
    _tmp_ = format_body_log(
            body=request, critical_fields=["model"],
            large_fields={"query": {"max_samples": 2, "max_length": 50},
                          "documents": {"max_samples": 2, "max_length": 50}},
            optional_fields=["top_n", "score_threshold"],
            prefix=f"reranker starting[{task_id}]...")
    logger.info(_tmp_)
    try:
        resp = await _inference_(request, model_type="reranking", task_id=task_id)
        # 输出结果组装成标准格式
        if request.return_documents:
            output = {"results": [Rerank(index=item["index"], relevance_score=item["score"],
                                     document=request.documents[item["index"]])
                                for idx, item in enumerate(resp)]}
        else:
            output = {"results": [Rerank(index=item["index"], relevance_score=item["score"])
                                for idx, item in enumerate(resp)]}
        end_time = time.time()
        logger.info(f"reranker completed[{task_id}]. elapsed_time: {(end_time - start_time):.4f}s")
        if "results" in output.keys():
            _tmp_ = [format_body_log(
                body=output["results"][i],
                critical_fields=["index", "relevance_score"],
                large_fields={"document": {"max_samples": 2, "max_length": 50}},
                optional_fields=[],
                prefix="") for i in range(len(resp))]
            logger.info(f"results[{task_id}]: {str(_tmp_)[0:200]}...") # debug
        return output
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Rerank失败: {str(e)}, 详细信息: {traceback.format_exc()}")


if __name__ == "__main__":
    import uvicorn

    # 从配置文件读取网关端口
    # if strategy == "gateway":
    gateway_port = config["gateway"]["port"]

    # 最大化利用CPU（无固定worker数，用CPU核心数*2）
    workers = os.cpu_count() * 2
    uvicorn.run(app, host="0.0.0.0",
                port=gateway_port,

                # reload=False, # 生产环境关闭reload
                # workers=4, # 生产环境根据CPU核心数调整
                # log_config=None, # 使用自定义loguru日志
                log_level="info", # "info", # 仅记录错误日志
                # reload=True
                )
                # limit_max_requests=100*1024*1024)

    # try:
    #     # 执行异步测试
    #     asyncio.run(get_embedding(request = CreateEmbeddingRequest(input="sfdgd", model="bge-m3",
    #     return_sparse=False)))
    #     logger.info("测试程序正常退出（无错误）")
    #     sys.exit(0)  # 显式返回0表示成功
    # except Exception as e:
    #     logger.critical(f"测试程序执行失败：{str(e)}", exc_info=True)
    #     sys.exit(1)  # 显式

# 统一请求体模型
# class ModelRequest(BaseModel):
#     model: str  # 模型名称
#     query: str = None  # rerank需要
#     texts: list[str] = None  # rerank需要
#     score_threshold: float = 0.0 # rerank需要
#     top_n: int = None # rerank需要
#     inputs: list[str] = None  # embed需要


# def backup_model_service(model_info, request, device):
#     # 检测是否下载了模型, 并包含ONNX
#     process_model(model_id=model_info["fullname"])
#     # CPU计算
#     if model_info["task"] == "reranking":
#         from model_service.backup_model import reranker
#         resp = reranker(model=request.model,
#                         query=request.query,
#                         texts=request.texts,
#                         score_threshold=request.score_threshold,
#                         top_n=request.top_n,
#                         device=device)
#         return resp
#     elif model_info["task"] == "embeddings":
#         from model_service.backup_model import embedder
#         resp = embedder(model=request.model,
#                         inputs=request.inputs,
#                         device=device)
#         return resp

# @app.post("/inference", summary="统一模型推理接口")
# async def inference(request: ModelRequest):
#     # 验证模型是否存在
#     model_list = list({key[0] for key in MODEL_ENDPOINTS.keys()})
#     if request.model not in model_list:
#         raise HTTPException(
#             status_code=400,
#             detail=f"模型不存在，支持的模型：{model_list}"
#         )

#     model_info = MODEL_ENDPOINTS[request.model] # 待修改
#     payload = {}
#
#     if model_info["task"] == "reranking":
#         if not request.top_n:
#             request.top_n = len(request.texts)
#         else:
#             request.top_n = request.top_n
#
#     # 根据模型类型验证参数
#     if model_info["task"] == "reranking":
#         if not request.query or not request.texts:
#             raise HTTPException(status_code=400, detail="rerank模型需要query和texts参数")
#         payload = {"query": request.query, "texts": request.texts}
#     elif model_info["task"] == "embeddings":  # embed类型
#         if not request.inputs:
#             raise HTTPException(status_code=400, detail="embedding模型需要inputs参数")
#         payload = {"inputs": request.inputs}
#     else:
#         raise Exception("invalid model task...")
#
#     # 转发请求
#     if model_info["device_type"] in ["cpu-tei", "npu-tei"]:
#         try:
#             response = requests.post(
#                 model_info["url"],
#                 json=payload,
#                 headers={"Content-Type": "application/json"},
#                 timeout=30
#             )
#             response.raise_for_status()
#             resp = response.json()
#             # 结果后处理
#             if model_info["task"] == "reranking":
#                 resp = [r for r in resp if r["score"] >= request.score_threshold]
#                 resp = resp[: request.top_n]
#             elif model_info["task"] == "embeddings":
#                 pass
#             return resp
#         except Exception as e:
#             # raise HTTPException(status_code=500, detail=f"调用失败：{str(e)}")
#             try:
#                 traceback.print_exc()
#                 logger.info(f"调用模型服务(device_type: {model_info['device_type']}, url: {model_info['url']})计算失败,"
#                             f"转为使用备用CPU资源计算")
#                 return backup_model_service(model_info, request, device="cpu")
#             except Exception as e:
#                 raise Exception(f"调用失败：{str(e)}")
#     else:
#         try:
#             if model_info["device_type"] in ["cuda"]: # and model_info["task"] == "embeddings":
#                 return backup_model_service(
#                     model_info, request, device=model_info["device_type"])
#             # elif model_info["device_type"] in ["cuda"]:
#             #     return backup_model_service(model_info, request, device=model_info["device_type"])
#             else:
#                 return backup_model_service(model_info, request, device="cpu")
#         except:
#             traceback.print_exc()
#             logger.info(f"调用模型服务(device_type: {model_info['device_type']})计算失败,"
#                         f"转为使用备用CPU资源计算")
#             return backup_model_service(model_info, request, device="cpu")
