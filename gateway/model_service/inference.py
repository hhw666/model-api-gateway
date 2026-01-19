import asyncio
import time
import httpx
import aiohttp
from typing import Optional, Any
import traceback
from tenacity import (
    retry, stop_after_attempt, wait_exponential,
    retry_if_exception_type, retry_if_not_exception_type,
    before_sleep_log,
    RetryError)
import logging

logger = logging.getLogger(__name__)

from .model_downloader import process_model
from .error_service import ServiceError
from .http_client import AsyncHTTPClientFactory, AsyncHTTPClientPool

# 新增：批次大小动态缩放配置
BATCH_SCALE_FACTOR = 0.8  # 每次重试批次缩小为原来的80%
MIN_EMBED_BATCH = 10      # Embedding最小批次（避免过小）

# # # # #
# 待优化: 当出现424时, 例如
# Exception: TEI请求失败：TEI服务返回错误状态码（424）：{"error":"Backend error: Server error: Error, message length too large: found 106001696 bytes, the limit is: 104857600 bytes","error_type":"Backend"}
# 动态缩放批次


async def backup_model_service(model_info, request, device):
    # 检测是否下载了模型, 并包含ONNX -> 异步执行
    process_model(model_id=model_info["fullname"])

    # CPU计算
    if model_info["task"] == "reranking":
        # 推理是CPU密集型，提交到线程池
        from .backup_model import sync_reranker, async_reranker

        if device.startswith("npu"):
            # from .executor_npu import run_npu_sync_in_executor
            # return await run_npu_sync_in_executor(
            #     sync_reranker,
            #     model=request.model,
            #     query=request.query,
            #     texts=request.documents,
            #     score_threshold=request.score_threshold,
            #     top_n=request.top_n,
            #     device=device
            # )
            return await async_reranker(
                model=request.model, query=request.query, texts=request.documents,
                score_threshold=request.score_threshold, top_n=request.top_n, device=device)

        # from .executor_cpu import run_cpu_sync_in_executor
        # return await run_cpu_sync_in_executor(
        #     sync_reranker,
        #     model=request.model,
        #     query=request.query,
        #     texts=request.documents,
        #     score_threshold=request.score_threshold,
        #     top_n=request.top_n,
        #     device=device
        # )
        return await async_reranker(
            model=request.model, query=request.query, texts=request.documents,
            score_threshold=request.score_threshold, top_n=request.top_n, device=device)

    elif model_info["task"] in ["embeddings", "sparse embeddings"]:
        from .backup_model import sync_embedder, async_embedder
        if device.startswith("npu"):
            # from .executor_npu import run_npu_sync_in_executor
            # return await run_npu_sync_in_executor(
            #     sync_embedder,
            #     model=request.model,
            #     inputs=request.input,
            #     device=device,
            #     return_sparse=request.return_sparse
            # )
            return await async_embedder(
                model=request.model, inputs=request.input,
                device=device, return_sparse=request.return_sparse)

        # from .executor_cpu import run_cpu_sync_in_executor
        # return await run_cpu_sync_in_executor(
        #     sync_embedder,
        #     model=request.model,
        #     inputs=request.input,
        #     device=device,
        #     return_sparse=request.return_sparse
        # )
        return await async_embedder(
            model=request.model, inputs=request.input,
            device=device, return_sparse=request.return_sparse)


@retry(
    stop=stop_after_attempt(2),  # 重试次数从3→2（减少TEI负载）
    wait=wait_exponential(multiplier=1, min=2, max=10),  # 2s→4s→10s（指数退避）
    # 仅重试连接类错误，超时/状态码错误不重试
    retry=(
        retry_if_exception_type((
            aiohttp.ClientConnectionError,  # 连接失败
            aiohttp.ClientConnectorError,   # 连接器错误
            aiohttp.ServerDisconnectedError, # 服务端断开
            # # 捕获包含424错误的Exception
            # Exception,
        )) &
        retry_if_not_exception_type((
            asyncio.TimeoutError,           # 超时不重试（避免无效等待）
            aiohttp.ClientResponseError,    # 状态码错误不重试
            Exception                       # 其他业务异常不重试
        ))
    ),
    before_sleep=lambda retry_state: logger.warning(
        f"TEI_SERVICE请求重试 {retry_state.attempt_number} 次，原因：{retry_state.outcome.exception()}"
    ),
    reraise=True  # 重试失败后重新抛出异常，便于上层处理
)
async def tei_api_service(model_info, request, timeout):
    payload = {}
    # 根据模型类型验证参数, 严格参数校验（避免无效请求）
    try:
        if model_info["task"] == "reranking":  # npu-tei的调用
            payload = {"query": request.query, "texts": request.documents}
        elif model_info["task"] == "embeddings":  # embed类型
            payload = {"inputs": request.input}
        elif model_info["task"] == "sparse embeddings":
            payload = {"inputs": request.input, "return_sparse": True}
        else:
            raise ValueError(f"不支持的任务类型：{model_info['task']}")
        #logger.debug(f"调用TEI_SERVICE服务后端, payload: {payload}")
    except AttributeError as e:
        raise ValueError(f"请求参数缺失：{str(e)}")

    resp = []
    try:
        client = await AsyncHTTPClient.create_session()
        start_time = time.time()
        async with client.post(
            url=model_info["url"],
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=timeout,
            # 禁用请求取消（可选，避免异步任务被意外取消）
            # cancel_on_timeout=False # 无此参数
        ) as response:
            # response.raise_for_status()
            response_text = await response.text()
            end_time = time.time()
            logger.info(f"核心请求耗时：{end_time - start_time:.4f}s")
            if response.status == 200:
                try:
                    resp = await response.json() # 异步解析JSON（必须加await）
                except aiohttp.ContentTypeError:
                    raise ServiceError(
                        status_code=400,
                        detail=f"TEI_SERVICE响应非JSON格式：{response_text}"
                    )
            elif response.status == 424:
                # 后端错误, 如ACL流同步失败
                raise ServiceError(
                    status_code=424,
                    detail=f"TEI_SERVICE服务后端执行失败({response.status})：{response_text}"
                )
            elif response.status == 429:
                raise ServiceError(
                    status_code=429,
                    detail=f"TEI_SERVICE服务限流({response.status})：请降低并发")
            elif response.status >= 500:
                logger.error(f"TEI_SERVICE服务内部错误({response.status}), 响应内容：{response_text[:1000]}...")
                raise ServiceError(
                    status_code=response.status,
                    detail=f"TEI_SERVICE服务内部错误({response.status})：{response_text}"
                )
            else:
                raise ServiceError(
                    status_code=response.status,
                    detail=f"TEI_SERVICE服务返回错误：{response_text}"
                )
    except asyncio.TimeoutError:
        # 超时单独处理，不触发重试
        logger.error(f"TEI_SERVICE请求超时(超时时间：{timeout.total}s)：{model_info['url']}")
        raise ServiceError(
            status_code=408,
            detail=f"TEI_SERVICE请求超时(超时时间：{timeout.total}s)：{model_info['url']}"
        )
    except ServiceError:
        # 自定义异常直接抛出（不二次包装）
        raise
    except Exception as e:
        logger.error(f"TEI_SERVICE请求失败：{str(e)}, 堆栈信息：{traceback.format_exc()}")
        raise ServiceError(
            status_code=503,
            detail=f"TEI_SERVICE请求失败：{str(e)}"
        )

    # 结果后处理
    if model_info["task"] == "reranking":
        score_threshold = request.score_threshold if request.score_threshold is not None else 0.0
        # 空值校验
        if not isinstance(resp, list):
            raise ServiceError(
                status_code=400,
                detail=f"reranking响应格式错误，预期列表，实际：{type(resp)}"
            )
        resp = [r for r in resp if isinstance(r, dict) and r.get("score", 0) >= score_threshold]
        resp = resp[: request.top_n] if hasattr(request, "top_n") else resp
    elif model_info["task"] in ["embeddings", "sparse embeddings"]:
        # 空值校验
        if not isinstance(resp, list):
            raise ServiceError(
                status_code=400,
                detail=f"{model_info['task']}响应格式错误，预期列表，实际：{type(resp)}"
            )
    return resp

# 定义重试装饰器
def retry_decorator():
    def _before_sleep(retry_state):
        logger.warning(
            f"VLLM_SERVICE请求重试 {retry_state.attempt_number} 次，原因：{retry_state.outcome.exception()}"
        )

    return retry(
        stop=stop_after_attempt(2),  # 最多重试2次
        wait=wait_exponential(multiplier=1, min=2, max=10),  # 指数退避
        retry=(
            retry_if_exception_type((
                httpx.ConnectError,     # 通用连接错误（对应ClientConnectionError）
                httpx.ConnectTimeout,   # 连接超时（对应ClientConnectorError）
                httpx.ReadError,        # 服务端断开连接（核心解决10054问题）
                httpx.WriteError,       # 写入时连接断开
                asyncio.TimeoutError    # 连接超时（可重试）
            )) &
            retry_if_not_exception_type((
                httpx.HTTPStatusError,  # HTTP响应错误（4xx/5xx，对应ClientResponseError）
                httpx.ReadTimeout,      # 读取超时（非连接超时，对应ConnectionTimeoutError）
                ValueError,             # 参数异常（不可重试）
                ServiceError,           # 自定义业务异常（不可重试）
            ))
        ),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True
    )

async def _api_core_(model_info, payload, timeout, mode_prefix=""):
    client = None
    url = model_info["url"]
    try:
        # if use_isolated_session:
        #     client = await AsyncHTTPClientFactory.create_isolated_client()
        # else:
        client = await AsyncHTTPClientFactory.get_client(base_url=model_info["url"])
        start_time = time.time()
        response = await client.post(
            url=model_info["url"],
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=timeout,
            follow_redirects=False)
        end_time = time.time()
        logger.info(f"[{mode_prefix}]-[{url}]API请求完成, 状态码:{response.status_code} | 耗时:{end_time - start_time:.4f}s")
        if response.status_code != 200:
            response_text = response.text()
            if response.status_code == 424:
                # 后端错误, 如ACL流同步失败
                raise ServiceError(
                    status_code=424,
                    detail=f"[{mode_prefix}]-[{url}]后端执行失败: {response_text}")
            elif response.status_code == 429:
                raise ServiceError(
                    status_code=429,
                    detail=f"[{mode_prefix}]-[{url}]服务限流: {response_text}请降低并发")
            elif response.status_code >= 500:
                raise ServiceError(
                    status_code=response.status_code,
                    detail=f"[{mode_prefix}]-[{url}]服务内部错误: {response_text}")
            else:
                raise ServiceError(
                    status_code=response.status_code,
                    detail=f"[{mode_prefix}]-[{url}]服务返回错误: {response_text}")
        # else: # response.status_code == 200:
        try:
            start_time = time.time()
            resp = response.json()
            logger.info(f"response.json()耗时: {time.time() - start_time:.4f}s")
            return resp
        except Exception as e:
            raise ServiceError(
                status_code=400,
                detail=f"[{mode_prefix}]-[{url}]响应非JSON格式, 原始内容{response_text}, 错误类型: {str(e)}"
            )
    finally:
        pass
        # if client and not client.is_closed:
        #     try:
        #         await client.aclose()
        #         logger.debug(f"Session已关闭")
        #     except Exception as e:
        #         logger.warning(f"Session关闭失败: {str(e)}")

@retry_decorator()
async def vllm_api_service(
        model_info,
        request: Optional[httpx.Timeout] = None,
        timeout: Optional[httpx.Timeout] = None,
        client_pool: Optional[AsyncHTTPClientPool] = None
) -> Any:
    mode_prefix = "VLLM"
    url = model_info['url']
    try:
        if model_info["task"] == "reranking":
            payload = {"query": request.query,
                       "documents": request.documents,
                       "top_n": request.top_n} # "return_documents": false
        elif model_info["task"] == "embeddings":
            payload = {"input": request.input, "model": request.model,
                       "encoding_format": "float"}
        else:
            raise ValueError(f"不支持的任务类型: {model_info['task']}")
    except AttributeError as e:
        raise ValueError(f"请求参数缺失: {str(e)}")

    resp = []
    try:
        start_time = time.time()
        resp = await _api_core_(
            model_info=model_info, payload=payload,
            timeout=timeout, mode_prefix = mode_prefix)
        logger.info(F"API_CORE耗时:{time.time() - start_time:.4f}s")
    # except RetryError as e0:
    #     # 重试耗尽, 触发兜底（禁用连接复用）
    #     logger.error(f"[{mode_prefix}]-[{url}]重试失败, 触发兜底策略 | 原错误: {str(e0)}")
    #     try:
    #         resp = await _api_core_(
    #             model_info=model_info, payload=payload,
    #             timeout=timeout, mode_prefix = mode_prefix)
    #     except Exception as e1:
    #         logger.error(
    #             f"[{mode_prefix}]-[{url}]兜底请求失败 | 错误详情: {str(e1)} | 堆栈：{traceback.format_exc()[:500]}"
    #         )
    #         raise ServiceError(
    #             status_code=503,
    #             detail=f"[{mode_prefix}]-[{url}]兜底请求失败: {str(e1)}")
    except ServiceError:
        # 自定义异常直接抛出（不二次包装）
        raise
    except (asyncio.TimeoutError, httpx.ReadTimeout, httpx.ConnectTimeout, httpx.TimeoutException):
        # 超时单独处理，不触发重试
        logger.error(f"[{mode_prefix}]-[{url}]请求超时")
        raise ServiceError(
            status_code=408,
            detail=f"[{mode_prefix}]-[{url}]请求超时")

    except httpx.ConnectError as e:
        # 提取原始错误信息（关键：打印 10054 和错误描述）
        original_err = e.__cause__ or e
        error_info = (
            f"VLLM 连接被强制关闭："
            f"错误码={original_err.errno if hasattr(original_err, 'errno') else '未知'}, "
            f"描述={str(original_err)}, "
            f"目标地址={model_info['url']}"
        )
        # 打印完整栈信息 + 原始错误
        logger.error(f"{error_info}\n完整错误栈：{traceback.format_exc()}")

    except Exception as e:
        logger.error(f"[{mode_prefix}]-[{url}]请求失败: {str(e)}, 堆栈信息: {traceback.format_exc()}")
        raise ServiceError(
            status_code=503,
            detail=f"VLLM_SERVICE请求失败: {str(e)}"
        )

    if model_info["task"] == "reranking":
        score_threshold = request.score_threshold if request.score_threshold is not None else 0.0
        resp = [{"index": rerank["index"], "score": rerank["relevance_score"]}
                    for rerank in resp["results"]]
        resp = [r for r in resp if isinstance(r, dict) and r.get("score", 0) >= score_threshold]
        resp = resp[: request.top_n] if hasattr(request, "top_n") else resp
    elif model_info["task"] == "embeddings":
        # resp = [data["embedding"] for data in resp["data"]]
        data_list = resp["data"]
        resp = list(map(lambda x: x["embedding"], data_list))
    return resp


@retry(
    stop=stop_after_attempt(2),  # 最多重试2次
    wait=wait_exponential(multiplier=1, min=2, max=10),  # 指数退避
    retry=(
        retry_if_exception_type((
            aiohttp.ClientConnectionError,
            aiohttp.ClientConnectorError,
            aiohttp.ServerDisconnectedError,
        )) &
        retry_if_not_exception_type((
            asyncio.TimeoutError,
            aiohttp.ClientResponseError,
            Exception
        ))
    ),
    before_sleep=lambda retry_state: logger.warning(
        f"device_api_service请求重试 {retry_state.attempt_number} 次，原因：{retry_state.outcome.exception()}"
    ),
    reraise=True
)
async def device_api_service(service_info: dict, request: dict, model_type: str, timeout: int = 30):
    """
    异步调用其他容器的 CUDA/NPU 服务（rerank 或 embeddings）
    """
    # 调用其他容器的cuda服务
    payload = request

    endpoint_url=""
    if model_type == "reranking":
        endpoint_url = f"http://{service_info['host']}:{service_info['port']}/v1/rerank"
    if model_type in ["embeddings", "sparse embeddings"]:
        endpoint_url = f"http://{service_info['host']}:{service_info['port']}/v1/embeddings"
    try:
        logger.debug(f"异步调用其他容器: endpoint_url = {endpoint_url}")
        logger.debug(f"异步调用其他容器: payload = {payload}")
        client = await AsyncHTTPClient.create_session()
        async with client.post(
                url=endpoint_url,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=timeout
        ) as response:
            response_text = await response.text()
            if response.status == 200:
                try:
                    resp = await response.json()
                    if model_type in ["embeddings", "sparse embeddings"]:
                        return [data["embedding"] for data in resp["data"]]
                    elif model_type == "reranking":
                        return [{"index": rerank["index"], "score": rerank["relevance_score"]}
                                for rerank in resp["results"]]
                except aiohttp.ContentTypeError:
                    raise ServiceError(
                        status_code=400,
                        detail=f"DEVICE_SERVICE响应非JSON格式：{response_text}"
                    )
            elif response.status == 424:
                # 后端错误, 如ACL流同步失败
                raise ServiceError(
                    status_code=424,
                    detail=f"DEVICE_SERVICE服务后端执行失败：{response_text}"
                )
            elif response.status == 429:
                raise ServiceError(
                    status_code=429,
                    detail=f"DEVICE_SERVICE服务限流：请降低并发")
            elif response.status >= 500:
                raise ServiceError(
                    status_code=response.status,
                    detail=f"DEVICE_SERVICE服务内部错误：{response_text}"
                )
            else:
                raise ServiceError(
                    status_code=response.status,
                    detail=f"DEVICE_SERVICE服务返回错误：{response_text}"
                )
    except asyncio.TimeoutError:
        # 超时单独处理，不触发重试
        raise ServiceError(
            status_code=408,
            detail=f"DEVICE_SERVICE请求超时(超时时间：{timeout}s)：{endpoint_url}"
        )
    except aiohttp.ClientConnectionError as e:
        raise ServiceError(
            status_code=503,
            detail=f"DEVICE_SERVICE请求失败：{str(e)}"
        )
    except ServiceError:
        # 自定义异常直接抛出（不二次包装）
        raise
    except Exception as e:
        raise ServiceError(
            status_code=503,
            detail=f"DEVICE_SERVICE请求失败：{str(e)}"
        )