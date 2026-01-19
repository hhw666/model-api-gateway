import os
os.environ["OPENBLAS_NUM_THREADS"] = "128"
import asyncio
from concurrent.futures import ThreadPoolExecutor

# 全局线程池（适配CPU密集型任务，避免阻塞事件循环）
# 线程数 = CPU核心数（CPU密集型最优），GPU任务可设为1
EXECUTOR = ThreadPoolExecutor(
    max_workers=os.cpu_count(),
    thread_name_prefix="backup_model_"
)

async def run_cpu_sync_in_executor(func, timeout=60, *args, **kwargs):
    """
    异步执行同步函数（核心工具）
    :param func: 同步函数（如reranker/embedder）
    :param args: 函数参数
    :param kwargs: 函数关键字参数
    :return: 函数执行结果
    """
    try:
        loop = asyncio.get_running_loop()
        # 将同步函数提交到线程池，不阻塞事件循环
        # 超时控制: 超过timeout秒强制终止
        return await asyncio.wait_for(
            loop.run_in_executor(
                EXECUTOR,
                lambda: func(*args, **kwargs)
            ),
            timeout=timeout)
    except asyncio.TimeoutError:
        raise TimeoutError(f"模型推理超时（{timeout}s），请减小批次")
    except Exception as e:
        raise e

def shutdown_cpu_executor():
    """关闭线程池（Gateway退出时调用）"""
    EXECUTOR.shutdown(wait=True)