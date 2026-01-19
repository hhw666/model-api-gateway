# local model, llama_index
import os
os.environ["OPENBLAS_NUM_THREADS"] = "128"
from typing import Callable, Any
import threading
import torch
import asyncio


# 昇腾NPU适配：导入必要库（根据你的框架选择）
try:
    # 昇腾Pytorch适配（优先推荐，兼容HuggingFace）
    import torch_npu  # 导入昇腾Pytorch扩展
    torch.npu.is_available()  # 验证NPU可用性
    ASCEND_NPU_AVAILABLE = True
except (ImportError, AttributeError):
    try:
        # MindSpore适配（原生昇腾支持）
        import mindspore as ms
        ms.context.set_context(device_target="Ascend", device_id=0)
        ASCEND_NPU_AVAILABLE = True
    except (ImportError, Exception):
        ASCEND_NPU_AVAILABLE = False

# ========== 昇腾NPU设备工具函数 ==========
def get_ascend_device(device_id: int = 0) -> str:
    """获取昇腾NPU设备标识（适配Pytorch/MindSpore）"""
    if not ASCEND_NPU_AVAILABLE:
        return "cpu"
    # 昇腾Pytorch设备标识：npu:{device_id}
    # MindSpore无需显式传递设备标识（已通过context配置）
    return f"npu:{device_id}"

def set_ascend_optimization():
    """昇腾NPU推理优化配置"""
    if not ASCEND_NPU_AVAILABLE:
        return
    # 昇腾Pytorch优化
    if "torch_npu" in globals():
        # 启用半精度推理（提升性能）
        torch.npu.set_float32_matmul_precision("high")
        # 启用内存优化
        torch.npu.empty_cache()
    # MindSpore优化
    if "ms" in globals():
        ms.context.set_context(mode=ms.context.PYNATIVE_MODE)  # 动态图模式（兼容HuggingFace风格）
        ms.context.set_context(max_call_depth=10000)

# 初始化昇腾优化
set_ascend_optimization()


def get_device(device):
    # 设备适配：自动转换为昇腾NPU标识
    if isinstance(device, int):
        device = get_ascend_device(device)
    elif device.lower().startswith("ascend") or device.lower().startswith("npu"):
        device = get_ascend_device(int(device.split(":")[-1]) if ":" in device else 0)
    return device

# NPU推理并发控制（关键：单个NPU限制并发数，避免资源竞争）
NPU_SEMAPHORE = asyncio.Semaphore(1)  # 仅允许1个任务同时使用NPU（可根据NPU数量调整）
NPU_LOCK = threading.Lock()  # 同步锁，保护NPU资源访问


async def run_npu_sync_in_executor(
    func: Callable,
    *args,
    timeout: int = 60,
    **kwargs
) -> Any:
    """
    昇腾NPU环境下异步执行同步推理函数（替代CPU线程池方案）
    :param func: NPU同步推理函数（如_reranker_/embedder）
    :param args: 函数位置参数
    :param kwargs: 函数关键字参数
    :param timeout: 超时时间（秒）
    :return: 函数执行结果
    """
    try:
        # 1. NPU资源抢占（确保单个NPU串行执行，避免竞争）
        async with NPU_SEMAPHORE:
            # 2. 使用asyncio.to_thread（轻量线程，替代固定线程池，减少资源开销）
            # # 无需自定义线程池，Python默认线程池更适配NPU场景
            return await asyncio.wait_for(
                asyncio.to_thread(_npu_safe_wrapper, func, *args, **kwargs),
                timeout=timeout
            )
            # return await asyncio.wait_for(
            #     func(*args, **kwargs),
            #     timeout=timeout
            # )
    except asyncio.TimeoutError:
        raise TimeoutError(f"NPU模型推理超时（{timeout}s），请减小批次或优化模型")
    except Exception as e:
        raise e

def _npu_safe_wrapper(func: Callable, *args, **kwargs) -> Any:
    """
    NPU安全包装器：保护NPU资源访问，避免多线程冲突
    """
    with NPU_LOCK:
        try:
            # 执行NPU同步推理函数
            result = func(*args, **kwargs)
            # NPU资源清理（释放显存）
            if "torch_npu" in globals():
                torch.npu.empty_cache()
            elif "ms" in globals():
                ms.common.api.empty_cache()
            return result
        except Exception as e:
            # 异常时强制清理NPU资源
            if "torch_npu" in globals():
                torch.npu.empty_cache()
            elif "ms" in globals():
                ms.common.api.empty_cache()
            raise e

def shutdown_npu_executor():
    """NPU无需关闭线程池（使用asyncio默认线程池）"""
    # NPU资源最终清理
    if ASCEND_NPU_AVAILABLE:
        if "torch_npu" in globals():
            torch.npu.empty_cache()
            print("NPU显存已清理（Pytorch）")
        elif "ms" in globals():
            ms.common.api.empty_cache()
            print("NPU显存已清理（MindSpore）")
