import asyncio
from typing import Tuple, Dict, List, Optional, DefaultDict
from collections import defaultdict
import statistics

# 动态批次大小配置
INSTANCE_DYNAMIC_BATCH_CONFIG = {
    "reranking": {"min": 20, "max": 400}, # min 20 # 最大值应等于yml中配置参数
    "embeddings": {"min": 100, "max": 200}, # min 20
    "sparse embeddings": {"min": 20, "max": 32} # 5, 50
}

CURRENT_INSTANCE_BATCH = {}

# -------------------------- 动态状态感知核心模块 --------------------------
class BackendMonitor:
    """实时监控后台服务状态，动态调整转发策略
    说明：动态计算最优批次大小（适配元组类型service_key：(model_name, model_type)）
        - model_type: embed/rerank/sparse_embed（sparse_embed归为embed类）"""

    def __init__(self):
        # 后台服务响应耗时记录（滑动窗口：最近100次请求）
        self.response_times: DefaultDict[Tuple[str, str], List[float]] = defaultdict(list)
        # 后台服务并发数记录（每个服务当前处理的请求数）
        self.active_requests: DefaultDict[Tuple[str, str], int] = defaultdict(int)
        # 后台服务健康状态（是否可用）
        self.health_status: DefaultDict[Tuple[str, str], bool] = defaultdict(bool)
        # 锁：保证状态更新线程安全
        self.lock = asyncio.Lock()

    async def record_response_time(self, service_key: Tuple[str, str], cost: float):
        """记录后台服务响应耗时"""
        async with self.lock:
            # 滑动窗口：仅保留最近100次记录
            if len(self.response_times[service_key]) >= 100:
                self.response_times[service_key].pop(0)
            self.response_times[service_key].append(cost)

    async def inc_active_requests(self, service_key: Tuple[str, str]):
        """增加后台服务活跃请求数"""
        async with self.lock:
            self.active_requests[service_key] += 1

    async def dec_active_requests(self, service_key: Tuple[str, str]):
        """减少后台服务活跃请求数"""
        async with self.lock:
            if self.active_requests[service_key] > 0:
                self.active_requests[service_key] -= 1

    async def set_health_status(self, service_key: Tuple[str, str], is_healthy: bool):
        """更新后台服务健康状态"""
        async with self.lock:
            self.health_status[service_key] = is_healthy

    async def get_optimal_batch_size(self, service_key: Tuple[str, str]) -> int:
        """
        动态计算最优批次大小：
        - 响应快、负载低 → 增大批次（最大化利用算力）
        - 响应慢、负载高 → 减小批次（避免后台过载）
        """
        async with self.lock:
            config = INSTANCE_DYNAMIC_BATCH_CONFIG[service_key[1]]
            # 初始默认批次
            default_batch = CURRENT_INSTANCE_BATCH.get(service_key, None)
            if not default_batch:
                default_batch = config["min"] + int(0.3 * (config["max"] - config["min"]))

            # 无历史数据 → 返回默认值
            if not self.response_times.get(service_key, []):
                return default_batch

            # 计算平均响应耗时
            avg_cost = statistics.mean(self.response_times[service_key])
            # 当前活跃请求数
            active = self.active_requests.get(service_key, 0)

            # 动态调整规则（可根据实际后台能力微调）
            if avg_cost < 0.5 and active < 10:  # 响应快、负载低
                factor = 1.2
            elif avg_cost < 2 and active < 20:  # 响应正常、负载中等
                factor = 1.0
            elif avg_cost < 5:  # 响应偏慢、负载偏高
                factor = 0.8
            else:  # 响应极慢、负载高
                factor = 0.5

            _batch_ = default_batch * factor
            # 限制最大/最小值
            _batch_ = int(max(config["min"], min(int(_batch_), config["max"])))

            # 更新当前批次大小（记忆）
            CURRENT_INSTANCE_BATCH[service_key] = _batch_
            return _batch_

    async def get_max_concurrency(self, service_key: Tuple[str, str]) -> int:
        """
        动态计算最大并发数：
        - 健康、响应快 → 增大并发
        - 不健康、响应慢 → 减小并发
        """
        async with self.lock:
            if not self.health_status.get(service_key, True):
                return 1  # 服务不健康，仅允许1个并发

            avg_cost = statistics.mean(self.response_times[service_key]) if self.response_times[service_key] else 1.0
            # 响应越快，允许的并发数越高（线性调整）
            max_concur = int(40 / max(avg_cost, 0.1))  # 响应0.1秒 → 40并发；响应1秒 → 4并发
            return max(max_concur, 1)  # 至少1个并发


# 全局监控实例
backend_monitor = BackendMonitor()