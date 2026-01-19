"""
资源监控模块 - 监控文件描述符、连接数等系统资源
"""

import os
import psutil
import logging
from typing import Dict
from functools import wraps
import time

logger = logging.getLogger(__name__)


class ResourceMonitor:
    """资源监控器"""

    @staticmethod
    def get_current_usage() -> Dict:
        """
        获取当前进程的资源使用情况

        Returns:
            dict: 包含各种资源使用信息的字典
        """
        try:
            process = psutil.Process(os.getpid())

            # 获取打开的文件描述符数量
            try:
                num_fds = process.num_fds()  # Linux/macOS
            except AttributeError:
                # Windows 不支持 num_fds
                num_fds = len(process.open_files()) + len(process.connections())

            # 获取连接信息
            connections = process.connections()

            # 获取内存使用
            memory_info = process.memory_info()

            # 获取 CPU 使用
            cpu_percent = process.cpu_percent(interval=0.1)

            return {
                'file_descriptors': num_fds,
                'connections': {
                    'total': len(connections),
                    'established': len([c for c in connections if c.status == 'ESTABLISHED']),
                    'listen': len([c for c in connections if c.status == 'LISTEN']),
                    'close_wait': len([c for c in connections if c.status == 'CLOSE_WAIT']),
                    'time_wait': len([c for c in connections if c.status == 'TIME_WAIT']),
                },
                'memory_mb': memory_info.rss / 1024 / 1024,
                'cpu_percent': cpu_percent,
                'threads': process.num_threads(),
            }
        except Exception as e:
            logger.error(f"获取资源使用情况失败: {e}")
            return {}

    @staticmethod
    def log_resource_usage(prefix: str = ""):
        """
        记录当前资源使用情况到日志

        Args:
            prefix: 日志前缀
        """
        usage = ResourceMonitor.get_current_usage()
        if usage:
            logger.info(
                f"{prefix}资源使用情况: "
                f"FD={usage['file_descriptors']}, "
                f"连接={usage['connections']['total']} "
                f"(ESTABLISHED={usage['connections']['established']}, "
                f"CLOSE_WAIT={usage['connections']['close_wait']}), "
                f"内存={usage['memory_mb']:.1f}MB, "
                f"CPU={usage['cpu_percent']:.1f}%, "
                f"线程={usage['threads']}"
            )

    @staticmethod
    def check_limits() -> Dict[str, bool]:
        """
        检查是否接近资源限制

        Returns:
            dict: 各种资源是否接近限制的字典
        """
        usage = ResourceMonitor.get_current_usage()

        # 获取系统限制
        try:
            import resource
            soft_limit, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
        except Exception:
            # Windows 或其他不支持的系统
            soft_limit = 1024
            hard_limit = 4096

        warnings = {}

        # 检查文件描述符使用率
        fd_usage = usage.get('file_descriptors', 0)
        fd_usage_percent = (fd_usage / soft_limit) * 100 if soft_limit > 0 else 0
        warnings['fd_high'] = fd_usage_percent > 80

        # 检查 CLOSE_WAIT 连接数（可能表示连接泄漏）
        close_wait = usage.get('connections', {}).get('close_wait', 0)
        warnings['close_wait_high'] = close_wait > 50

        # 检查内存使用
        memory_mb = usage.get('memory_mb', 0)
        warnings['memory_high'] = memory_mb > 4000  # 超过 4GB <- 2GB

        if any(warnings.values()):
            logger.warning(
                f"⚠️  资源使用警告: "
                f"FD使用率={fd_usage_percent:.1f}% ({fd_usage}/{soft_limit}), "
                f"CLOSE_WAIT={close_wait}, "
                f"内存={memory_mb:.1f}MB"
            )

        return warnings


def monitor_resource(func):
    """
    装饰器：监控函数执行前后的资源使用情况

    Usage:
        @monitor_resource
        def some_function():
            pass
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        # 记录开始状态
        start_time = time.time()
        ResourceMonitor.log_resource_usage(f"[{func.__name__}] 开始 - ")

        try:
            # 执行函数
            result = func(*args, **kwargs)
            return result
        finally:
            # 记录结束状态
            elapsed = time.time() - start_time
            ResourceMonitor.log_resource_usage(f"[{func.__name__}] 结束 (耗时{elapsed:.2f}s) - ")

            # 检查是否接近资源限制
            ResourceMonitor.check_limits()

    return wrapper


# 定期监控任务（可选）
class PeriodicResourceMonitor:
    """定期资源监控器"""

    def __init__(self, interval: int = 60):
        """
        初始化定期监控器

        Args:
            interval: 监控间隔（秒）
        """
        self.interval = interval
        self._running = False
        self._thread = None

    def start(self):
        """启动监控"""
        if self._running:
            logger.warning("资源监控器已在运行")
            return

        import threading

        self._running = True
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        logger.info(f"✅ 资源监控器已启动（间隔: {self.interval}秒）")

    def stop(self):
        """停止监控"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        logger.info("资源监控器已停止")

    def _monitor_loop(self):
        """监控循环"""
        while self._running:
            try:
                ResourceMonitor.log_resource_usage("🔍 [定期监控] ")
                ResourceMonitor.check_limits()
            except Exception as e:
                logger.error(f"监控过程中出错: {e}")

            # 等待下一次监控
            time.sleep(self.interval)


# 全局监控器实例
_global_monitor = None


def start_global_monitor(interval: int = 60):
    """启动全局资源监控器"""
    global _global_monitor
    if _global_monitor is None:
        _global_monitor = PeriodicResourceMonitor(interval=interval)
        _global_monitor.start()


def stop_global_monitor():
    """停止全局资源监控器"""
    global _global_monitor
    if _global_monitor:
        _global_monitor.stop()
        _global_monitor = None
