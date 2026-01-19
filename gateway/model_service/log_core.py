import logging
import logging.config
import logging.handlers
import queue
import threading
from pathlib import Path
import yaml

# 全局变量：日志队列和监听器（避免重复初始化）
_LOG_QUEUE = None
_LOG_LISTENER = None


def init_async_logging(config_path: Path):
    """初始化异步日志"""
    global _LOG_QUEUE, _LOG_LISTENER

    # 1. 加载原有日志配置
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 2. 创建无限容量的日志队列（或限制大小：queue.Queue(maxsize=10000)）
    _LOG_QUEUE = queue.Queue(-1)
    # 替换配置中的queue_handler的queue参数
    config["handlers"]["queue_handler"]["queue"] = _LOG_QUEUE

    # 3. 加载配置到logging
    logging.config.dictConfig(config)

    # 4. 创建QueueListener（消费队列，异步输出日志）
    # 获取原有handler（console/file_handler）
    console_handler = logging.getHandlerByName("console")
    file_handler = logging.getHandlerByName("file_handler")
    # 监听器：单独线程消费队列，将日志输出到原有handler
    _LOG_LISTENER = logging.handlers.QueueListener(
        _LOG_QUEUE,
        console_handler,
        file_handler,
        # 消费线程设为守护线程（程序退出时自动结束）
        respect_handler_level=True  # 尊重handler的级别过滤
    )

    # 5. 启动监听器线程
    _LOG_LISTENER.start()


def shutdown_async_logging():
    """程序退出时关闭日志监听器"""
    global _LOG_LISTENER
    if _LOG_LISTENER:
        _LOG_LISTENER.stop()


# ========== 程序退出时关闭（比如FastAPI的shutdown事件） ==========
# @app.on_event("shutdown")
# async def shutdown_event():
#     shutdown_async_logging()