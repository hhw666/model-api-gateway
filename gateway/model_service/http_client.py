import logging
import httpx
import asyncio
import socket
import itertools
from typing import Optional, Dict, Any
from datetime import datetime

logger = logging.getLogger(__name__)

def socket_factory(
    tcp_no_delay: bool = True,
    tcp_keepalive: bool = True
):
    """
    创建带Socket优化的httpx传输层
    """
    # 自定义Socket选项配置（httpx通过socket_options参数实现）
    socket_options = []
    # 禁用Nagle算法
    if tcp_no_delay:
        socket_options.append((socket.IPPROTO_TCP, socket.TCP_NODELAY, 1))

    # TCP保活机制
    if tcp_keepalive:
        socket_options.append((socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1))
        socket_options.append((socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 3))  # 3秒无数据开始保活
        socket_options.append((socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 3))  # 每3秒检测一次
        socket_options.append((socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3))  # 3次检测失败则关闭

    # 缓冲区配置
    socket_options.append((socket.SOL_SOCKET, socket.SO_RCVBUF, 1024 * 1024))  # 1MB接收缓冲区
    socket_options.append((socket.SOL_SOCKET, socket.SO_SNDBUF, 1024 * 1024))  # 1MB发送缓冲区
    socket_options.append((socket.SOL_SOCKET, socket.SO_REUSEADDR, 1))  # 端口复用

    return socket_options

# -------------------------- 异步客户端（复用连接池） --------------------------
class AsyncHTTPTransportManager:
    """全局复用连接池,Session按需创建"""
    _transports: Dict[str, Tuple[httpx.AsyncHTTPTransport]] = {}
    _transport: Optional[httpx.AsyncHTTPTransport] = None  # httpx传输层
    _transport_create_time: Optional[datetime] = None
    # 新增：锁保护，防止多协程并发创建实例
    _lock = asyncio.Lock()

    POOL_CONFIG = {
        "max_connections": 600,  # 100,  # 全局最大连接数（根据服务器性能调整）
        "max_keepalive_connections": 600,  # 50,  # 长连接池大小
        "keepalive_expiry": 60, # 30, # 自动清理4秒以上的空闲连接（<vLLM是60s>）

    }

    @classmethod
    async def get_transport(cls, use_uds: bool = False, uds_path: str = None) -> httpx.AsyncHTTPTransport:
        """
        获取传输层实例
        param use_uds: 是否使用UDS（同机部署时启用）
        :param uds_path: UDS文件路径（如 /tmp/vllm.sock）
        """
        async with cls._lock:
            if use_uds:
                if not uds_path:
                    raise ValueError("UDS模式必须指定uds_path")

            if cls._transport is None: # or cls._transport.closed:
                # 创建传输层
                cls._transport = httpx.AsyncHTTPTransport(
                    limits=httpx.Limits(**cls.POOL_CONFIG),
                    # Socket优化选项
                    socket_options=socket_factory(),
                    # DNS缓存（对齐原ttl_dns_cache）
                    # ttl_dns_cache=300,
                    # 双栈延迟（对齐原happy_eyeballs_delay）
                    # happy_eyeballs_delay=0.25,
                    # 自动清理关闭的连接（对齐原enable_cleanup_closed）
                    retries=0,  # 先禁用重试，（如需重试可设3）
                    uds=uds_path if use_uds else None
                )
                cls._transport_create_time = datetime.now()
            elif cls._transport_create_time is not None:
                # 每5分钟重建传输层（对齐原connector重建逻辑）
                if (datetime.now() - cls._transport_create_time).total_seconds() > 300:
                    await cls._safe_close()
                    cls._transport = httpx.AsyncHTTPTransport(
                        limits=httpx.Limits(**cls.POOL_CONFIG),
                        socket_options=socket_factory(),
                        retries=0,
                        uds=uds_path if use_uds else None
                    )
                    cls._transport_create_time = datetime.now()
            return cls._transport

    @classmethod
    async def _safe_close(cls):
        # 关闭传输层
        try:
            if cls._transport: # and not cls._transport.is_closed:
                await cls._transport.aclose()
                logger.info("httpx传输层（连接池）已关闭")
        except Exception as e:
            logger.warning(f"关闭httpx传输层失败：{str(e)}")
        finally:
            cls._transport = None
            cls._transport_create_time = None

    @classmethod
    async def close(cls):
        async with cls._lock:
            await cls._safe_close()


class AsyncHTTPClientFactory:
    _clients: Dict[str, httpx.AsyncClient] = {}
    _lock = asyncio.Lock()

    _DEFAULT_TIMEOUT = httpx.Timeout(
        connect=10, # 连接超时
        read=60,
        write=None, # 默认无限制
        pool=None, # 连接池等待超时，默认无限制
        # total=70 # 总超时 (vllm是 6 * 60 * 60)
    )

    @classmethod
    async def get_client(
            cls,
            timeout: Optional[httpx.Timeout] = None,
            base_url: str = "",
            use_uds: bool = False,
            uds_path: str = None
    ) -> httpx.AsyncClient:
        """创建共享连接池的httpx客户端"""
        key = f"uds:{uds_path}" if use_uds else f"http:{base_url}"
        if key in cls._clients and not cls._clients[key].is_closed:
            return cls._clients[key]
        if key not in cls._clients or cls._clients[key].is_closed:
            transport = await AsyncHTTPTransportManager.get_transport(use_uds=use_uds, uds_path=uds_path)

            # 创建ClientSession
            cls._clients[key] = httpx.AsyncClient(
                transport=transport,
                headers={"accept": "application/json",
                         "Content-Type": "application/json",
                         "Connection": "keep-alive",  # 告诉服务端保留长连接
                         },
                base_url=base_url,
                # limits=httpx.Limits(**AsyncHTTPTransportManager.POOL_CONFIG),
                # 默认超时（兜底）
                timeout=timeout or cls._DEFAULT_TIMEOUT,
                # 禁止自动重定向，减少连接跳转
                follow_redirects=False, # default
                default_encoding="utf-8" # default
            )
        return cls._clients[key]

    # @classmethod
    # async def create_isolated_client(cls, timeout=None, base_url: str = "") -> httpx.AsyncClient:
    #     """创建隔离Session（禁用连接复用，仅作为重试兜底）"""
    #     # 新建独立Connector，禁用连接复用
    #     limits = httpx.Limits(
    #         max_connections=1,
    #         max_keepalive_connections=0,
    #         keepalive_expiry=0)
    #     transport = httpx.AsyncHTTPTransport(
    #         limits=limits,
    #         socket_options=socket_factory(),
    #         retries=0,
    #     )
    #     client = httpx.AsyncClient(
    #         transport=transport,
    #         base_url=base_url,
    #         headers={"accept": "application/json",
    #                  "Content-Type": "application/json",
    #                  "Connection": "close"},
    #         # base_url=base_url,
    #         limits=limits,
    #         timeout=timeout or cls._DEFAULT_TIMEOUT,  # vllm为None
    #         follow_redirects=False,
    #         default_encoding="utf-8"
    #     )
    #     return client

    @classmethod
    async def close(
            cls,
            base_url: str = "",
            use_uds: bool = False,
            uds_path: str = None):
        key = f"uds:{uds_path}" if use_uds else f"http:{base_url}"
        if key in cls._clients and not cls._clients[key].is_closed:
            await client.aclose()
            del cls._clients[key]

    @classmethod
    async def close_all(cls):
        for client in cls._clients.values():
            if not client.is_closed:
                await client.aclose()
        cls._clients.clear()


class AsyncHTTPClientPool:
    """VLLM 多实例客户端池（企业级负载均衡）"""

    def __init__(self, instances: list[Dict[str, Any]]):
        """
        instances格式：
        [
            {"host": "127.0.0.1", "port": 8000, "use_uds": False, "uds_path": None},
            {"host": "localhost", "port": 8001, "use_uds": True, "uds_path": "/tmp/vllm.sock"}
        ]
        """
        self.instances = instances
        self.clients: List[Dict[str, Any]]  = []
        self.iterator = None
        self._lock = asyncio.Lock()
        self._initialized = False

    async def init(self):
        """初始化客户端池"""
        async with self._lock:
            if self._initialized:
                return
            # 1. 创建客户端池
            for i, instance in enumerate(self.instances):
                client = await  AsyncHTTPClientFactory.get_client(
                    base_url=f"http://{instance['host']}:{instance['port']}/v1" if not instance.get("use_uds") else None,
                    use_uds=instance.get("use_uds", False),
                    uds_path=instance.get("uds_path")
                )
                self.clients.append({
                    "client": client,
                    "host": instance["host"],
                    "port": instance["port"],
                    "id": i,
                    "use_uds": instance.get("use_uds", False),
                    "uds_path": instance.get("uds_path")
                })
            self.iterator = itertools.cycle(range(len(self.clients)))
            self._initialized = True

    async def get_client(self):
        """轮询获取客户端"""

        async with self._lock:
            if not self._initialized:
                await self.init()
            idx = next(self.iterator)
            return self.clients[idx]["client"]

    async def close(self):
        """关闭所有客户端"""
        async with self._lock:
            if not self._initialized:
                return
            for client_info in self.clients:
                if not client_info["client"].is_closed:
                    await client_info["client"].aclose()
            await AsyncHTTPTransportManager.close()