# ========== 自定义异常类（携带错误码和详情） ==========
class ServiceError(Exception):
    """TEI服务异常，携带具体错误码和详情"""
    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)