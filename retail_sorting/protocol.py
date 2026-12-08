"""饮料视觉客户端。构造函数不连接，connect()才建立本地TCP连接。"""
import socket
from .sorting_support import LineConnection, parse_result


class VisionClient:
    def __init__(self, host, port):
        self.host, self.port = host, port
        self.connection = None

    def connect(self):
        self.connection = LineConnection(socket.create_connection((self.host, self.port), timeout=5))
        try:
            self.connection.send_line("start")
            if self.connection.recv_line(timeout=30) != "readyOK":
                raise ConnectionError("饮料视觉服务未返回readyOK")
        except Exception:
            self.close()
            raise

    def send(self, message):
        try:
            self.connection.send_line(message)
            print("发送视觉请求:", message)
            return True
        except (OSError, AttributeError) as error:
            print("视觉发送失败:", error)
            return False

    def receive(self):
        try:
            result = self.connection.recv_line(timeout=30)
            print("视觉返回:", result)
            return result
        except (OSError, AttributeError) as error:
            print("视觉接收失败:", error)
            return None

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
