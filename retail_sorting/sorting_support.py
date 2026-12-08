"""商超视觉通信与诊断；导入本模块不会连接或控制机器人。"""
import math
import os
from pathlib import Path
import socket
import sys
import threading
import time


class LineConnection:
    """TCP 按换行分帧，保留粘包数据并等待完整的半包。"""

    def __init__(self, sock):
        self.sock = sock
        self.buffer = bytearray()

    def send_line(self, message):
        if "\n" in message or "\r" in message:
            raise ValueError("消息不能包含换行")
        self.sock.sendall((message + "\n").encode("utf-8"))

    def recv_line(self, timeout=None):
        previous_timeout = self.sock.gettimeout()
        deadline = None if timeout is None else time.monotonic() + timeout
        try:
            while True:
                end = self.buffer.find(b"\n")
                if end >= 0:
                    if end > 4096:
                        raise ValueError("视觉消息过长")
                    line = bytes(self.buffer[:end])
                    del self.buffer[:end + 1]
                    return line.decode("utf-8").strip()
                if len(self.buffer) > 4096:
                    raise ValueError("视觉消息过长")
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise socket.timeout("等待视觉回复超时")
                self.sock.settimeout(remaining)
                data = self.sock.recv(1024)
                if not data:
                    raise ConnectionError("视觉连接已关闭，未收到完整消息")
                self.buffer.extend(data)
        finally:
            self.sock.settimeout(previous_timeout)

    def close(self):
        self.sock.close()


def parse_detection_command(message):
    command, separator, side_list = message.lower().partition(":")
    if command != "resultok":
        raise ValueError("不是饮料检测指令")
    sides = set(side_list.split(",")) if separator else {"left", "right"}
    if not sides or not sides <= {"left", "right"}:
        raise ValueError("检测指令的左右手参数无效")
    return sides


def parse_result(message):
    if message == "RESULT:NONE":
        return None
    parts = message.split(",")
    if len(parts) != 3 or parts[0] not in ("RESULT:left", "RESULT:right"):
        raise ValueError("无效视觉结果: " + message)
    x, y = map(float, parts[1:3])
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("视觉坐标必须是有限数值")
    return parts[0][7:], x, y


def rejection_reason(confidence, class_id, target_ids, center, zone,
                     enable_filter, requested_sides, threshold=0.7):
    if class_id not in target_ids:
        return "CLASS"
    if not math.isfinite(confidence) or confidence <= threshold:
        return "CONF"
    x, y = center
    if enable_filter and not (zone[0] <= x <= zone[2] and zone[1] <= y <= zone[3]):
        return "ROI"
    if ("right" if x > 300 else "left") not in requested_sides:
        return "SIDE_DONE"
    return None


class _Tee:
    def __init__(self, stream, log, lock):
        self.stream, self.log, self.lock = stream, log, lock

    def write(self, data):
        with self.lock:
            self.log.write(data)
            self.log.flush()
            return self.stream.write(data)

    def flush(self):
        with self.lock:
            self.log.flush()
            self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def start_session_log(role):
    directory = Path(__file__).resolve().parents[1] / "logs"
    directory.mkdir(exist_ok=True)
    path = directory / ("%s-%s-%s.log" % (role, time.strftime("%Y%m%d-%H%M%S"), os.getpid()))
    log = path.open("a", encoding="utf-8", buffering=1)
    lock = threading.Lock()
    sys.stdout = _Tee(sys.stdout, log, lock)
    sys.stderr = _Tee(sys.stderr, log, lock)
    print("运行日志:", path, "Python:", sys.executable, flush=True)
    return path
