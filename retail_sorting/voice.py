"""任务语音播报，默认复用原工程PlayAudio+UDP的WAV播放协议。

构造和导入不联网；prepare/announce才请求机器人语音服务。
"""
import json
import socket
import time
import wave
from .paths import ASSETS


class VoiceAnnouncements:
    def __init__(self, config):
        self.config = config
        self.ready = False

    def call(self, method, params, timeout=None):
        timeout = float(self.config["timeout_seconds"] if timeout is None else timeout)
        request = {"jsonrpc": "2.0", "method": method, "params": params, "id": 1}
        with socket.create_connection((self.config["host"], int(self.config["port"])), timeout=timeout) as connection:
            connection.sendall(json.dumps(request).encode("utf-8"))
            # TCP不保证一次recv拿到完整JSON；不要求服务器追加换行。
            payload = bytearray()
            deadline = time.monotonic() + timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("等待语音RPC回复超时")
                connection.settimeout(remaining)
                part = connection.recv(4096)
                if not part:
                    raise ConnectionError("语音RPC连接关闭，未收到完整回复")
                payload.extend(part)
                if len(payload) > 65536:
                    raise ValueError("语音RPC回复超过64KB")
                try:
                    response = json.loads(payload.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if not isinstance(response, dict) or response.get("id") != 1:
                    raise ValueError("语音RPC回复格式或请求ID不匹配")
                if response.get("error") is not None:
                    raise RuntimeError(f"语音RPC错误：{response['error']}")
                if "result" not in response:
                    raise ValueError("语音RPC回复缺少result")
                if response["result"] is False:
                    raise RuntimeError(f"语音RPC方法{method}返回失败")
                return response["result"]

    def prepare(self):
        self.ready = False
        if not self.config.get("enabled", True):
            print("[语音] 已禁用任务播报")
            return False
        try:
            mode = self.config.get("mode", "wav")
            if mode not in ("wav", "tts"):
                raise ValueError("语音mode必须为wav或tts")
            if mode == "tts" and self.config.get("enable_tts_service", True):
                self.call("Pc2SwitchTTS", {"switch": True},
                          timeout=self.config["startup_timeout_seconds"])
            if self.config.get("volume") is not None:
                volume = int(self.config["volume"])
                if not 0 <= volume <= 100:
                    raise ValueError("语音音量必须为0到100")
                self.call("SetVolume", {"volume": volume})
            self.ready = True
            return True
        except (OSError, ValueError, RuntimeError) as error:
            print(f"[语音] 初始化失败，本轮继续运行但不播报：{error}", flush=True)
            return False

    def play_wav(self, event):
        filename = self.config.get("audio_files", {}).get(event)
        if not filename:
            raise ValueError(f"缺少{event}的语音音频配置")
        directory = (ASSETS / "voice").resolve()
        path = (directory / filename).resolve()
        if directory not in path.parents:
            raise ValueError("音频文件必须位于assets/voice目录")
        with wave.open(str(path), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 24000):
                raise ValueError("原语音播放协议要求24kHz、单声道、16位PCM WAV")
            pcm = audio.readframes(audio.getnframes())
        self.call("PlayAudio", {})
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as stream:
            address = (self.config["host"], int(self.config["udp_port"]))
            stream.sendto(b"startloaddata", address)
            for offset in range(0, len(pcm), 1024):
                stream.sendto(pcm[offset:offset+1024], address)
                time.sleep(.001)
            stream.sendto(b"stoploaddata", address)
        deadline = time.monotonic() + float(self.config["playback_timeout_seconds"])
        busy_seen = False
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("等待语音播放完成超时")
            state = self.call("GetDevState", {}, timeout=min(remaining, float(self.config["timeout_seconds"])))
            if state == 4 and busy_seen:
                return
            if state != 4:
                busy_seen = True
            time.sleep(.1)

    def announce(self, event):
        if not self.ready:
            return False
        text = self.config.get("messages", {}).get(event)
        if not text:
            return False
        try:
            if self.config.get("mode", "wav") == "wav":
                self.play_wav(event)
                print(f"[语音] 播放状态已完成：{text}", flush=True)
            else:
                self.call("Pc2PlayTTS", {"text": text})
                print(f"[语音] 已提交TTS请求：{text}", flush=True)
            return True
        except (OSError, ValueError, RuntimeError, wave.Error, EOFError) as error:
            print(f"[语音] 播报失败（{event}），分拣继续：{error}", flush=True)
            return False
