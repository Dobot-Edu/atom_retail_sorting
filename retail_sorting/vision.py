"""仅饮料检测：RealSense RGB、ROI预览及按行TCP协议。"""
import json
import socket
import threading
import time
import numpy as np
from .paths import ASSETS, CONFIG
from .sorting_coordinates import pixel_to_robot_xy
from .sorting_support import LineConnection, parse_detection_command, rejection_reason


def load_affine_matrices():
    import cv2
    matrices = {}
    for side, camera, robot in (
        ("left", "camPosLeft.txt", "robPosLeft.txt"),
        ("right", "camPosRigth.txt", "robPosRight.txt"),
    ):
        source = np.loadtxt(CONFIG / "calibration" / camera, dtype=np.float32)
        target = np.loadtxt(CONFIG / "calibration" / robot, dtype=np.float32)
        if source.ndim != 2 or source.shape[1] != 2 or source.shape != target.shape or len(source) < 3:
            raise ValueError(f"{side}二维标定点必须是等长的N×2数组，且至少3组")
        if not np.all(np.isfinite(source)) or not np.all(np.isfinite(target)):
            raise ValueError(f"{side}标定点包含非有限数值")
        matrix, _ = cv2.estimateAffine2D(source, target)
        if matrix is None:
            raise ValueError(f"{side}仿射矩阵估计失败")
        matrices[side] = matrix
    return matrices


class RequestBroker:
    """完成请求前先清理状态，避免客户端立即重发时覆盖新请求。"""
    def __init__(self):
        self.lock = threading.Lock()
        self.connection = None
        self.pending = None
        self.sequence = 0

    def attach(self, connection):
        with self.lock:
            self.connection = connection
            self.pending = None

    def request(self, connection, sides):
        with self.lock:
            if connection is not self.connection:
                return
            self.sequence += 1
            self.pending = (connection, set(sides), self.sequence)

    def snapshot(self):
        with self.lock:
            return self.pending

    def finish(self, request, result):
        with self.lock:
            if self.pending is not request or self.connection is not request[0]:
                return False
            self.pending = None
        try:
            request[0].send_line(result)
            return True
        except OSError:
            return False

    def detach(self, connection):
        with self.lock:
            if self.connection is connection:
                self.connection = None
                self.pending = None


class DrinkVision:
    WINDOW = "ATOM Retail Sorting - Beverage Detection"

    def __init__(self, runtime, grasp_config):
        self.runtime, self.grasp_config = runtime, grasp_config
        self.broker = RequestBroker()
        self.stop = threading.Event()
        self.server = None
        self.zone_config = json.loads((CONFIG / "detection_zones.json").read_text())
        self.initial_zone = list(self.zone_config["drink_zone"])
        self.selection_enabled = False
        self.selection_start = self.selection_end = None

    def serve(self):
        with self.server as server:
            print(f"饮料视觉监听 {server.getsockname()}", flush=True)
            while not self.stop.is_set():
                try:
                    raw, address = server.accept()
                except socket.timeout:
                    continue
                except OSError:
                    if self.stop.is_set():
                        break
                    raise
                connection = LineConnection(raw)
                self.broker.attach(connection)
                print("主控连接:", address)
                try:
                    while not self.stop.is_set():
                        try:
                            command = connection.recv_line(timeout=.5)
                        except socket.timeout:
                            continue
                        if command == "start":
                            connection.send_line("readyOK")
                        else:
                            try:
                                sides = parse_detection_command(command)
                            except ValueError:
                                connection.send_line("ERROR:unsupported drink command")
                            else:
                                self.broker.request(connection, sides)
                except (OSError, ValueError) as error:
                    print("视觉客户端断开:", error)
                finally:
                    self.broker.detach(connection)
                    connection.close()

    def detect(self, model, image, sides, requested=False):
        result = model.predict(source=image, save=False, verbose=False)[0]
        accepted, decisions = [], []
        target_ids = {i for i, name in model.names.items() if name in self.runtime["target_names"]}
        for box in result.boxes:
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            center = (int((xyxy[0] + xyxy[2]) / 2), int((xyxy[1] + xyxy[3]) / 2))
            cls_id, confidence = int(box.cls.item()), float(box.conf.item())
            reason = rejection_reason(confidence, cls_id, target_ids, center,
                self.zone_config["drink_zone"], self.zone_config["enable_filter"],
                sides, self.runtime["confidence"])
            if reason is None and (xyxy[2]-xyxy[0])/max(1,xyxy[3]-xyxy[1]) > self.runtime["upright_max_aspect"]:
                reason = "NOT_UPRIGHT"
            decisions.append((xyxy, result.names[cls_id], confidence, reason))
            if requested:
                print(f"[饮料候选] {result.names[cls_id]} center={center} confidence={confidence:.3f} {reason or 'ACCEPT'}")
            if reason is None:
                accepted.append(center)
        return accepted, decisions

    def reply(self, request, candidates, matrices):
        if not candidates:
            self.broker.finish(request, "RESULT:NONE")
            return "RESULT:NONE"
        center = candidates[0]
        side = "right" if center[0] > 300 else "left"
        raw, corrected = pixel_to_robot_xy(matrices[side], center, side, self.grasp_config)
        result = f"RESULT:{side},{corrected[0]:.2f},{corrected[1]:.2f}"
        print(f"[抓取坐标mm] side={side} pixel={center} affine={raw} target={corrected}")
        return result if self.broker.finish(request, result) else "NOT SENT"

    def mouse(self, event, x, y, flags, param):
        import cv2
        if not self.selection_enabled:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.selection_start = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.selection_start:
            self.selection_end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.selection_start:
            a, b = self.selection_start, (x, y)
            zone = [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]
            if zone[0] < zone[2] and zone[1] < zone[3]:
                self.zone_config["drink_zone"] = zone
                self.save_zone()
            self.selection_start = self.selection_end = None
            self.selection_enabled = False

    def save_zone(self):
        (CONFIG / "detection_zones.json").write_text(json.dumps(self.zone_config, indent=2) + "\n")
        print("饮料ROI:", self.zone_config["drink_zone"])

    def run(self):
        import cv2
        import pyrealsense2 as rs
        from ultralytics import YOLO
        matrices = load_affine_matrices()
        model = YOLO(str(ASSETS / "weights" / "retail_beverage.pt"))
        if not set(self.runtime["target_names"]) <= set(model.names.values()):
            raise ValueError("模型类别与config/demo.json不一致")
        pipeline, configuration = rs.pipeline(), rs.config()
        configuration.enable_device(self.runtime["camera_serial"])
        configuration.enable_stream(rs.stream.color, self.runtime["image_width"],
            self.runtime["image_height"], rs.format.bgr8, self.runtime["camera_fps"])
        started = False
        decisions, last_result, preview_time = [], "No drink request yet", 0.0
        thread = None
        try:
            pipeline.start(configuration)
            started = True
            # 实际监听socket在主线程绑定，端口冲突不会仅让后台线程退出。
            self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.server.bind((self.runtime["vision_host"], self.runtime["vision_port"]))
            self.server.listen(1)
            self.server.settimeout(.2)
            thread = threading.Thread(target=self.serve, daemon=True)
            thread.start()
            cv2.namedWindow(self.WINDOW)
            cv2.setMouseCallback(self.WINDOW, self.mouse)
            while not self.stop.is_set():
                frame = pipeline.wait_for_frames().get_color_frame()
                if not frame:
                    continue
                image = np.asanyarray(frame.get_data())
                request = self.broker.snapshot()
                if request is not None or time.monotonic() - preview_time >= self.runtime["preview_interval_seconds"]:
                    sides = {"left", "right"} if request is None else request[1]
                    candidates, decisions = self.detect(model, image, sides, requested=request is not None)
                    preview_time = time.monotonic()
                    if request is not None:
                        last_result = self.reply(request, candidates, matrices)
                display = image.copy()
                # 与目标分配规则一致：中心X<=300归左手，X>300归右手。
                cv2.line(display, (300, 0), (300, display.shape[0] - 1), (160, 160, 160), 1)
                if time.monotonic() - preview_time < .5:
                    for box, name, confidence, reason in decisions:
                        color = (0, 165, 255) if reason else (0, 255, 0)
                        cv2.rectangle(display, tuple(box[:2]), tuple(box[2:]), color, 2)
                        score = f" {confidence:.2f}"
                        cv2.putText(display, f"{name}{score} {reason or 'ACCEPT'}",
                            (int(box[0]), max(15, int(box[1]) - 5)), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
                if self.selection_enabled:
                    x1, y1, x2, y2 = self.zone_config["drink_zone"]
                    cv2.rectangle(display, (x1, y1), (x2, y2), (255, 255, 0), 1)
                if self.selection_start and self.selection_end:
                    cv2.rectangle(display, self.selection_start, self.selection_end, (0, 0, 255), 1)
                cv2.putText(display, last_result, (10, display.shape[0] - 35), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 255), 1)
                cv2.putText(display, "q: quit | l: select drink ROI | r: reset ROI", (10, display.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, .4, (220, 220, 220), 1)
                cv2.imshow(self.WINDOW, display)
                key = cv2.waitKey(1) & 0xff
                if key == ord("q"):
                    break
                if key == ord("l"):
                    self.selection_enabled = True
                if key == ord("r"):
                    self.zone_config["drink_zone"] = list(self.initial_zone)
                    self.save_zone()
        finally:
            self.stop.set()
            if self.server is not None:
                self.server.close()
            connection = self.broker.connection
            if connection is not None:
                connection.close()
            if thread is not None:
                thread.join(timeout=1)
            if started:
                pipeline.stop()
            cv2.destroyAllWindows()
