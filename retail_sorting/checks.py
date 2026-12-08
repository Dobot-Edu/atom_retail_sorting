"""离线自检：不创建DDS参与者，不打开相机，不发送运动指令。"""
from pathlib import Path
import importlib
import json
import xml.etree.ElementTree as ET
from .paths import ASSETS, CONFIG, ROOT, read_json


def check_environment(load_models=True):
    required = [CONFIG / "demo.json", CONFIG / "motion.json", CONFIG / "voice.json", CONFIG / "cyclonedds.xml",
        CONFIG / "sorting_grasp_config.json", CONFIG / "detection_zones.json",
        ASSETS / "weights/retail_beverage.pt", ASSETS / "robot/atom/urdf/atom.urdf",
        ASSETS / "robot/atom/urdf/dobot.srdf"]
    required += [CONFIG / "calibration" / name for name in
        ("camPosLeft.txt", "camPosRigth.txt", "robPosLeft.txt", "robPosRight.txt")]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    from .sorting_coordinates import load_grasp_config
    from .vision import load_affine_matrices
    grasp = load_grasp_config()
    runtime = read_json("demo.json")
    motion = read_json("motion.json")
    voice = read_json("voice.json")
    if (not isinstance(voice["enabled"], bool) or not isinstance(voice["host"], str)
            or not 1 <= int(voice["port"]) <= 65535
            or float(voice["timeout_seconds"]) <= 0 or float(voice["startup_timeout_seconds"]) <= 0):
        raise ValueError("voice.json的开关、地址、端口或超时无效")
    if voice.get("mode", "wav") not in ("wav", "tts"):
        raise ValueError("语音mode必须为wav或tts")
    if voice.get("mode", "wav") == "wav":
        import wave
        if not 1 <= int(voice["udp_port"]) <= 65535 or float(voice["playback_timeout_seconds"]) <= 0:
            raise ValueError("语音UDP端口或播放超时无效")
        directory = (ASSETS / "voice").resolve()
        for event in ("initialized", "started", "completed"):
            path = (directory / voice["audio_files"][event]).resolve()
            if directory not in path.parents:
                raise ValueError("语音音频必须位于assets/voice")
            with wave.open(str(path), "rb") as audio:
                if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 24000):
                    raise ValueError(f"{event}语音WAV格式不符合原播放协议")
    ET.parse(CONFIG / "cyclonedds.xml")
    matrices = load_affine_matrices()
    origins = {}
    for name in ("atom.atom_api", "atom.robot_model", "atom.robot_upper_control", "ultralytics"):
        module = importlib.import_module(name)
        origin = Path(module.__file__).resolve()
        if ROOT not in origin.parents:
            raise RuntimeError(f"{name}意外引用demo外部代码：{origin}")
        origins[name] = str(origin.relative_to(ROOT))
    for name in ("pyrealsense2", "cyclonedds", "cv2", "torch", "ruckig", "scipy", "spatialmath"):
        importlib.import_module(name)
    report = dict(root=str(ROOT), imports=origins, calibration_sides=list(matrices),
        grasp_config=grasp, runtime=runtime, motion=motion, voice=voice, models_loaded=False)
    if load_models:
        from atom.robot_model import Arm_IK
        from ultralytics import YOLO
        robot = Arm_IK()
        detector = YOLO(str(ASSETS / "weights/retail_beverage.pt"))
        if not set(runtime["target_names"]) <= set(detector.names.values()):
            raise ValueError("YOLO权重中缺少饮料类别")
        report.update(models_loaded=True, robot_joint_count=robot.reduced_robot.model.nq,
                      detector_names=detector.names)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("离线检查通过；尚未连接机器人或相机。")
    return report
