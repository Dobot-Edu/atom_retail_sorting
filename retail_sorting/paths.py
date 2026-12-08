"""以demo目录定位所有资源，不依赖启动时的工作目录。"""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
ASSETS = ROOT / "assets"


def bootstrap():
    vendor = str(ROOT / "vendor")
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    os.environ["CYCLONEDDS_URI"] = os.environ.get(
        "DRINK_SORTING_DDS_URI", str(CONFIG / "cyclonedds.xml"))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "logs" / "yolo-settings"))


def read_json(name):
    import json
    return json.loads((CONFIG / name).read_text(encoding="utf-8"))
