#!/usr/bin/env python3
"""查询RealSense设备名称与序列号；不启动视频流或导入机器人SDK。"""
import argparse
import importlib
import sys


def enumerate_cameras(rs):
    """返回连接设备的信息，不创建pipeline或修改设备配置。"""
    context = rs.context()
    cameras = []
    for device in context.query_devices():
        name = (device.get_info(rs.camera_info.name)
                if device.supports(rs.camera_info.name) else "Intel RealSense")
        serial = device.get_info(rs.camera_info.serial_number)
        cameras.append({"name": name, "serial_number": serial})
    return cameras


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        rs = importlib.import_module("pyrealsense2")
    except (ImportError, OSError) as error:
        print(f"无法加载RealSense依赖：{error}", file=sys.stderr)
        print(f"当前Python：{sys.executable}", file=sys.stderr)
        print("请先在工程目录执行 source ./activate.sh，再核对Atom环境及RealSense驱动。",
              file=sys.stderr)
        return 2
    try:
        cameras = enumerate_cameras(rs)
    except (RuntimeError, OSError) as error:
        print(f"查询RealSense设备失败：{error}", file=sys.stderr)
        print("请检查USB连接、设备权限及RealSense驱动。", file=sys.stderr)
        return 2
    if not cameras:
        print("未检测到Intel RealSense相机，请检查相机连接、USB线及驱动。")
        return 1
    for index, camera in enumerate(cameras, 1):
        print(f"相机 {index}")
        print(f"  名称：{camera['name']}")
        print(f"  序列号：{camera['serial_number']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
