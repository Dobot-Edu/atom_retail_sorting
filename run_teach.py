#!/usr/bin/env python3
"""Standalone teach GUI entry; --help/--check never create robot controllers."""
import argparse
import runpy
import sys
from retail_sorting.paths import bootstrap


def main(argv=None):
    parser = argparse.ArgumentParser(description='ATOM 商超分拣点动界面；默认空闲只读，点击后执行单次点动')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--calibration', action='store_true', help='普通左右臂标定点动（默认）')
    mode.add_argument('--manual', action='store_true', help='原完整操作模式，允许手指和目标直达；启动后持续发送保持目标')
    parser.add_argument('--reference', help='固定头部、腰部及升降的参考JSON')
    parser.add_argument('--command-cache', help='同一现场最后发送的上肢目标JSON')
    parser.add_argument('--check', action='store_true', help='仅离线检查点动模块与模型资源，不打开窗口或连接机器人')
    args = parser.parse_args(argv)
    if args.manual and (args.reference or args.command_cache):
        parser.error('--reference/--command-cache只用于标定点动模式')
    bootstrap()
    if args.check:
        from atom import robot_control_new as gui
        from atom.calibration_step import CalibrationStep, JointCalibrationStep
        from atom.sorting_motion import calibration_command_seed, solve_calibration_jog
        from atom.robot_model import URDF_MODEL_PATH, SRDF_MODEL_PATH, MESH_DIR
        from pathlib import Path
        for resource in (URDF_MODEL_PATH, SRDF_MODEL_PATH, MESH_DIR):
            if not Path(resource).exists():
                raise FileNotFoundError(resource)
        assert gui.SAVED_POINTS_FILE == str(gui.CONFIG / 'teach_points.json')
        assert gui.default_hand_values_left == gui.default_hand_values_right
        print('点动模块、双臂模型资源、默认手型和demo内路径检查通过；未创建控制器或窗口。')
        return 0
    forwarded = ['--manual'] if args.manual else ['--calibration']
    for flag, value in (('--reference', args.reference), ('--command-cache', args.command_cache)):
        if value:
            forwarded.extend([flag, value])
    previous = sys.argv
    try:
        sys.argv = ['run_teach.py'] + forwarded
        runpy.run_module('atom.robot_control_new', run_name='__main__')
    finally:
        sys.argv = previous
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
