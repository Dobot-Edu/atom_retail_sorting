"""命令行入口，先解析参数，--help/--check不会创建硬件连接。"""
import argparse
import sys
from types import SimpleNamespace
from .paths import bootstrap, read_json


def build_hardware(motion):
    import numpy as np
    from spatialmath import SE3, SO3
    from atom.atom_api import Atom
    from atom.robot_model import Arm_IK
    from atom.robot_upper_control import UpperControl
    model = Arm_IK()
    upper = UpperControl()
    right_tool = SE3(motion.tool_right_xyz_m)
    right_tool.A[:3, :3] = SO3.RPY(*motion.tool_right_rpy_deg, unit="deg").R
    atom = Atom(robot=model, real_robot=upper, tcp_vel=motion.tcp_vel, tcp_acc=motion.tcp_acc,
        joint_vel=motion.joint_vel, joint_acc=motion.joint_acc, cycle=motion.CYCLE,
        simulate=False, isdrag=False, isVisual=False, tool_left=SE3(), tool_right=right_tool,
        real_robot_q_left_dir=[1]*7, real_robot_q_right_dir=[1]*7,
        real_robot_q_left_offset=np.zeros(7), real_robot_q_right_offset=np.zeros(7), viz=None)
    atom.sync_allJoint()
    # 复用该上肢接口已建立的AMR实例，避免额外创建重复DDS控制器。
    return atom, upper, upper.robot.amr_sdk


def control_main(argv=None):
    parser = argparse.ArgumentParser(description="ATOM 商超分拣演示系统；默认完整运行一轮")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="运行一轮（默认）")
    mode.add_argument("--repeat", action="store_true", help="连续执行，直到失败或Ctrl+C")
    parser.add_argument("--check", action="store_true", help="仅离线检查依赖、标定、机器人模型和检测权重")
    parser.add_argument("--no-voice", action="store_true", help="本次运行关闭任务语音播报")
    args = parser.parse_args(argv)
    bootstrap()
    if args.check:
        from .checks import check_environment
        check_environment()
        return 0
    from .sorting_support import start_session_log
    from .sorting_coordinates import load_grasp_config
    from .protocol import VisionClient
    from .workflow import SortingDemo
    from .voice import VoiceAnnouncements
    start_session_log("control")
    runtime = read_json("demo.json")
    motion = SimpleNamespace(**read_json("motion.json"))
    vision = VisionClient(runtime["vision_host"], runtime["vision_port"])
    voice_config = read_json("voice.json")
    if args.no_voice:
        voice_config["enabled"] = False
    voice = VoiceAnnouncements(voice_config)
    try:
        # 视觉握手失败时不初始化机器人控制器。
        vision.connect()
        atom, upper, amr = build_hardware(motion)
        from .hardware_state import ensure_upper_ready
        ensure_upper_ready(upper)
        demo = SortingDemo(atom, upper, amr, vision, motion, load_grasp_config(), runtime)
        voice.prepare()
        if demo.initialize() is not True:
            print("初始化失败，停止任务")
            return 1
        voice.announce("initialized")
        while True:
            voice.announce("started")
            if demo.run_cycle() is not True:
                print("饮料分拣失败，退出；未自动松手或执行额外归位")
                return 1
            voice.announce("completed")
            print("单轮饮料分拣动作序列完成，物品拿稳及放置情况以现场观察为准")
            if not args.repeat:
                return 0
    except KeyboardInterrupt:
        print("收到中断，退出分拣程序")
        return 130
    except Exception as error:
        print(f"分拣程序失败：{error}", file=sys.stderr)
        return 1
    finally:
        vision.close()


def vision_main(argv=None):
    parser = argparse.ArgumentParser(description="饮料视觉：RealSense RGB、饮料ROI、左右手目标坐标")
    parser.add_argument("--check", action="store_true", help="只做离线自检，不打开相机或TCP服务")
    args = parser.parse_args(argv)
    bootstrap()
    if args.check:
        from .checks import check_environment
        check_environment()
        return 0
    from .sorting_support import start_session_log
    from .sorting_coordinates import load_grasp_config
    from .vision import DrinkVision
    start_session_log("vision")
    try:
        runtime = read_json("demo.json")
        DrinkVision(runtime, load_grasp_config()).run()
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f"饮料视觉失败：{error}", file=sys.stderr)
        return 1
