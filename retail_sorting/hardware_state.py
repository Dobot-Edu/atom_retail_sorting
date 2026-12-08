"""机器人上肢反馈与报警检查；导入不会连接机器人。"""
import time


def ensure_upper_ready(upper):
    io = upper.robot
    if io.upper_msg is None or time.monotonic() - io.upper_state_received_at > .5:
        raise RuntimeError("上肢反馈缺失或过期，不发送运动命令")
    if upper.has_error() != 0:
        raise RuntimeError("上肢报警或未使能，停止；不自动清警、重新使能或归位")
    if io.upper_msg.fsm_id != 2 and not io.upper_msg.is_upper_control:
        raise RuntimeError("机器人不在SDK控制状态，停止；不自动切换状态")

