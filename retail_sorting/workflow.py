"""单轮流程：待机初始化→取料→放料→返回待机。导入不连接硬件。"""
import time
import numpy as np
from spatialmath import SO3
from colorama import Fore
from atom.atom_api import Arm_type_strucrt
from atom.sorting_motion import raise_placement_targets, plan_placement_retreat
from .grasp import GraspActions
from .sorting_support import parse_result


class SortingDemo(GraspActions):
    def __init__(self, atom, upper, amr, vision, motion, grasp_config, runtime):
        self.atom, self.upper, self.amr, self.vision = atom, upper, amr, vision
        self.motion, self.grasp_config, self.runtime = motion, grasp_config, runtime
        self.stop_requested = False

    def home_arms(self):
        left = [{"targrt": [0,.17,0,1.48,0,0,0], "vel": self.motion.joint_vel,
                 "acc": self.motion.joint_acc, "CP": 0.0}]
        right = [{"targrt": [0,-.17,0,1.48,0,0,0], "vel": self.motion.joint_vel,
                  "acc": self.motion.joint_acc, "CP": 0.0}]
        return self.atom.TwoArm_movJ_CP(left, right, sacle=1)

    def initialize(self):
        self.atom.torsor_control(np.deg2rad(0))
        if self.amr.amr_move(tag_id=self.runtime["home_station"],
                             theta=self.runtime["startup_heading_deg"]) is not True:
            return False
        self.atom.head_control(np.deg2rad([0,5]), duration=1.0)
        self.upper.dynamic_lift_approach(np.array(self.motion.lift_ready_rad))
        return self.home_arms()

    def run_cycle(self):
        self.atom.sync_allJoint()
        if self.prepare_grasp() is not True:
            return False
        pick, place = self.runtime["pick_station"], self.runtime["place_station"]
        if not self.pick(pick) or not self.place(pick, place):
            return False
        self.atom.head_control(np.deg2rad([0,10]), duration=1.0)
        if self.amr.amr_move(tag_id=self.runtime["home_station"],
                             theta=self.runtime["return_heading_deg"]) is not True:
            return False
        if self.home_arms() is not True:
            return False
        self.atom.head_control(np.deg2rad([0,10]), duration=.5)
        time.sleep(.5)
        return True

    def pick(self, pick_station):
        """执行取料和放料任务"""
        print(f"*********开始{pick_station}->{self.runtime['place_station']}任务**********")

        print(f"移动到{pick_station}站点取料...")
        if self.amr.amr_move(tag_id=pick_station, theta=self.runtime["pick_heading_deg"]) is not True:
            print(Fore.RED + f"导航到取料点 {pick_station} 失败，停止抓取流程")
            return False
        self.atom.head_control(np.deg2rad([0,30]), duration=0.5)
        time.sleep(0.5)

        state = {
            "flag_right_vision_motionDone": False,
            "flag_left_vision_motionDone": False,
            "right_item_grabbed": False,  # 标记右手物品是否已抓取
            "left_item_grabbed": False,   # 标记左手物品是否已抓取
            "need_photo": True,           # 新增：是否需要拍照
        }

        left_target = np.zeros(6)
        right_target = np.zeros(6)

        vision_deadline = time.monotonic() + self.runtime["vision_timeout_seconds"]
        while(not self.stop_requested):
            if state["flag_right_vision_motionDone"] and state["flag_left_vision_motionDone"]:
                print(Fore.BLUE + f"双臂抓取动作已完成，开始前往{self.runtime['place_station']}站点；物品拿稳情况需现场确认")
                break

            else:
                if state["need_photo"]:
                    if time.monotonic() >= vision_deadline:
                        print(Fore.RED + "60秒内未获得待抓侧目标；检查类别、置信度和ROI，停止任务")
                        return False
                    pending_sides = [side for side in ("left", "right")
                                     if not state[f"{side}_item_grabbed"]]
                    if not self.vision.send( "resultOK:" + ",".join(pending_sides)):
                        print(Fore.RED + "发送失败，TCP连接可能已断开")
                        return False

                    data = self.vision.receive()
                    if not data:
                        print(Fore.RED + "接收失败，TCP连接可能已断开")
                        return False

                    try:
                        target = parse_result(data)
                    except ValueError as e:
                        print(Fore.RED + str(e))
                        return False
                    result = data.split(",")
                    state["need_photo"] = False  # 拍照完成，等待抓取完成
                    if target is None:
                        print(Fore.YELLOW + f"跳过无目标结果: {result[0] if result else data}")
                        state["need_photo"] = True
                        time.sleep(0.2)
                        continue
                    if target[0] not in pending_sides:
                        print(Fore.YELLOW + f"视觉返回已完成侧 {target[0]}，重新请求待抓侧")
                        state["need_photo"] = True
                        time.sleep(0.2)
                        continue
                    print(result[0])
                    print(result[1])
                    print(result[2])
                else:
                    time.sleep(0.1)
                    continue

                if ("RESULT:left" in result[0]) and not state["left_item_grabbed"]:
                    if not self.grasp_left(result, left_target, state):
                        return False
                    state["left_item_grabbed"] = True  # 标记左手物品已抓取
                    vision_deadline = time.monotonic() + self.runtime["vision_timeout_seconds"]
                    state["need_photo"] = True  # 抓取完成，需要下一次拍照

                elif ("RESULT:right" in result[0]) and not state["right_item_grabbed"]:
                    if not self.grasp_right(result, right_target, state):
                        return False
                    state["right_item_grabbed"] = True  # 标记右手物品已抓取
                    vision_deadline = time.monotonic() + self.runtime["vision_timeout_seconds"]
                    state["need_photo"] = True  # 抓取完成，需要下一次拍照

                else:
                    print(Fore.YELLOW + f"跳过已抓取的物品类型: {result[0]}")
                    state["need_photo"] = True  # 需要重新拍照
                    continue

        if self.stop_requested:
            return False
        return True

    def place(self, pick_station, place_station):
        if self.amr.amr_move(tag_id=place_station, theta=self.runtime["place_heading_deg"]) is not True:
            print(Fore.RED + f"导航到放料点 {place_station} 失败，停止放料")
            return False
        print(f"*********底盘已到达{place_station}站点**********")

        print("开始放置两个物品")
        plan_info = {
            "targrt": np.deg2rad([-27.6291,2.684,2.0434,66.0097,-2.26,-37.0303,-4.5368]),
            "vel": self.motion.joint_vel,
            "acc": self.motion.joint_acc,
            "CP": 0 * 0.01,
        }
        planning_traj_left = [plan_info]

        plan_info = {
            "targrt": np.deg2rad([-17.4366,-3.2725,1.3955,46.898,-2.2814,-28.5091,0.4423]),
            "vel": self.motion.joint_vel,
            "acc": self.motion.joint_acc,
            "CP": 0 * 0.01,
        }
        planning_traj_right = [plan_info]

        try:
            raised_left, raised_right, diagnostics = raise_placement_targets(
                self.atom.robot.reduced_robot.model,
                planning_traj_left[0]["targrt"], planning_traj_right[0]["targrt"],
                self.motion.PLACE_HEIGHT_OFFSET_M,
                left_rotation=SO3.RPY(*self.motion.LEFT_GRASP_RPY_DEG, unit='deg').R,
            )
            approach_points = plan_placement_retreat(
                self.atom.robot.reduced_robot.model, raised_left, raised_right,
                self.motion.PLACE_APPROACH_HEIGHT_M,
            )
            descent_points = list(reversed([(raised_left,raised_right)] + approach_points[:-1]))
            retreat_points = plan_placement_retreat(
                self.atom.robot.reduced_robot.model, raised_left, raised_right,
                self.motion.PLACE_RETREAT_HEIGHT_M,
            )
        except ValueError as e:
            print(Fore.RED + f"放料高度规划失败，停止放料: {e}")
            return False
        planning_traj_left[0]["targrt"] = approach_points[-1][0]
        planning_traj_right[0]["targrt"] = approach_points[-1][1]
        print(f"放料末端抬高{self.motion.PLACE_HEIGHT_OFFSET_M*1000:.0f}mm，离线几何校验: {diagnostics}")
        if self.atom.TwoArm_movJ_CP(planning_traj_left, planning_traj_right, sacle=self.motion.PLACE_SPEED_SCALE) is not True:
            print(Fore.RED + "放料运动失败，不松手")
            return False
        print(f'已到放料点上方，保持XY和朝向竖直下放{self.motion.PLACE_APPROACH_HEIGHT_M*1000:.0f}mm')
        if self.atom.TwoArm_vertical_path(descent_points, self.motion.PLACE_APPROACH_HEIGHT_M, self.motion.GRASP_SPEED_SCALE) is not True:
            print(Fore.RED + '竖直下放失败，不松手')
            return False
        print(planning_traj_left)
        print(planning_traj_right)
        print(f"放料到位，停稳{self.motion.PLACE_SETTLE_SECONDS:.1f}秒后松手；瓶底支撑情况需现场确认")
        time.sleep(self.motion.PLACE_SETTLE_SECONDS)
        if self.atom.hand_control(hand_angle_target=[1000, 1000, 1000, 1000, 1000, 500], arm_type=Arm_type_strucrt.left_arm) is not True:
            return False
        if self.atom.hand_control(hand_angle_target=[1000, 1000, 1000, 1000, 1000, 500], arm_type=Arm_type_strucrt.right_arm) is not True:
            return False
        time.sleep(0.5)

        print(f"松手指令已完成，双臂先向上离台{self.motion.PLACE_RETREAT_HEIGHT_M*1000:.0f}mm，再收回")
        if self.atom.TwoArm_vertical_path(retreat_points, self.motion.PLACE_RETREAT_HEIGHT_M, self.motion.GRASP_SPEED_SCALE) is not True:
            print(Fore.RED + "离台抬升失败，停止收臂")
            return False
        print("双臂离台抬升轨迹执行完成，开始收臂")

        plan_info = {
            "targrt": np.deg2rad([41.1462,3.3036,11.9829,-35.2149,-10.0145,-11.5680,1.5517]),
            "vel": self.motion.joint_vel,
            "acc": self.motion.joint_acc,
            "CP": 0 * 0.01,
        }
        planning_traj_left = [plan_info]

        plan_info = {
            "targrt": np.deg2rad([34.7241,-17.7209,-7.9775,-34.7725,14.1454,-3.3537,-4.3219]),
            "vel": self.motion.joint_vel,
            "acc": self.motion.joint_acc,
            "CP": 0 * 0.01,
        }
        planning_traj_right = [plan_info]

        if self.atom.TwoArm_movJ_CP(planning_traj_left, planning_traj_right, sacle=self.motion.PLACE_SPEED_SCALE) is not True:
            return False

        print(Fore.GREEN + f"{pick_station}->{place_station}任务完成！")
        return True
