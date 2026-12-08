"""左右手伸取、握合、抬升与回撤。动作数值源自当前工程。"""
import traceback
import numpy as np
from colorama import Fore
from atom.atom_api import Arm_type_strucrt
from atom.sorting_motion import plan_right_grasp_retreat


class GraspActions:
    """由SortingDemo提供atom、motion与grasp_config。"""

    def prepare_grasp(self):

        self.atom.head_control(np.deg2rad([0,10]), duration=1.0)

        self.atom.hand_control(
                hand_angle_target=[1000, 1000, 1000, 1000, 1000, 500],
                arm_type=Arm_type_strucrt.left_arm,
            )

        self.atom.hand_control(
                hand_angle_target=[1000, 1000, 1000, 1000, 1000, 500],
                arm_type=Arm_type_strucrt.right_arm,
            )

        plan_info = {
            "targrt": np.deg2rad([31.9883,2.8949,3.4523,-30.8486,-3.8958,-6.4122,4.0498]),
            "vel": self.motion.joint_vel,
            "acc": self.motion.joint_acc,
            "CP": 0 * 0.01,
        }
        planning_traj_left = []
        planning_traj_left.append(plan_info)

        plan_info = {
            "targrt": np.deg2rad([31.9883,-2.8949,-3.4523,-30.8486,3.8958,-6.4122,4.0498]),
            "vel": self.motion.joint_vel,
            "acc": self.motion.joint_acc,
            "CP": 0 * 0.01,
        }
        planning_traj_right = []
        planning_traj_right.append(plan_info)

        return self.atom.TwoArm_movJ_CP(planning_traj_left,planning_traj_right, sacle=0.8)

    def move_grasp(self, pose, arm_type):
        """低速伸取；运动返回失败时不得继续闭手或标记完成。"""
        options = {'tcp_path': True} if arm_type == Arm_type_strucrt.right_arm else {}
        if self.atom.movL(pose=pose, sacle=self.motion.GRASP_SPEED_SCALE, arm_type=arm_type, **options) is not True:
            raise RuntimeError(f"{arm_type}末端运动未完成，停止抓取")

    def grasp_left(self, result, target, state):
        """执行左手抓取逻辑"""
        if len(result) != 3:
            print("抓取结果必须包含侧别及XY坐标")
            return False
        try:
            self.atom.hand_control(hand_angle_target=[1000, 1000, 1000, 1000, 1000, 500], arm_type=Arm_type_strucrt.left_arm)

            target[0] = float(result[1])*0.001
            target[1] = float(result[2])*0.001
            target[2] = self.grasp_config['left']['grasp_height_mm']*0.001
            target[3:6] = np.deg2rad(self.motion.LEFT_GRASP_RPY_DEG)

            approach_far = target.copy()
            approach_far[0] = approach_far[0] - 110*0.001
            approach_far[1] = approach_far[1] + 90*0.001
            self.move_grasp(approach_far, Arm_type_strucrt.left_arm)
            approach_near = target.copy()
            approach_near[0] = approach_near[0] - 80*0.001
            approach_near[1] = approach_near[1] + 55*0.001
            self.move_grasp(approach_near, Arm_type_strucrt.left_arm)

            self.move_grasp(target, Arm_type_strucrt.left_arm)

            self.atom.hand_control(hand_angle_target=[500, 500, 500, 500, 500, 500], arm_type=Arm_type_strucrt.left_arm)

            lifted = target.copy()
            lifted[2] = lifted[2] + 50*0.001
            self.move_grasp(lifted, Arm_type_strucrt.left_arm)

            carry = np.array([0.1434,0.2266,0.1129,0.0,-5.4286,5.4995])
            carry[3:6] = np.deg2rad([0.0,-5.4286,5.4995])
            self.move_grasp(carry, Arm_type_strucrt.left_arm)

            state["flag_left_vision_motionDone"] = True
            print(Fore.GREEN + "左手抓取动作完成（物品拿稳情况需现场确认）")
            return True
        except Exception as e:
            print(Fore.RED + f"左手抓取失败: {e}")
            traceback.print_exc()
            return False

    def grasp_right(self, result, target, state):
        """执行右手抓取逻辑"""
        if len(result) != 3:
            print("抓取结果必须包含侧别及XY坐标")
            return False
        try:
            target[0] = float(result[1])*0.001
            target[1] = float(result[2])*0.001
            target[2] = self.grasp_config['right']['grasp_height_mm']*0.001
            target[3:6] = np.deg2rad(self.motion.RIGHT_GRASP_RPY_DEG)

            self.atom.hand_control(hand_angle_target=[1000, 1000, 1000, 1000, 1000, 500], arm_type=Arm_type_strucrt.right_arm)

            approach_far = target.copy()
            approach_far[0] = approach_far[0] - 140*0.001
            self.move_grasp(approach_far, Arm_type_strucrt.right_arm)
            approach_near = target.copy()
            approach_near[0] = approach_near[0] - 80*0.001
            self.move_grasp(approach_near, Arm_type_strucrt.right_arm)

            self.move_grasp(target, Arm_type_strucrt.right_arm)

            self.atom.hand_control(hand_angle_target=[500, 500, 500, 500, 500, 500], arm_type=Arm_type_strucrt.right_arm)

            lifted = target.copy()
            lifted[2] = lifted[2] + 50*0.001
            self.move_grasp(lifted, Arm_type_strucrt.right_arm)

            for retreat_pose in plan_right_grasp_retreat(lifted):
                self.move_grasp(retreat_pose, Arm_type_strucrt.right_arm)

            state["flag_right_vision_motionDone"] = True
            print(Fore.GREEN + "右手抓取动作完成（物品拿稳情况需现场确认）")
            return True
        except Exception as e:
            print(Fore.RED + f"右手抓取失败: {e}")
            return False
