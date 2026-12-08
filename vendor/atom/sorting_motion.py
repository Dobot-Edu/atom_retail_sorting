"""商超动作的离线几何计算，不创建DDS连接。"""
import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares


def plan_right_grasp_retreat(lifted_tcp_pose):
    """右手持瓶先向后退出，再收向身前；全程保持抬升后的TCP高度和朝向。"""
    lifted=np.asarray(lifted_tcp_pose,dtype=float)
    if lifted.shape!=(6,) or not np.all(np.isfinite(lifted)):
        raise ValueError('右手抬升位姿必须为6个有限数值')
    carry=lifted.copy()
    carry[0]=min(.357,float(lifted[0]))
    carry[1]=-.1662
    clear=lifted.copy()
    clear[0]=max(float(carry[0]),float(lifted[0])-.100)
    points=[]
    previous=lifted
    for point in (clear,carry):
        if not np.allclose(point,previous,atol=1e-9,rtol=0):
            points.append(point.copy())
            previous=point
    return points






def plan_placement_retreat(model, left_joints, right_joints, height_m=0.05):
    """以不超过5mm的竖直步长规划双手离台路径；保持XY与朝向。"""
    if not np.isfinite(height_m) or height_m <= 0:
        raise ValueError("离台抬升量必须为正数")
    count = int(np.ceil(height_m / 0.005))
    left, right = left_joints.copy(), right_joints.copy()
    points = []
    for _ in range(count):
        left, right, _ = raise_placement_targets(model, left, right, height_m / count)
        points.append((left.copy(), right.copy()))
    return points


def raise_placement_targets(model, left_joints, right_joints, height_m, left_rotation=None):
    """保持原放料姿态和XY，将两只手的末端沿模型Z方向抬高。"""
    q0 = np.concatenate((left_joints, right_joints)).astype(float)
    if q0.shape != (model.nq,) or model.nq != 14 or not np.all(np.isfinite(q0)):
        raise ValueError("放料关节目标必须是14个有限数值")
    if not np.isfinite(height_m) or height_m < 0:
        raise ValueError("放料抬高量必须是非负米数")
    data = model.createData()
    ids = [model.getJointId(name) for name in ("left_wrist_yaw_joint", "right_wrist_yaw_joint")]
    pin.forwardKinematics(model, data, q0)
    targets = [data.oMi[index].copy() for index in ids]
    if left_rotation is not None:
        rotation = np.asarray(left_rotation, dtype=float)
        if (rotation.shape != (3,3) or not np.all(np.isfinite(rotation))
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(rotation), 1.0)):
            raise ValueError('左手放料旋转必须为有效旋转矩阵')
        targets[0].rotation = rotation
    original_z = [float(target.translation[2]) for target in targets]
    for target in targets:
        target.translation[2] += height_m

    def residual(q):
        pin.forwardKinematics(model, data, q)
        errors = []
        for index, target in zip(ids, targets):
            current = data.oMi[index]
            errors.extend((current.translation - target.translation) * 100)
            errors.extend(pin.log3(target.rotation.T @ current.rotation))
        # 轻微偏向原关节分支，不用更改某个关节角来猜测抬高方向。
        return np.concatenate((errors, (q - q0) * 0.001))

    lower = model.lowerPositionLimit.copy()
    upper = model.upperPositionLimit.copy()
    seed = np.clip(q0, lower + 1e-8, upper - 1e-8)
    solution = least_squares(residual, seed, bounds=(lower, upper), max_nfev=500,
                             ftol=1e-10, xtol=1e-10, gtol=1e-10)
    pin.forwardKinematics(model, data, solution.x)
    diagnostics = []
    for side, index, target, z0 in zip(("left", "right"), ids, targets, original_z):
        current = data.oMi[index]
        position_error = float(np.linalg.norm(current.translation - target.translation))
        rotation_error = float(np.linalg.norm(pin.log3(target.rotation.T @ current.rotation)))
        if not solution.success or position_error > 0.003 or rotation_error > np.deg2rad(2):
            raise ValueError(f"{side}放料抬高目标不可达：位置误差{position_error*1000:.1f}mm，"
                             f"姿态误差{np.rad2deg(rotation_error):.1f}度")
        diagnostics.append(dict(side=side, original_z=z0, raised_z=float(current.translation[2]),
                                position_error_m=position_error, rotation_error_rad=rotation_error))
    return solution.x[:7].copy(), solution.x[7:].copy(), diagnostics


def calibration_command_seed(measured_q, cached_q=None, max_error=.05):
    actual=np.asarray(measured_q,dtype=float)
    target=actual.copy() if cached_q is None else np.asarray(cached_q,dtype=float)
    if actual.shape!=(14,) or target.shape!=(14,) or not np.all(np.isfinite(actual)) or not np.all(np.isfinite(target)):
        raise ValueError('标定关节参考必须是14个有限数值')
    if not np.isfinite(max_error) or not 0<max_error<=np.deg2rad(5):
        raise ValueError('标定跟随误差上限必须不超过5度')
    if np.max(np.abs(actual-target))>max_error:
        raise ValueError(f'标定目标与反馈偏差超过{np.rad2deg(max_error):.2f}度，禁止继续累积点动')
    return target.copy()


def solve_calibration_jog(model, current_q, target_T, side, max_joint_step):
    """仅解选中手臂，严格限制单步关节变化；位姿未达到容差时不返回指令。"""
    q0=np.asarray(current_q,dtype=float)
    target=np.asarray(target_T,dtype=float)
    if (q0.shape!=(14,) or target.shape!=(4,4) or side not in ('left','right')
            or not np.all(np.isfinite(q0)) or not np.all(np.isfinite(target))
            or not np.isfinite(max_joint_step) or max_joint_step<=0):
        raise ValueError('标定点动输入无效')
    section=slice(0,7) if side=='left' else slice(7,14)
    seed=q0[section]
    lower=np.maximum(model.lowerPositionLimit[section],seed-max_joint_step)
    upper=np.minimum(model.upperPositionLimit[section],seed+max_joint_step)
    if np.any(lower>=upper) or np.any(seed<lower) or np.any(seed>upper):
        raise ValueError('实际关节超出模型限位，不能进行TCP标定点动')
    data=model.createData();index=model.getJointId(side+'_wrist_yaw_joint')
    def errors(values):
        q=q0.copy();q[section]=values
        pin.forwardKinematics(model,data,q)
        pose=data.oMi[index]
        return np.r_[(pose.translation-target[:3,3])*1000,
                     pin.log3(target[:3,:3].T @ pose.rotation)*100,(values-seed)*.001]
    result=least_squares(errors,seed,bounds=(lower,upper),max_nfev=100,
                         ftol=1e-10,xtol=1e-10,gtol=1e-10)
    q=q0.copy();q[section]=result.x
    pin.forwardKinematics(model,data,q);pose=data.oMi[index]
    distance=float(np.linalg.norm(pose.translation-target[:3,3]))
    angle=float(np.linalg.norm(pin.log3(target[:3,:3].T @ pose.rotation)))
    if not result.success or distance>.00015 or angle>np.deg2rad(.05):
        raise ValueError(f'点动逆解未达精度：{distance*1000:.3f}mm/{np.rad2deg(angle):.3f}度，停止继续下发')
    return q


