"""标定用单次笛卡尔步进规划，不连接机器人。"""
from enum import Enum
import numpy as np
import pinocchio as pin
from ruckig import Ruckig,InputParameter,OutputParameter,Result,ControlInterface


class CalibrationStep:
    class State(Enum):
        standill=0
        working=1
        end=2

    def __init__(self,cycle):
        self.cycle=cycle
        self.status=self.State.standill

    def start(self,start_T,axis,direction,speed=.01,distance=None,max_speed=.02):
        if self.status!=self.State.standill:
            raise ValueError('点动尚未结束')
        if axis not in range(6) or direction not in (-1,1):
            raise ValueError('点动轴或方向无效')
        if not np.isfinite(max_speed) or not 0<max_speed<=.1 or not np.isfinite(speed) or not 0<speed<=max_speed:
            raise ValueError('标定步进速度超出配置范围，最大0.1m/s或rad/s')
        self.origin=np.asarray(start_T,dtype=float).copy()
        self.axis,self.direction=axis,direction
        self.distance=(.002 if axis<3 else np.deg2rad(.5)) if distance is None else float(distance)
        if not np.isfinite(self.distance) or not 0<self.distance<=(.01 if axis<3 else np.deg2rad(2)):
            raise ValueError('标定步长范围：平移最多10mm，旋转最多2度')
        self.otg=Ruckig(1,self.cycle)
        self.inp,self.out=InputParameter(1),OutputParameter(1)
        self.inp.current_position=[0.];self.inp.current_velocity=[0.];self.inp.current_acceleration=[0.]
        self.inp.target_position=[float(self.distance)]
        self.inp.target_velocity=[0.];self.inp.target_acceleration=[0.]
        self.inp.max_velocity=[float(speed)]
        self.inp.max_acceleration=[max(.05,min(.5,speed*5)) if max_speed>.02 else .05]
        self.inp.max_jerk=[max(.25,min(5.,speed*50)) if max_speed>.02 else .25]
        self.status=self.State.working

    def end(self):
        if self.status==self.State.working:
            self.status=self.State.end
            self.inp.control_interface=ControlInterface.Velocity
            self.inp.target_velocity=[0.];self.inp.target_acceleration=[0.]

    def update(self):
        result=self.otg.update(self.inp,self.out)
        if result not in (Result.Working,Result.Finished):
            raise RuntimeError(f'标定步进规划失败:{result}')
        progress=float(self.out.new_position[0])*self.direction
        target=self.origin.copy()
        if self.axis<3:
            target[self.axis,3]+=progress
        else:
            vector=np.zeros(3);vector[self.axis-3]=progress
            target[:3,:3]=pin.exp3(vector)@self.origin[:3,:3]
        self.out.pass_to_input(self.inp)
        if result==Result.Finished:self.status=self.State.standill
        return target


class JointCalibrationStep:
    State=CalibrationStep.State

    def __init__(self,cycle):
        self.cycle=cycle
        self.status=self.State.standill

    def start(self,current_q,side,joint,direction,speed=.05,max_speed=.1):
        if self.status!=self.State.standill or side not in ('left','right') or joint not in range(7) or direction not in (-1,1):
            raise ValueError('关节步进状态、手侧或方向无效')
        q=np.asarray(current_q,dtype=float)
        if q.shape!=(14,) or not np.all(np.isfinite(q)) or not np.isfinite(speed) or not np.isfinite(max_speed) or not 0<max_speed<=.5 or not 0<speed<=max_speed:
            raise ValueError('关节步进位置或速度无效')
        target=q.copy();target[(0 if side=='left' else 7)+joint]+=direction*np.deg2rad(2)
        self.otg=Ruckig(14,self.cycle)
        self.inp,self.out=InputParameter(14),OutputParameter(14)
        self.inp.current_position=q.tolist();self.inp.current_velocity=[0.]*14;self.inp.current_acceleration=[0.]*14
        self.inp.target_position=target.tolist();self.inp.target_velocity=[0.]*14;self.inp.target_acceleration=[0.]*14
        self.inp.max_velocity=[float(speed)]*14
        self.inp.max_acceleration=[max(.1,min(1.,speed*2)) if max_speed>.1 else .1]*14
        self.inp.max_jerk=[max(.5,min(5.,speed*10)) if max_speed>.1 else .5]*14
        self.status=self.State.working
        return target

    def end(self):
        if self.status==self.State.working:
            self.status=self.State.end
            self.inp.control_interface=ControlInterface.Velocity
            self.inp.target_velocity=[0.]*14;self.inp.target_acceleration=[0.]*14

    def update(self):
        result=self.otg.update(self.inp,self.out)
        if result not in (Result.Working,Result.Finished):raise RuntimeError(f'关节步进失败:{result}')
        q=np.array(self.out.new_position)
        self.out.pass_to_input(self.inp)
        if result==Result.Finished:self.status=self.State.standill
        return q


