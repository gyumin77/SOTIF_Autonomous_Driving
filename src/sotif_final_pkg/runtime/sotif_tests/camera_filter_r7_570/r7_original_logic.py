"""Original driving math extracted from the supplied ZIP (no ROS dependency).
Normal lane extraction uses the original installed CPFL functions in the controller.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from types import SimpleNamespace
MAX_SPEED = 5
STEER = -1
DIRECT = 1
MOTOR_SPEED = 225

class SendSignal():
  def __init__(self):
    pass
  
  def map_to_steer(self, input_value):

    max_steer = 0.6458  # 바퀴 최대 회전 각도 (rad)
    max_steering_angle = 7.85  # 핸들 최대 회전 각도 (deg)
    input_min = -7
    input_max = 7

    # 입력 범위를 기준으로 비율을 계산 (-1.0 ~ 1.0 범위로 변환)
    normalized_value = (input_value - input_min) / (input_max - input_min) * 2 - 1

    wheel_angle = normalized_value * max_steer
    steering_wheel_angle = normalized_value * max_steering_angle

    return wheel_angle
  
  def map_to_speed(self, input_speed):      
      max_speed = MAX_SPEED
      input_min = -255
      input_max = 255

      # 좌측 바퀴 속도 변환
      normalized_input_speed = (input_speed - input_min) / (input_max - input_min) * 2 - 1
      mapped_input_speed = normalized_input_speed * max_speed

      return mapped_input_speed
      
  def map_to_twist(self, steer, left, right):
    max_speed = MAX_SPEED
      
    normalized_left_speed = (left / 255.0) * max_speed
    normalized_right_speed = (right / 255.0) * max_speed
      
    # 두 속도의 평균을 통해 전진 속도 계산
    speed_x = (normalized_left_speed + normalized_right_speed) / 2.0
    
    # 차량의 축간 거리와 Ackermann 조향 시스템을 고려하여 각속도 계산
    wheel_base = 2.86
    
    # 조향각에 따른 각속도 계산 (Ackermann 조향 모델 사용)
    if steer != 0:
        radius = wheel_base / abs(steer)  # 회전 반경
        steer_z = speed_x / radius        # 각속도는 속도를 반경으로 나눈 값
    else:
        steer_z = 0.0  # 조향각이 0이면 각속도는 0
    
    return speed_x, steer_z


  def process(self, motor):
    steer = self.map_to_steer(STEER * motor.steering)
    
    left_speed = self.map_to_speed(DIRECT * motor.left_speed)
    right_speed = self.map_to_speed(DIRECT * motor.right_speed)
  
    return steer, left_speed, right_speed

def calculate_slope_between_points(p1, p2):
    
    p1_x = p1[0]
    p1_y = p1[1]
    p2_x = p2[0]
    p2_y = p2[1]
    
    if p1_y == p2_y:
        slope = 'inf'
    else:
        slope = np.arctan((p2_x-p1_x)/(p1_y-p2_y))*180/np.pi
    
    return slope

def motor_steering(target_slope):
    if target_slope < 0:
        if 0 > target_slope >= -5:
            steering_command = 0
        elif -5 > target_slope >= -10:
            steering_command = 0
        elif -10 > target_slope >= -15:
            steering_command = -3
        elif -15 > target_slope >= -20:
            steering_command = -4
        elif -20 > target_slope >= -35:
            steering_command = -5
        elif -35 > target_slope >= -60:
            steering_command = -6
        elif -60 > target_slope >= -80:
            steering_command = -6
        elif -80 > target_slope:
            steering_command = -7
        else:
            steering_command = 0
    elif target_slope > 0:
        if 0 < target_slope <= 5:
            steering_command = 0
        elif 5 < target_slope <= 10:
            steering_command = 0
        elif 10 < target_slope <= 15:
            steering_command = 3
        elif 15 < target_slope <= 20:
            steering_command = 4
        elif 20 < target_slope <= 35:
            steering_command = 5
        elif 35 < target_slope <= 60:
            steering_command = 6
        elif 60 < target_slope <= 80:
            steering_command = 6
        elif 80 < target_slope:
            steering_command = 7
        else:
            steering_command = 0
    else:
        steering_command = 0
    return steering_command

def path_and_command(centers):
    """Uploaded PathPlanner: natural cubic spline, original 100 samples;
    uploaded MotionPlanner: slope from last 10th and last point, original bins;
    uploaded SimulationSender: original mapping to /cmd_vel.
    """
    x = [int(round(float(v))) for v in centers] + [320]
    if len(x) != 4 or not all(0 <= v < 640 for v in x):
        raise ValueError('Invalid lane centers')
    y = [20, 80, 140, 360]
    yy = np.linspace(20, 360, 100)
    xx = CubicSpline(y, x, bc_type='natural')(yy)
    path = list(zip(xx, yy))
    slope = calculate_slope_between_points(path[-10],path[-1])
    command = SimpleNamespace(steering=motor_steering(slope),left_speed=MOTOR_SPEED,right_speed=MOTOR_SPEED)
    steer,speed,_ = SendSignal().process(command)
    return float(speed),float(steer),float(slope)

NORMAL_SPEED = SendSignal().map_to_speed(DIRECT*MOTOR_SPEED)
