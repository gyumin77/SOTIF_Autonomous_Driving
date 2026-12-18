#!/usr/bin/env python3

import math
import statistics
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    QoSHistoryPolicy,
    QoSDurabilityPolicy,
    QoSReliabilityPolicy,
    qos_profile_sensor_data,
)

from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool
from interfaces_pkg.msg import MotionCommand


# ==========================================================
# 토픽
# ==========================================================

SCAN_TOPIC = "/scan"
CONTROL_TOPIC = "topic_control_signal"
PARKING_ENABLE_TOPIC = "/parking_enable"


# ==========================================================
# 실행 주기
# ==========================================================

TIMER_PERIOD = 0.05
STATUS_LOG_PERIOD = 0.50
SCAN_TIMEOUT = 0.50


# ==========================================================
# 차량 제어값
#
# 음수 조향: 왼쪽
# 양수 조향: 오른쪽
# 양수 속도: 전진
# 음수 속도: 후진
# ==========================================================

STEERING_LEFT = -6
STEERING_CENTER = 0
STEERING_RIGHT = 6

SEARCH_SPEED = 180
FORWARD_LEFT_SPEED = 180
REVERSE_SPEED = -130
EXIT_SPEED = 225


# ==========================================================
# 라이다 영역
#
# 실제 장착 방향 기준
#
#   정면       :   0도
#   왼쪽       : +90도
#   뒤 왼쪽    : +135도
#   뒤 중앙    : ±180도
#   뒤 오른쪽  : -135도
#   오른쪽     : -90도
#
# 따라서 첫 차량 탐색은 오른쪽 -90도를 사용한다.
# ==========================================================

RIGHT_TRIGGER_CENTER_DEG = -90.0
RIGHT_TRIGGER_HALF_ANGLE_DEG = 12.0

REAR_LEFT_CENTER_DEG = 135.0
REAR_RIGHT_CENTER_DEG = -135.0
REAR_CENTER_DEG = 180.0

REAR_SIDE_HALF_ANGLE_DEG = 18.0
REAR_CENTER_HALF_ANGLE_DEG = 10.0

# 후진 정지 판단 전용 영역
# +135도 / -135도만 정차 판단에 사용
# 다른 조향·중앙 맞추기 로직에는 사용하지 않음
STOP_LEFT_CENTER_DEG = 115.0
STOP_RIGHT_CENTER_DEG = -115.0
STOP_SIDE_HALF_ANGLE_DEG = 18.0

# 후진 정차 감지 전용 거리
# +135도 / -135도에서 이 범위 안의 점만 차량으로 판정
STOP_CAR_DISTANCE_MIN_M = 0.15
STOP_CAR_DISTANCE_MAX_M = 1.0


# ==========================================================
# 차량 감지 조건
# ==========================================================

MIN_VALID_DISTANCE_M = 0.08
CAR_DISTANCE_MIN_M = 0.15
CAR_DISTANCE_MAX_M = 2.50
MIN_CAR_POINTS = 3

# 시작 직후 이미 보이는 물체를 첫 차량로 오인하지 않도록
# 먼저 "오른쪽이 비어 있음"을 연속 확인한 뒤 감지를 활성화
TRIGGER_CLEAR_REQUIRED_COUNT = 5

# 활성화 이후 오른쪽 차량을 연속으로 감지해야 상태 전환
TRIGGER_REQUIRED_COUNT = 4

# 양쪽 차량이 모두 사라졌다고 판단할 연속 스캔 수
BOTH_CLEAR_REQUIRED_COUNT = 1

# 후방 중앙 안전 정지
REAR_SAFETY_STOP_DISTANCE_M = 0.22
REAR_SAFETY_REQUIRED_POINTS = 2


# ==========================================================
# 동작 시간
# ==========================================================

# 주차 시작 후 최소 직진 시간
MIN_SEARCH_STRAIGHT_TIME = 2.0

# 오른쪽 차량 감지 후 왼쪽 조향 전진
FORWARD_LEFT_TIME = 3.3

# 전진/후진 전환 정지
STOP_BEFORE_REVERSE_TIME = 0.50

# 반대 조향으로 후진 진입
REVERSE_RIGHT_ENTRY_TIME = 3.0

# 후진 중앙 맞추기 최소/최대 시간
MIN_CENTERING_TIME = 2.0
MAX_CENTERING_TIME = 10.00

# 주차 완료 후 정차
PARKED_WAIT_TIME = 4.00

# 출차
EXIT_STRAIGHT_TIME = 0
EXIT_RIGHT_TIME = 5.0
EXIT_FINAL_STRAIGHT_TIME = 10.00


# ==========================================================
# 후진 중앙 맞추기
# ==========================================================

CENTER_TOLERANCE_M = 0.08
CENTER_STEERING_MIN = 2
CENTER_STEERING_MAX = 7
CENTER_STEERING_GAIN = 10.0


class LidarParkingMotionPlannerNode(Node):

    STATE_IDLE = "IDLE"
    STATE_SEARCH_TRIGGER = "SEARCH_TRIGGER"
    STATE_FORWARD_LEFT = "FORWARD_LEFT"
    STATE_STOP_BEFORE_REVERSE = "STOP_BEFORE_REVERSE"
    STATE_REVERSE_RIGHT_ENTRY = "REVERSE_RIGHT_ENTRY"
    STATE_REVERSE_CENTERING = "REVERSE_CENTERING"
    STATE_PARKED = "PARKED"
    STATE_EXIT_STRAIGHT = "EXIT_STRAIGHT"
    STATE_EXIT_RIGHT = "EXIT_RIGHT"
    STATE_EXIT_FINAL_STRAIGHT = "EXIT_FINAL_STRAIGHT"
    STATE_DONE = "DONE"

    def __init__(self):
        super().__init__("lidar_parking_motion_planner_node")

        # --------------------------------------------------
        # 파라미터
        # --------------------------------------------------

        self.scan_topic = self.declare_parameter(
            "scan_topic", SCAN_TOPIC
        ).value

        self.control_topic = self.declare_parameter(
            "control_topic", CONTROL_TOPIC
        ).value

        self.parking_enable_topic = self.declare_parameter(
            "parking_enable_topic", PARKING_ENABLE_TOPIC
        ).value

        self.timer_period = float(self.declare_parameter(
            "timer_period", TIMER_PERIOD
        ).value)

        self.status_log_period = float(self.declare_parameter(
            "status_log_period", STATUS_LOG_PERIOD
        ).value)

        self.scan_timeout = float(self.declare_parameter(
            "scan_timeout", SCAN_TIMEOUT
        ).value)

        self.steering_left = int(self.declare_parameter(
            "steering_left", STEERING_LEFT
        ).value)

        self.steering_right = int(self.declare_parameter(
            "steering_right", STEERING_RIGHT
        ).value)

        self.search_speed = int(self.declare_parameter(
            "search_speed", SEARCH_SPEED
        ).value)

        self.forward_left_speed = int(self.declare_parameter(
            "forward_left_speed", FORWARD_LEFT_SPEED
        ).value)

        self.reverse_speed = int(self.declare_parameter(
            "reverse_speed", REVERSE_SPEED
        ).value)

        self.exit_speed = int(self.declare_parameter(
            "exit_speed", EXIT_SPEED
        ).value)

        self.right_trigger_center_deg = float(self.declare_parameter(
            "right_trigger_center_deg", RIGHT_TRIGGER_CENTER_DEG
        ).value)

        self.right_trigger_half_angle_deg = float(self.declare_parameter(
            "right_trigger_half_angle_deg", RIGHT_TRIGGER_HALF_ANGLE_DEG
        ).value)

        self.rear_right_center_deg = float(self.declare_parameter(
            "rear_right_center_deg", REAR_RIGHT_CENTER_DEG
        ).value)

        self.rear_left_center_deg = float(self.declare_parameter(
            "rear_left_center_deg", REAR_LEFT_CENTER_DEG
        ).value)

        self.rear_center_deg = float(self.declare_parameter(
            "rear_center_deg", REAR_CENTER_DEG
        ).value)

        self.rear_side_half_angle_deg = float(self.declare_parameter(
            "rear_side_half_angle_deg", REAR_SIDE_HALF_ANGLE_DEG
        ).value)

        self.rear_center_half_angle_deg = float(self.declare_parameter(
            "rear_center_half_angle_deg", REAR_CENTER_HALF_ANGLE_DEG
        ).value)

        self.stop_left_center_deg = float(self.declare_parameter(
            "stop_left_center_deg", STOP_LEFT_CENTER_DEG
        ).value)

        self.stop_right_center_deg = float(self.declare_parameter(
            "stop_right_center_deg", STOP_RIGHT_CENTER_DEG
        ).value)

        self.stop_side_half_angle_deg = float(self.declare_parameter(
            "stop_side_half_angle_deg", STOP_SIDE_HALF_ANGLE_DEG
        ).value)

        self.stop_car_distance_min = float(self.declare_parameter(
            "stop_car_distance_min", STOP_CAR_DISTANCE_MIN_M
        ).value)

        self.stop_car_distance_max = float(self.declare_parameter(
            "stop_car_distance_max", STOP_CAR_DISTANCE_MAX_M
        ).value)

        self.min_valid_distance = float(self.declare_parameter(
            "min_valid_distance", MIN_VALID_DISTANCE_M
        ).value)

        self.car_distance_min = float(self.declare_parameter(
            "car_distance_min", CAR_DISTANCE_MIN_M
        ).value)

        self.car_distance_max = float(self.declare_parameter(
            "car_distance_max", CAR_DISTANCE_MAX_M
        ).value)

        self.min_car_points = int(self.declare_parameter(
            "min_car_points", MIN_CAR_POINTS
        ).value)

        self.trigger_clear_required_count = int(self.declare_parameter(
            "trigger_clear_required_count",
            TRIGGER_CLEAR_REQUIRED_COUNT
        ).value)

        self.trigger_required_count = int(self.declare_parameter(
            "trigger_required_count", TRIGGER_REQUIRED_COUNT
        ).value)

        self.both_clear_required_count = int(self.declare_parameter(
            "both_clear_required_count", BOTH_CLEAR_REQUIRED_COUNT
        ).value)

        self.rear_safety_stop_distance = float(self.declare_parameter(
            "rear_safety_stop_distance",
            REAR_SAFETY_STOP_DISTANCE_M
        ).value)

        self.rear_safety_required_points = int(self.declare_parameter(
            "rear_safety_required_points",
            REAR_SAFETY_REQUIRED_POINTS
        ).value)

        self.min_search_straight_time = float(self.declare_parameter(
            "min_search_straight_time",
            MIN_SEARCH_STRAIGHT_TIME
        ).value)

        self.forward_left_time = float(self.declare_parameter(
            "forward_left_time", FORWARD_LEFT_TIME
        ).value)

        self.stop_before_reverse_time = float(self.declare_parameter(
            "stop_before_reverse_time", STOP_BEFORE_REVERSE_TIME
        ).value)

        self.reverse_right_entry_time = float(self.declare_parameter(
            "reverse_right_entry_time",
            REVERSE_RIGHT_ENTRY_TIME
        ).value)

        self.min_centering_time = float(self.declare_parameter(
            "min_centering_time", MIN_CENTERING_TIME
        ).value)

        self.max_centering_time = float(self.declare_parameter(
            "max_centering_time", MAX_CENTERING_TIME
        ).value)

        self.parked_wait_time = float(self.declare_parameter(
            "parked_wait_time", PARKED_WAIT_TIME
        ).value)

        self.exit_straight_time = float(self.declare_parameter(
            "exit_straight_time", EXIT_STRAIGHT_TIME
        ).value)

        self.exit_right_time = float(self.declare_parameter(
            "exit_right_time", EXIT_RIGHT_TIME
        ).value)

        self.exit_final_straight_time = float(self.declare_parameter(
            "exit_final_straight_time",
            EXIT_FINAL_STRAIGHT_TIME
        ).value)

        self.center_tolerance = float(self.declare_parameter(
            "center_tolerance", CENTER_TOLERANCE_M
        ).value)

        self.center_steering_min = int(self.declare_parameter(
            "center_steering_min", CENTER_STEERING_MIN
        ).value)

        self.center_steering_max = int(self.declare_parameter(
            "center_steering_max", CENTER_STEERING_MAX
        ).value)

        self.center_steering_gain = float(self.declare_parameter(
            "center_steering_gain", CENTER_STEERING_GAIN
        ).value)

        # --------------------------------------------------
        # QoS
        # --------------------------------------------------

        self.control_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1,
        )

        # 시리얼 노드에서 g/s 상태를 전달하는 QoS.
        # TRANSIENT_LOCAL을 사용하여 노드 실행 순서가 조금 달라도
        # 마지막 시작/정지 상태를 받을 수 있도록 한다.
        self.enable_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth=1,
        )

        # --------------------------------------------------
        # 상태
        # --------------------------------------------------

        self.state = self.STATE_IDLE
        self.state_start_time = self.get_clock().now()

        self.steering_command = STEERING_CENTER
        self.left_speed_command = 0
        self.right_speed_command = 0

        self.last_scan_time = None
        self.last_status_log_time = 0.0

        self.trigger_raw_detected = False
        self.trigger_distance = None
        self.trigger_nearest = None
        self.trigger_points = 0

        self.rear_left_detected = False
        self.rear_left_distance = None
        self.rear_left_nearest = None
        self.rear_left_points = 0

        self.rear_right_detected = False
        self.rear_right_distance = None
        self.rear_right_nearest = None
        self.rear_right_points = 0

        self.rear_safety_detected = False
        self.rear_center_nearest = None

        # +90도 / -90도 후진 정지 판단 전용
        self.stop_left_detected = False
        self.stop_right_detected = False

        self.trigger_armed = False
        self.trigger_clear_count = 0
        self.trigger_count = 0

        self.rear_left_seen_once = False
        self.rear_right_seen_once = False
        self.both_clear_count = 0

        self.last_state_log = None

        # --------------------------------------------------
        # ROS 통신
        # --------------------------------------------------

        self.scan_sub = self.create_subscription(
            LaserScan,
            self.scan_topic,
            self.scan_callback,
            qos_profile_sensor_data,
        )

        self.enable_sub = self.create_subscription(
            Bool,
            self.parking_enable_topic,
            self.enable_callback,
            self.enable_qos,
        )

        self.control_pub = self.create_publisher(
            MotionCommand,
            self.control_topic,
            self.control_qos,
        )

        self.timer = self.create_timer(
            self.timer_period,
            self.timer_callback,
        )

        self.get_logger().warn(
            "주차 노드 대기 중: 시리얼 노드에서 g를 누르면 바로 시작합니다."
        )
        self.get_logger().warn(
            "[LiDAR 방향 설정] "
            f"오른쪽 탐색={self.right_trigger_center_deg:.1f}도, "
            f"뒤 왼쪽={self.rear_left_center_deg:.1f}도, "
            f"뒤 중앙={self.rear_center_deg:.1f}도, "
            f"뒤 오른쪽={self.rear_right_center_deg:.1f}도"
        )
        self.log_state("노드 시작")

    # ======================================================
    # 시작/정지 명령
    # ======================================================

    def enable_callback(self, msg: Bool):

        if msg.data:
            self.reset_parking_sequence()
            self.change_state(
                self.STATE_SEARCH_TRIGGER,
                "주차 시작 명령 수신"
            )
        else:
            self.change_state(
                self.STATE_IDLE,
                "주차 중지 명령 수신"
            )

    def reset_parking_sequence(self):

        self.trigger_armed = False
        self.trigger_clear_count = 0
        self.trigger_count = 0

        self.rear_left_seen_once = False
        self.rear_right_seen_once = False
        self.both_clear_count = 0

    # ======================================================
    # 라이다 처리
    # ======================================================

    @staticmethod
    def normalize_angle_deg(angle_deg):
        while angle_deg > 180.0:
            angle_deg -= 360.0

        while angle_deg <= -180.0:
            angle_deg += 360.0

        return angle_deg

    def get_sector_ranges(
        self,
        msg,
        center_deg,
        half_angle_deg,
    ):
        values = []

        for index, distance in enumerate(msg.ranges):

            if not math.isfinite(distance):
                continue

            if distance < self.min_valid_distance:
                continue

            if distance < msg.range_min:
                continue

            if distance > msg.range_max:
                continue

            angle_rad = (
                msg.angle_min
                + index * msg.angle_increment
            )

            angle_deg = self.normalize_angle_deg(
                math.degrees(angle_rad)
            )

            relative_deg = self.normalize_angle_deg(
                angle_deg - center_deg
            )

            if abs(relative_deg) <= half_angle_deg:
                values.append(float(distance))

        return values

    def detect_car_in_sector(self, ranges):

        car_ranges = [
            value
            for value in ranges
            if (
                self.car_distance_min
                <= value
                <= self.car_distance_max
            )
        ]

        detected = len(car_ranges) >= self.min_car_points

        if car_ranges:
            representative = float(
                statistics.median(car_ranges)
            )
            nearest = float(min(car_ranges))
        else:
            representative = None
            nearest = None

        return (
            detected,
            representative,
            nearest,
            len(car_ranges),
        )

    def detect_stop_car_in_sector(self, ranges):
        # 후진 정차 판단 전용 거리 범위
        stop_ranges = [
            value
            for value in ranges
            if (
                self.stop_car_distance_min
                <= value
                <= self.stop_car_distance_max
            )
        ]

        detected = len(stop_ranges) >= self.min_car_points

        if stop_ranges:
            representative = float(
                statistics.median(stop_ranges)
            )
            nearest = float(min(stop_ranges))
        else:
            representative = None
            nearest = None

        return (
            detected,
            representative,
            nearest,
            len(stop_ranges),
        )

    def detect_rear_safety(self, ranges):

        close_ranges = [
            value
            for value in ranges
            if value <= self.rear_safety_stop_distance
        ]

        detected = (
            len(close_ranges)
            >= self.rear_safety_required_points
        )

        nearest = (
            float(min(close_ranges))
            if close_ranges
            else None
        )

        return detected, nearest

    def scan_callback(self, msg: LaserScan):

        self.last_scan_time = self.get_clock().now()

        trigger_ranges = self.get_sector_ranges(
            msg,
            self.right_trigger_center_deg,
            self.right_trigger_half_angle_deg,
        )

        rear_left_ranges = self.get_sector_ranges(
            msg,
            self.rear_left_center_deg,
            self.rear_side_half_angle_deg,
        )

        rear_right_ranges = self.get_sector_ranges(
            msg,
            self.rear_right_center_deg,
            self.rear_side_half_angle_deg,
        )

        rear_center_ranges = self.get_sector_ranges(
            msg,
            self.rear_center_deg,
            self.rear_center_half_angle_deg,
        )

        # 후진 정지 판단에만 사용하는 뒤쪽 +135도 / -135도
        stop_left_ranges = self.get_sector_ranges(
            msg,
            self.stop_left_center_deg,
            self.stop_side_half_angle_deg,
        )

        stop_right_ranges = self.get_sector_ranges(
            msg,
            self.stop_right_center_deg,
            self.stop_side_half_angle_deg,
        )

        (
            self.trigger_raw_detected,
            self.trigger_distance,
            self.trigger_nearest,
            self.trigger_points,
        ) = self.detect_car_in_sector(trigger_ranges)

        (
            self.rear_left_detected,
            self.rear_left_distance,
            self.rear_left_nearest,
            self.rear_left_points,
        ) = self.detect_car_in_sector(rear_left_ranges)

        (
            self.rear_right_detected,
            self.rear_right_distance,
            self.rear_right_nearest,
            self.rear_right_points,
        ) = self.detect_car_in_sector(rear_right_ranges)

        (
            self.rear_safety_detected,
            self.rear_center_nearest,
        ) = self.detect_rear_safety(rear_center_ranges)

        (
            self.stop_left_detected,
            _,
            _,
            _,
        ) = self.detect_stop_car_in_sector(stop_left_ranges)

        (
            self.stop_right_detected,
            _,
            _,
            _,
        ) = self.detect_stop_car_in_sector(stop_right_ranges)

        # --------------------------------------------------
        # 오른쪽 차량 탐색
        #
        # 반드시 먼저 오른쪽이 빈 상태를 확인한 후
        # 차량이 새로 나타날 때만 감지 카운트를 올린다.
        # --------------------------------------------------

        if self.state == self.STATE_SEARCH_TRIGGER:

            if not self.trigger_armed:

                if not self.trigger_raw_detected:
                    self.trigger_clear_count += 1
                else:
                    self.trigger_clear_count = 0

                if (
                    self.trigger_clear_count
                    >= self.trigger_clear_required_count
                ):
                    self.trigger_armed = True
                    self.trigger_count = 0

                    self.get_logger().warn(
                        "[오른쪽 차량 탐색 활성화] "
                        f"빈 공간 {self.trigger_clear_count}회 확인"
                    )

            else:

                if self.trigger_raw_detected:
                    self.trigger_count += 1
                else:
                    self.trigger_count = 0

        # --------------------------------------------------
        # 후진 중 좌우 차량 확인
        # --------------------------------------------------

        if self.state in (
            self.STATE_REVERSE_RIGHT_ENTRY,
            self.STATE_REVERSE_CENTERING,
        ):

            if self.rear_left_detected:
                self.rear_left_seen_once = True

            if self.rear_right_detected:
                self.rear_right_seen_once = True

            # 정지 판단은 +135도와 -135도만 사용한다.
            # 두 방향 모두 차량이 감지되지 않으면 카운트를 증가시킨다.
            both_clear = (
                not self.stop_left_detected
                and not self.stop_right_detected
            )

            if (
                self.state == self.STATE_REVERSE_CENTERING
                and both_clear
            ):
                self.both_clear_count += 1
            else:
                self.both_clear_count = 0

    # ======================================================
    # 상태 제어
    # ======================================================

    def timer_callback(self):

        # IDLE에서는 무조건 정지
        if self.state == self.STATE_IDLE:
            self.stop_vehicle()
            self.publish_motion()
            self.print_status()
            return

        # 라이다 데이터가 없으면 무조건 정지
        if self.last_scan_time is None:
            self.stop_vehicle()
            self.publish_motion()
            self.print_status("라이다 데이터 없음")
            return

        scan_age = (
            self.get_clock().now()
            - self.last_scan_time
        ).nanoseconds / 1_000_000_000.0

        if scan_age > self.scan_timeout:
            self.stop_vehicle()
            self.publish_motion()
            self.print_status(
                f"라이다 수신 중단 {scan_age:.2f}초"
            )
            return

        elapsed = self.get_elapsed_time()

        # --------------------------------------------------
        # 1. 직진하면서 오른쪽 차량 탐색
        # --------------------------------------------------

        if self.state == self.STATE_SEARCH_TRIGGER:

            self.set_motion(
                STEERING_CENTER,
                self.search_speed,
            )

            if (
                elapsed >= self.min_search_straight_time
                and self.trigger_armed
                and self.trigger_count
                >= self.trigger_required_count
            ):
                self.change_state(
                    self.STATE_FORWARD_LEFT,
                    (
                        "오른쪽 차량 감지 "
                        f"{self.trigger_distance_text()}"
                    )
                )

        # --------------------------------------------------
        # 2. 왼쪽 조향 전진
        # --------------------------------------------------

        elif self.state == self.STATE_FORWARD_LEFT:

            self.set_motion(
                self.steering_left,
                self.forward_left_speed,
            )

            if elapsed >= self.forward_left_time:
                self.change_state(
                    self.STATE_STOP_BEFORE_REVERSE,
                    "왼쪽 조향 전진 완료"
                )

        # --------------------------------------------------
        # 3. 정지 후 방향 전환
        # --------------------------------------------------

        elif self.state == self.STATE_STOP_BEFORE_REVERSE:

            self.stop_vehicle()

            if elapsed >= self.stop_before_reverse_time:
                self.change_state(
                    self.STATE_REVERSE_RIGHT_ENTRY,
                    "반대 조향 후진 시작"
                )

        # --------------------------------------------------
        # 4. 오른쪽 조향으로 주차 공간 진입
        # --------------------------------------------------

        elif self.state == self.STATE_REVERSE_RIGHT_ENTRY:

            self.set_motion(
                self.steering_right,
                self.reverse_speed,
            )

            if self.rear_safety_detected:
                self.change_state(
                    self.STATE_PARKED,
                    (
                        "후방 안전거리 도달 "
                        f"{self.distance_text(self.rear_center_nearest)}"
                    )
                )

            elif elapsed >= self.reverse_right_entry_time:
                self.change_state(
                    self.STATE_REVERSE_CENTERING,
                    "주차 공간 진입 완료, 중앙 맞추기 시작"
                )

        # --------------------------------------------------
        # 5. 후진하면서 좌우 차량 거리로 중앙 맞추기
        # --------------------------------------------------

        elif self.state == self.STATE_REVERSE_CENTERING:

            # 정지 조건을 먼저 확인한다.
            # +135도와 -135도 양쪽에 차량이 모두 없으면 정차한다.
            if self.rear_safety_detected:
                self.stop_vehicle()
                self.change_state(
                    self.STATE_PARKED,
                    (
                        "후방 안전거리 도달 "
                        f"{self.distance_text(self.rear_center_nearest)}"
                    )
                )

            elif (
                elapsed >= self.min_centering_time
                and self.both_clear_count
                >= self.both_clear_required_count
            ):
                self.stop_vehicle()
                self.change_state(
                    self.STATE_PARKED,
                    "+135도/-135도 양쪽 차량 미감지"
                )

            elif elapsed >= self.max_centering_time:
                self.stop_vehicle()
                self.change_state(
                    self.STATE_PARKED,
                    "중앙 맞추기 최대시간 도달"
                )

            else:
                steering = self.calculate_centering_steering()

                self.set_motion(
                    steering,
                    self.reverse_speed,
                )

        # --------------------------------------------------
        # 6. 주차 완료
        # --------------------------------------------------

        elif self.state == self.STATE_PARKED:

            self.stop_vehicle()

            if elapsed >= self.parked_wait_time:
                self.change_state(
                    self.STATE_EXIT_STRAIGHT,
                    "정차시간 완료, 출차 시작"
                )

        # --------------------------------------------------
        # 7. 출차 직진
        # --------------------------------------------------

        elif self.state == self.STATE_EXIT_STRAIGHT:

            self.set_motion(
                STEERING_CENTER,
                self.exit_speed,
            )

            if elapsed >= self.exit_straight_time:
                self.change_state(
                    self.STATE_EXIT_RIGHT,
                    "출차 오른쪽 조향"
                )

        # --------------------------------------------------
        # 8. 오른쪽 조향 출차
        # --------------------------------------------------

        elif self.state == self.STATE_EXIT_RIGHT:

            self.set_motion(
                self.steering_right,
                self.exit_speed,
            )

            if elapsed >= self.exit_right_time:
                self.change_state(
                    self.STATE_EXIT_FINAL_STRAIGHT,
                    "출차 조향 완료"
                )

        # --------------------------------------------------
        # 9. OUT 방향 직진
        # --------------------------------------------------

        elif self.state == self.STATE_EXIT_FINAL_STRAIGHT:

            self.set_motion(
                STEERING_CENTER,
                self.exit_speed,
            )

            if elapsed >= self.exit_final_straight_time:
                self.change_state(
                    self.STATE_DONE,
                    "주차 미션 완료"
                )

        else:
            self.stop_vehicle()

        self.publish_motion()
        self.print_status()

    # ======================================================
    # 중앙 맞추기
    # ======================================================

    def calculate_centering_steering(self):

        left = self.rear_left_distance
        right = self.rear_right_distance

        # 양쪽 차량 모두 보임
        if (
            self.rear_left_detected
            and self.rear_right_detected
            and left is not None
            and right is not None
        ):
            error = left - right

            if abs(error) <= self.center_tolerance:
                return STEERING_CENTER

            magnitude = int(round(
                self.center_steering_min
                + abs(error) * self.center_steering_gain
            ))

            magnitude = max(
                self.center_steering_min,
                min(self.center_steering_max, magnitude)
            )

            # 왼쪽 거리가 더 작음 = 왼쪽 차량에 가까움
            # 후진 중 뒤를 오른쪽으로 옮기기 위해 오른쪽 조향
            if error < 0.0:
                return magnitude

            # 오른쪽 거리가 더 작음 = 오른쪽 차량에 가까움
            # 후진 중 뒤를 왼쪽으로 옮기기 위해 왼쪽 조향
            return -magnitude

        # 왼쪽 차량만 보임: 왼쪽에서 멀어지도록 오른쪽 조향
        if self.rear_left_detected:
            return self.steering_right

        # 오른쪽 차량만 보임: 오른쪽에서 멀어지도록 왼쪽 조향
        if self.rear_right_detected:
            return self.steering_left

        # 양쪽 모두 안 보이면 현재는 직선 후진
        return STEERING_CENTER

    # ======================================================
    # 제어 및 상태
    # ======================================================

    def set_motion(self, steering, speed):
        self.steering_command = int(steering)
        self.left_speed_command = int(speed)
        self.right_speed_command = int(speed)

    def stop_vehicle(self):
        self.set_motion(
            STEERING_CENTER,
            0,
        )

    def publish_motion(self):

        msg = MotionCommand()
        msg.steering = int(self.steering_command)
        msg.left_speed = int(self.left_speed_command)
        msg.right_speed = int(self.right_speed_command)

        self.control_pub.publish(msg)

    def change_state(self, next_state, reason=""):

        previous = self.state

        self.state = next_state
        self.state_start_time = self.get_clock().now()

        if next_state == self.STATE_REVERSE_RIGHT_ENTRY:
            self.rear_left_seen_once = False
            self.rear_right_seen_once = False
            self.both_clear_count = 0

        self.get_logger().warn(
            f"[상태 변경] {previous} -> {next_state}"
            + (f" | 이유: {reason}" if reason else "")
        )

    def get_elapsed_time(self):
        return (
            self.get_clock().now()
            - self.state_start_time
        ).nanoseconds / 1_000_000_000.0

    # ======================================================
    # 터미널 로그
    # ======================================================

    @staticmethod
    def distance_text(value):
        if value is None:
            return "측정 없음"
        return f"{value:.3f} m"

    def trigger_distance_text(self):
        return (
            f"대표={self.distance_text(self.trigger_distance)}, "
            f"최근접={self.distance_text(self.trigger_nearest)}, "
            f"포인트={self.trigger_points}"
        )

    def print_status(self, warning=""):

        now = time.monotonic()

        if (
            now - self.last_status_log_time
            < self.status_log_period
        ):
            return

        self.last_status_log_time = now

        self.get_logger().info(
            "\n"
            f"[주차 상태] {self.state}"
            f" | 경과={self.get_elapsed_time():.2f}s\n"
            f"  명령: steering={self.steering_command}, "
            f"L={self.left_speed_command}, "
            f"R={self.right_speed_command}\n"
            f"  오른쪽 탐색: "
            f"{'감지' if self.trigger_raw_detected else '미감지'}, "
            f"대표={self.distance_text(self.trigger_distance)}, "
            f"최근접={self.distance_text(self.trigger_nearest)}, "
            f"점={self.trigger_points}, "
            f"활성={self.trigger_armed}, "
            f"감지연속={self.trigger_count}/"
            f"{self.trigger_required_count}\n"
            f"  뒤 왼쪽: "
            f"{'감지' if self.rear_left_detected else '미감지'}, "
            f"대표={self.distance_text(self.rear_left_distance)}, "
            f"점={self.rear_left_points}\n"
            f"  뒤 오른쪽: "
            f"{'감지' if self.rear_right_detected else '미감지'}, "
            f"대표={self.distance_text(self.rear_right_distance)}, "
            f"점={self.rear_right_points}\n"
            f"  뒤 중앙 최근접: "
            f"{self.distance_text(self.rear_center_nearest)}, "
            f"안전정지="
            f"{'예' if self.rear_safety_detected else '아니오'}\n"
            f"  양쪽 미감지 연속: "
            f"{self.both_clear_count}/"
            f"{self.both_clear_required_count}"
            + (f"\n  경고: {warning}" if warning else "")
        )

    def log_state(self, reason=""):
        self.get_logger().warn(
            f"PARKING STATE -> {self.state}"
            + (f" | {reason}" if reason else "")
        )


def main(args=None):

    rclpy.init(args=args)

    node = LidarParkingMotionPlannerNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.stop_vehicle()

        for _ in range(3):
            node.publish_motion()
            time.sleep(0.05)

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
