#!/usr/bin/env python3

import rclpy

from rclpy.node import Node
from rclpy.qos import QoSProfile
from rclpy.qos import QoSHistoryPolicy
from rclpy.qos import QoSDurabilityPolicy
from rclpy.qos import QoSReliabilityPolicy

from std_msgs.msg import Float32
from std_msgs.msg import String

from interfaces_pkg.msg import DetectionArray
from interfaces_pkg.msg import MotionCommand
from interfaces_pkg.msg import PathPlanningResult

from .lib import decision_making_func_lib as DMFL


# ==========================================================
# 토픽 설정
# ==========================================================

SUB_DETECTION_TOPIC_NAME = "detections"
SUB_PATH_TOPIC_NAME = "path_planning_result"
SUB_TRAFFIC_LIGHT_TOPIC_NAME = "yolov8_traffic_light_info"
SUB_CAR_TOPIC_NAME = "yolov8_car_info"

PUB_CONTROL_TOPIC_NAME = "topic_control_signal"
PUB_TARGET_SLOPE_TOPIC_NAME = "target_slope"
PUB_TARGET_LANE_TOPIC_NAME = "target_lane"


# ==========================================================
# 주행 설정
# ==========================================================

# 제어 주기: 0.02초 = 50Hz
TIMER_PERIOD = 0.02

# 일반 차선 주행 속도
NORMAL_SPEED = 225

# 장애물 회피 속도
CHANGE_SPEED = 180

# 최대 조향값
MAX_STEERING = 7

# 첫 번째 장애물 회피 조향 시간
# 왼쪽 조향 시간
FIRST_OBSTACLE_FIRST_TURN_TIME = 1.8

# 오른쪽 복귀 조향 시간
FIRST_OBSTACLE_SECOND_TURN_TIME = 2.0

# 두 번째 장애물 회피 조향 시간
# 오른쪽 조향 시간
SECOND_OBSTACLE_FIRST_TURN_TIME = 2.3

# 왼쪽 복귀 조향 시간
SECOND_OBSTACLE_SECOND_TURN_TIME = 1.8

# 첫 번째 회피 후 lane1을 맞추는 시간
LANE1_SETTLE_TIME = 1.4
# 회피할 차량 수
MAX_OBSTACLE_COUNT = 2


# ==========================================================
# 빨간불 정지 위치 설정
# ==========================================================

# 신호등 바운딩박스 중심 x 좌표가
# 이 범위에 들어와야 정지
RED_LIGHT_X_MIN = 20
RED_LIGHT_X_MAX = 280

# 신호등 바운딩박스 아래쪽 좌표 y_max가
# 이 범위에 들어오면 정지
RED_LIGHT_Y_MIN = 95
RED_LIGHT_Y_MAX = 140


class MotionPlanningNode(Node):

    # 일반 차선 주행 상태
    STATE_NORMAL = 0

    # 첫 번째 방향으로 조향하는 상태
    STATE_FIRST_TURN = 1

    # 반대 방향으로 조향하는 상태
    STATE_SECOND_TURN = 2

    # 첫 회피 후 lane1을 맞추는 상태
    STATE_LANE1_SETTLE = 3

    def __init__(self):
        super().__init__("motion_planner_node")

        # ==================================================
        # ROS 파라미터
        # ==================================================

        self.sub_detection_topic = self.declare_parameter(
            "sub_detection_topic",
            SUB_DETECTION_TOPIC_NAME
        ).value

        self.sub_path_topic = self.declare_parameter(
            "sub_lane_topic",
            SUB_PATH_TOPIC_NAME
        ).value

        self.sub_traffic_light_topic = self.declare_parameter(
            "sub_traffic_light_topic",
            SUB_TRAFFIC_LIGHT_TOPIC_NAME
        ).value

        self.sub_car_topic = self.declare_parameter(
            "sub_car_topic",
            SUB_CAR_TOPIC_NAME
        ).value

        self.pub_control_topic = self.declare_parameter(
            "pub_topic",
            PUB_CONTROL_TOPIC_NAME
        ).value

        self.target_slope_topic = self.declare_parameter(
            "target_slope_topic",
            PUB_TARGET_SLOPE_TOPIC_NAME
        ).value

        self.target_lane_topic = self.declare_parameter(
            "target_lane_topic",
            PUB_TARGET_LANE_TOPIC_NAME
        ).value

        self.timer_period = float(
            self.declare_parameter(
                "timer",
                TIMER_PERIOD
            ).value
        )

        self.normal_speed = int(
            self.declare_parameter(
                "normal_speed",
                NORMAL_SPEED
            ).value
        )

        self.change_speed = int(
            self.declare_parameter(
                "change_speed",
                CHANGE_SPEED
            ).value
        )

        self.max_steering = int(
            self.declare_parameter(
                "max_steering",
                MAX_STEERING
            ).value
        )

        self.first_obstacle_first_turn_time = float(
            self.declare_parameter(
                "first_obstacle_first_turn_time",
                FIRST_OBSTACLE_FIRST_TURN_TIME
            ).value
        )

        self.first_obstacle_second_turn_time = float(
            self.declare_parameter(
                "first_obstacle_second_turn_time",
                FIRST_OBSTACLE_SECOND_TURN_TIME
            ).value
        )

        self.second_obstacle_first_turn_time = float(
            self.declare_parameter(
                "second_obstacle_first_turn_time",
                SECOND_OBSTACLE_FIRST_TURN_TIME
            ).value
        )

        self.second_obstacle_second_turn_time = float(
            self.declare_parameter(
                "second_obstacle_second_turn_time",
                SECOND_OBSTACLE_SECOND_TURN_TIME
            ).value
        )

        self.lane1_settle_time = float(
            self.declare_parameter(
                "lane1_settle_time",
                LANE1_SETTLE_TIME
            ).value
        )

        self.red_light_x_min = int(
            self.declare_parameter(
                "red_light_x_min",
                RED_LIGHT_X_MIN
            ).value
        )

        self.red_light_x_max = int(
            self.declare_parameter(
                "red_light_x_max",
                RED_LIGHT_X_MAX
            ).value
        )

        self.red_light_y_min = int(
            self.declare_parameter(
                "red_light_y_min",
                RED_LIGHT_Y_MIN
            ).value
        )

        self.red_light_y_max = int(
            self.declare_parameter(
                "red_light_y_max",
                RED_LIGHT_Y_MAX
            ).value
        )

        # ==================================================
        # QoS 설정
        # ==================================================

        self.qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1
        )

        # 늦게 실행된 lane_info_extractor_node도
        # 마지막 목표 차선을 받을 수 있도록 설정
        self.target_lane_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth=1
        )

        # ==================================================
        # 입력 데이터
        # ==================================================

        self.detection_data = None
        self.path_data = None
        self.traffic_light_data = None

        # ==================================================
        # 장애물 회피 상태
        # ==================================================

        # 현재까지 회피한 차량 수
        self.obstacle_count = 0

        # 현재 동작 상태
        self.state = self.STATE_NORMAL

        # 현재 단계가 시작된 시간
        self.state_start_time = self.get_clock().now()

        # 첫 번째 조향 방향
        self.first_turn_direction = 0

        # 현재 회피 중 사용할 첫 조향/복귀 조향 시간
        self.current_first_turn_time = 0.0
        self.current_second_turn_time = 0.0

        # 첫 회피 중 두 번째 Change가 들어오면 저장
        self.pending_second_change = False

        # 빨간불 정지 로그 중복 방지
        self.red_stop_logged = False

        # ==================================================
        # 차량 제어 명령
        # ==================================================

        self.steering_command = 0
        self.left_speed_command = 0
        self.right_speed_command = 0

        # ==================================================
        # Subscriber
        # ==================================================

        self.detection_sub = self.create_subscription(
            DetectionArray,
            self.sub_detection_topic,
            self.detection_callback,
            self.qos_profile
        )

        self.path_sub = self.create_subscription(
            PathPlanningResult,
            self.sub_path_topic,
            self.path_callback,
            self.qos_profile
        )

        self.traffic_light_sub = self.create_subscription(
            String,
            self.sub_traffic_light_topic,
            self.traffic_light_callback,
            self.qos_profile
        )

        self.car_sub = self.create_subscription(
            String,
            self.sub_car_topic,
            self.car_callback,
            self.qos_profile
        )

        # ==================================================
        # Publisher
        # ==================================================

        self.control_publisher = self.create_publisher(
            MotionCommand,
            self.pub_control_topic,
            self.qos_profile
        )

        self.target_slope_publisher = self.create_publisher(
            Float32,
            self.target_slope_topic,
            self.qos_profile
        )

        self.target_lane_publisher = self.create_publisher(
            String,
            self.target_lane_topic,
            self.target_lane_qos
        )

        # ==================================================
        # Timer
        # ==================================================

        self.timer = self.create_timer(
            self.timer_period,
            self.timer_callback
        )

        # 차량은 처음에 lane2에서 시작
        self.publish_target_lane("lane2")

        self.get_logger().info(
            "Motion planner ready"
        )

        self.get_logger().info(
            "First vehicle: LEFT -> RIGHT -> lane1"
        )

        self.get_logger().info(
            "Second vehicle: RIGHT -> LEFT -> lane2"
        )

        self.get_logger().info(
            f"Red light stop range: "
            f"center_x {self.red_light_x_min}~"
            f"{self.red_light_x_max}, "
            f"y_max {self.red_light_y_min}~"
            f"{self.red_light_y_max}"
        )

    # ======================================================
    # 객체 검출 콜백
    # ======================================================

    def detection_callback(self, msg: DetectionArray):
        self.detection_data = msg

    # ======================================================
    # 경로 콜백
    # ======================================================

    def path_callback(self, msg: PathPlanningResult):

        point_count = min(
            len(msg.x_points),
            len(msg.y_points)
        )

        if point_count < 2:
            self.path_data = None
            return

        self.path_data = list(
            zip(
                msg.x_points[:point_count],
                msg.y_points[:point_count]
            )
        )

    # ======================================================
    # 신호등 콜백
    # ======================================================

    def traffic_light_callback(self, msg: String):
        self.traffic_light_data = msg.data.strip()

    # ======================================================
    # 차량 Change 콜백
    # ======================================================

    def car_callback(self, msg: String):

        if msg.data.strip() != "Change":
            return

        # 두 차량 회피가 모두 끝난 경우
        if self.obstacle_count >= MAX_OBSTACLE_COUNT:
            return

        # 첫 번째 차량 회피가 시작된 후 들어오는 Change는
        # 두 번째 차량 Change로 저장
        if (
            self.obstacle_count == 1
            and self.state != self.STATE_NORMAL
        ):
            if not self.pending_second_change:
                self.pending_second_change = True

                self.get_logger().warn(
                    "SECOND CHANGE SAVED"
                )

            return

        # 일반 상태일 때만 회피 시작
        if self.state != self.STATE_NORMAL:
            return

        self.start_lane_change()

    # ======================================================
    # 메인 타이머
    # ======================================================

    def timer_callback(self):

        # 차선 변경 조향 중
        if (
            self.state == self.STATE_FIRST_TURN
            or self.state == self.STATE_SECOND_TURN
        ):
            self.execute_lane_change()

        # 첫 회피 후 lane1 추종 중
        elif self.state == self.STATE_LANE1_SETTLE:
            self.execute_lane1_settle()

        # 일반 주행 중 빨간불 정지
        elif self.should_stop_for_red_light():
            self.stop_vehicle()

        # 일반 차선 주행
        else:
            self.red_stop_logged = False
            self.normal_lane_driving()

        self.publish_motion_command()

    # ======================================================
    # 빨간불 정지 확인
    # ======================================================

    def should_stop_for_red_light(self):

        # 교통 신호 토픽이 Red가 아니면 통과
        if self.traffic_light_data != "Red":
            return False

        if self.detection_data is None:
            return False

        for detection in self.detection_data.detections:

            # 데이터 라벨 이름이 traffic_iight로 되어 있음
            if detection.class_name != "traffic_iight":
                continue

            center_x = int(
                detection.bbox.center.position.x
            )

            center_y = int(
                detection.bbox.center.position.y
            )

            width = int(
                detection.bbox.size.x
            )

            height = int(
                detection.bbox.size.y
            )

            # 바운딩박스 아래쪽 좌표
            y_max = int(
                center_y + height / 2
            )

            # 사진에 보인 위치에서 빨간불 정지
            if (
                self.red_light_x_min
                < center_x
                < self.red_light_x_max
                and self.red_light_y_min
                < y_max
                < self.red_light_y_max
            ):
                if not self.red_stop_logged:
                    self.get_logger().warn(
                        f"RED LIGHT STOP: "
                        f"center=({center_x}, {center_y}), "
                        f"size=({width}, {height}), "
                        f"y_max={y_max}"
                    )

                    self.red_stop_logged = True

                return True

        return False

    # ======================================================
    # 차선 변경 시작
    # ======================================================

    def start_lane_change(self):

        self.obstacle_count += 1

        if self.obstacle_count == 1:

            # 첫 번째 차량
            # 음수 조향: 왼쪽
            self.first_turn_direction = (
                -self.max_steering
            )

            # 첫 번째 장애물 전용 조향 시간 적용
            self.current_first_turn_time = (
                self.first_obstacle_first_turn_time
            )
            self.current_second_turn_time = (
                self.first_obstacle_second_turn_time
            )

            self.get_logger().warn(
                "FIRST CHANGE START"
            )

            self.get_logger().warn(
                f"STEER LEFT: "
                f"{self.current_first_turn_time:.1f} seconds"
            )

        elif self.obstacle_count == 2:

            # 두 번째 차량
            # 양수 조향: 오른쪽
            self.first_turn_direction = (
                self.max_steering
            )

            # 두 번째 장애물 전용 조향 시간 적용
            self.current_first_turn_time = (
                self.second_obstacle_first_turn_time
            )
            self.current_second_turn_time = (
                self.second_obstacle_second_turn_time
            )

            self.get_logger().warn(
                "SECOND CHANGE START"
            )

            self.get_logger().warn(
                f"STEER RIGHT: "
                f"{self.current_first_turn_time:.1f} seconds"
            )

        self.state = self.STATE_FIRST_TURN
        self.state_start_time = self.get_clock().now()

    # ======================================================
    # 차선 변경 실행
    # ======================================================

    def execute_lane_change(self):

        elapsed = (
            self.get_clock().now()
            - self.state_start_time
        ).nanoseconds / 1_000_000_000.0

        # --------------------------------------------------
        # 첫 번째 방향 조향
        # --------------------------------------------------

        if self.state == self.STATE_FIRST_TURN:

            self.steering_command = (
                self.first_turn_direction
            )

            self.left_speed_command = (
                self.change_speed
            )

            self.right_speed_command = (
                self.change_speed
            )

            if elapsed >= self.current_first_turn_time:

                self.state = self.STATE_SECOND_TURN
                self.state_start_time = (
                    self.get_clock().now()
                )

                if self.obstacle_count == 1:

                    self.get_logger().warn(
                        f"STEER RIGHT: "
                        f"{self.current_second_turn_time:.1f} seconds"
                    )

                elif self.obstacle_count == 2:

                    self.get_logger().warn(
                        f"STEER LEFT: "
                        f"{self.current_second_turn_time:.1f} seconds"
                    )

        # --------------------------------------------------
        # 반대 방향 조향
        # --------------------------------------------------

        elif self.state == self.STATE_SECOND_TURN:

            self.steering_command = (
                -self.first_turn_direction
            )

            self.left_speed_command = (
                self.change_speed
            )

            self.right_speed_command = (
                self.change_speed
            )

            if elapsed >= self.current_second_turn_time:
                self.finish_lane_change()

    # ======================================================
    # 차선 변경 완료
    # ======================================================

    def finish_lane_change(self):

        # 조향 중앙 복귀
        self.steering_command = 0

        # 이전 차선 기준으로 계산한 경로 제거
        self.path_data = None

        if self.obstacle_count == 1:

            # 첫 번째 차량 회피 후 lane1 인식
            self.publish_target_lane("lane1")

            # lane1을 1초 동안 맞추는 상태로 변경
            self.state = self.STATE_LANE1_SETTLE
            self.state_start_time = self.get_clock().now()

            self.get_logger().warn(
                f"FIRST CHANGE DONE: "
                f"lane1 settle "
                f"{self.lane1_settle_time:.1f} second"
            )

        elif self.obstacle_count == 2:

            # 두 번째 차량 회피 후 lane2 복귀
            self.publish_target_lane("lane2")

            self.state = self.STATE_NORMAL
            self.state_start_time = self.get_clock().now()

            self.get_logger().warn(
                "SECOND CHANGE DONE: tracking lane2"
            )

    # ======================================================
    # 첫 번째 회피 후 lane1 맞추기
    # ======================================================

    def execute_lane1_settle(self):

        # lane1에서 받은 경로로 정상 차선 추종
        self.normal_lane_driving()

        elapsed = (
            self.get_clock().now()
            - self.state_start_time
        ).nanoseconds / 1_000_000_000.0

        if elapsed < self.lane1_settle_time:
            return

        self.state = self.STATE_NORMAL
        self.state_start_time = self.get_clock().now()

        self.get_logger().warn(
            "LANE1 SETTLE DONE"
        )

        # 저장해 둔 두 번째 Change가 있으면
        # lane1을 맞춘 후 두 번째 회피 시작
        if self.pending_second_change:

            self.pending_second_change = False

            self.get_logger().warn(
                "EXECUTING SAVED SECOND CHANGE"
            )

            self.start_lane_change()

    # ======================================================
    # 목표 차선 발행
    # ======================================================

    def publish_target_lane(self, lane_name):

        if lane_name not in ("lane1", "lane2"):
            return

        target_lane_msg = String()
        target_lane_msg.data = lane_name

        self.target_lane_publisher.publish(
            target_lane_msg
        )

        self.get_logger().info(
            f"TARGET LANE: {lane_name}"
        )

    # ======================================================
    # 차량 정지
    # ======================================================

    def stop_vehicle(self):

        self.steering_command = 0
        self.left_speed_command = 0
        self.right_speed_command = 0

    # ======================================================
    # 일반 차선 주행
    # ======================================================

    def normal_lane_driving(self):

        if self.path_data is None:
            self.stop_vehicle()
            return

        if len(self.path_data) < 2:
            self.stop_vehicle()
            return

        if len(self.path_data) >= 10:
            start_point = self.path_data[-10]
        else:
            start_point = self.path_data[0]

        end_point = self.path_data[-1]

        target_slope = (
            DMFL.calculate_slope_between_points(
                start_point,
                end_point
            )
        )

        target_slope_msg = Float32()
        target_slope_msg.data = float(
            target_slope
        )

        self.target_slope_publisher.publish(
            target_slope_msg
        )

        self.left_speed_command = (
            self.normal_speed
        )

        self.right_speed_command = (
            self.normal_speed
        )

        # --------------------------------------------------
        # 왼쪽 방향 조향
        # --------------------------------------------------

        if target_slope < 0:

            if target_slope >= -10:
                self.steering_command = 0

            elif target_slope >= -15:
                self.steering_command = -3

            elif target_slope >= -20:
                self.steering_command = -4

            elif target_slope >= -35:
                self.steering_command = -5

            elif target_slope >= -80:
                self.steering_command = -6

            else:
                self.steering_command = -7

        # --------------------------------------------------
        # 오른쪽 방향 조향
        # --------------------------------------------------

        elif target_slope > 0:

            if target_slope <= 10:
                self.steering_command = 0

            elif target_slope <= 15:
                self.steering_command = 3

            elif target_slope <= 20:
                self.steering_command = 4

            elif target_slope <= 35:
                self.steering_command = 5

            elif target_slope <= 80:
                self.steering_command = 6

            else:
                self.steering_command = 7

        else:
            self.steering_command = 0

    # ======================================================
    # 차량 제어 명령 발행
    # ======================================================

    def publish_motion_command(self):

        motion_command_msg = MotionCommand()

        motion_command_msg.steering = int(
            self.steering_command
        )

        motion_command_msg.left_speed = int(
            self.left_speed_command
        )

        motion_command_msg.right_speed = int(
            self.right_speed_command
        )

        self.control_publisher.publish(
            motion_command_msg
        )


def main(args=None):

    rclpy.init(args=args)

    node = MotionPlanningNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:

        # 종료 전에 정지 명령 발행
        stop_msg = MotionCommand()

        stop_msg.steering = 0
        stop_msg.left_speed = 0
        stop_msg.right_speed = 0

        node.control_publisher.publish(
            stop_msg
        )

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
