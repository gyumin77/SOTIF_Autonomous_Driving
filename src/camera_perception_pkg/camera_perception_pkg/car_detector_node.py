#!/usr/bin/env python3

import rclpy

from rclpy.node import Node
from rclpy.qos import QoSProfile
from rclpy.qos import QoSHistoryPolicy
from rclpy.qos import QoSDurabilityPolicy
from rclpy.qos import QoSReliabilityPolicy

from std_msgs.msg import Bool
from std_msgs.msg import String
from interfaces_pkg.msg import DetectionArray


# ==========================================================
# 토픽 설정
# ==========================================================

# YOLO 객체 검출 결과를 받는 토픽
SUB_DETECTION_TOPIC_NAME = "detections"

# 차량 감지 결과를 보내는 토픽
PUB_TOPIC_NAME = "yolov8_car_info"

# 시리얼 노드에서 g/s 출발 상태를 보내는 토픽
SUB_START_SIGNAL_TOPIC_NAME = "/parking_enable"


# ==========================================================
# 차량 감지 범위 설정
# ==========================================================

# 화면에서 차량이 통과해야 하는 기준 중심 좌표
CENTER_X_POINT = 340
CENTER_Y_POINT = 190

# 차량 중심 좌표 허용 범위
#
# X 범위:
# 340 - 130 ~ 340 + 130
# 210 ~ 470
#
# Y 범위:
# 190 - 100 ~ 190 + 100
# 90 ~ 290
CENTER_X_OFFSET = 130
CENTER_Y_OFFSET = 100

# Change를 발생시키는 차량 최소 크기
#
# 기존 값 90보다 낮춰서 이동 중인 차량을 더 빨리 감지한다.
THRESHOLD_W_SIZE = 45
THRESHOLD_H_SIZE = 45


# ==========================================================
# 다음 차량 인식 설정
# ==========================================================

# 첫 번째 차량이 범위에서 사라진 상태가
# 5프레임 연속 유지되면 두 번째 차량 감지를 준비한다.
CLEAR_REQUIRED_FRAMES = 5

# 최대 Change 발행 횟수
MAX_CHANGE_COUNT = 2

# 출발 신호를 받은 후 첫 번째 Change를 허용할 때까지의 시간
FIRST_CHANGE_DELAY = 7


class CarDetector(Node):

    def __init__(self):
        super().__init__("car_detector_node")

        # ==================================================
        # ROS 파라미터
        # ==================================================

        self.sub_detection_topic = self.declare_parameter(
            "sub_detection_topic",
            SUB_DETECTION_TOPIC_NAME
        ).value

        self.pub_topic = self.declare_parameter(
            "pub_topic",
            PUB_TOPIC_NAME
        ).value

        self.sub_start_signal_topic = self.declare_parameter(
            "sub_start_signal_topic",
            SUB_START_SIGNAL_TOPIC_NAME
        ).value

        self.first_change_delay = float(
            self.declare_parameter(
                "first_change_delay",
                FIRST_CHANGE_DELAY
            ).value
        )

        self.center_x_point = int(
            self.declare_parameter(
                "center_x_point",
                CENTER_X_POINT
            ).value
        )

        self.center_y_point = int(
            self.declare_parameter(
                "center_y_point",
                CENTER_Y_POINT
            ).value
        )

        self.center_x_offset = int(
            self.declare_parameter(
                "center_x_offset",
                CENTER_X_OFFSET
            ).value
        )

        self.center_y_offset = int(
            self.declare_parameter(
                "center_y_offset",
                CENTER_Y_OFFSET
            ).value
        )

        self.threshold_w_size = int(
            self.declare_parameter(
                "threshold_w_size",
                THRESHOLD_W_SIZE
            ).value
        )

        self.threshold_h_size = int(
            self.declare_parameter(
                "threshold_h_size",
                THRESHOLD_H_SIZE
            ).value
        )

        self.clear_required_frames = int(
            self.declare_parameter(
                "clear_required_frames",
                CLEAR_REQUIRED_FRAMES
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

        # g/s의 마지막 상태를 늦게 실행해도 받을 수 있도록 설정
        self.start_signal_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth=1
        )

        # ==================================================
        # 차량 감지 상태
        # ==================================================

        # 같은 차량에 Change가 반복 발생하는 것을 방지
        self.change_latched = False

        # 차량이 감지 범위에서 사라진 연속 프레임 수
        self.clear_frame_count = 0

        # 현재까지 Change를 발행한 횟수
        self.change_count = 0

        # 출발 신호 상태
        self.start_signal_received = False
        self.start_signal_time = None

        # ==================================================
        # Subscriber
        # ==================================================

        # 이미지 토픽과 동기화하지 않고
        # YOLO 검출 결과가 들어오는 즉시 처리한다.
        self.detection_subscriber = self.create_subscription(
            DetectionArray,
            self.sub_detection_topic,
            self.detection_callback,
            self.qos_profile
        )

        self.start_signal_subscriber = self.create_subscription(
            Bool,
            self.sub_start_signal_topic,
            self.start_signal_callback,
            self.start_signal_qos
        )

        # ==================================================
        # Publisher
        # ==================================================

        self.publisher = self.create_publisher(
            String,
            self.pub_topic,
            self.qos_profile
        )

        self.get_logger().info(
            "Car detector ready"
        )

        self.get_logger().info(
            f"First Change enabled "
            f"{self.first_change_delay:.1f} seconds "
            f"after start signal"
        )

        self.get_logger().info(
            f"Detection X range: "
            f"{self.center_x_point - self.center_x_offset}"
            f" ~ "
            f"{self.center_x_point + self.center_x_offset}"
        )

        self.get_logger().info(
            f"Detection Y range: "
            f"{self.center_y_point - self.center_y_offset}"
            f" ~ "
            f"{self.center_y_point + self.center_y_offset}"
        )

        self.get_logger().info(
            f"Minimum vehicle size: "
            f"{self.threshold_w_size} x "
            f"{self.threshold_h_size}"
        )

    # ======================================================
    # 출발 신호 콜백
    # ======================================================

    def start_signal_callback(self, msg: Bool):

        # g 입력: True
        if msg.data:

            # False -> True로 바뀐 최초 순간만 출발 시간으로 저장
            if not self.start_signal_received:
                self.start_signal_received = True
                self.start_signal_time = self.get_clock().now()

                # 새 출발이므로 차량 감지 상태 전체 초기화
                self.change_latched = False
                self.clear_frame_count = 0
                self.change_count = 0

                self.get_logger().warn(
                    f"START SIGNAL RECEIVED: "
                    f"first Change after "
                    f"{self.first_change_delay:.1f} seconds"
                )

        # s 입력 또는 초기 정지 상태: False
        else:
            self.start_signal_received = False
            self.start_signal_time = None

            # 다음 출발을 위해 감지 상태 전체 초기화
            self.change_latched = False
            self.clear_frame_count = 0
            self.change_count = 0

            self.get_logger().warn(
                "START SIGNAL OFF: car detection reset"
            )

    # ======================================================
    # YOLO 차량 검출 콜백
    # ======================================================

    def detection_callback(self, detection_msg):

        # 출발 신호를 받기 전에는 Change를 발행하지 않는다.
        if (
            not self.start_signal_received
            or self.start_signal_time is None
        ):
            self.publish_none()
            return

        # 첫 번째 Change가 아직 발행되지 않았다면
        # 출발 신호 후 5초 동안 차량 검출 결과를 무시한다.
        if self.change_count == 0:
            elapsed_from_start = (
                self.get_clock().now()
                - self.start_signal_time
            ).nanoseconds / 1_000_000_000.0

            if elapsed_from_start < self.first_change_delay:
                self.publish_none()
                return

        selected_car = None
        selected_area = 0.0

        # --------------------------------------------------
        # 조건을 만족하는 차량 검색
        # --------------------------------------------------

        for detection in detection_msg.detections:

            # 차량 클래스만 사용
            if detection.class_name != "car":
                continue

            bbox = detection.bbox

            center_x = float(
                bbox.center.position.x
            )

            center_y = float(
                bbox.center.position.y
            )

            width = float(
                bbox.size.x
            )

            height = float(
                bbox.size.y
            )

            # 차량 중심 X가 감지 범위 안인지 확인
            x_inside = (
                self.center_x_point - self.center_x_offset
                <= center_x
                <= self.center_x_point + self.center_x_offset
            )

            # 차량 중심 Y가 감지 범위 안인지 확인
            y_inside = (
                self.center_y_point - self.center_y_offset
                <= center_y
                <= self.center_y_point + self.center_y_offset
            )

            # 차량 크기가 최소 크기 이상인지 확인
            size_ready = (
                width >= self.threshold_w_size
                and height >= self.threshold_h_size
            )

            if not x_inside:
                continue

            if not y_inside:
                continue

            if not size_ready:
                continue

            area = width * height

            # 여러 차량이 조건을 만족하면
            # 화면에서 가장 크게 보이는 차량을 선택
            if area > selected_area:
                selected_area = area
                selected_car = detection

        # --------------------------------------------------
        # 차량이 조건을 만족한 경우
        # --------------------------------------------------

        if selected_car is not None:

            # 차량이 보이므로 사라진 프레임 수 초기화
            self.clear_frame_count = 0

            # 이미 두 번 Change를 발행했다면 추가 발행 안 함
            if self.change_count >= MAX_CHANGE_COUNT:
                self.publish_none()
                return

            # 현재 차량에 아직 Change를 발행하지 않았다면 실행
            if not self.change_latched:

                bbox = selected_car.bbox

                center_x = float(
                    bbox.center.position.x
                )

                center_y = float(
                    bbox.center.position.y
                )

                width = float(
                    bbox.size.x
                )

                height = float(
                    bbox.size.y
                )

                change_msg = String()
                change_msg.data = "Change"

                self.publisher.publish(
                    change_msg
                )

                # 같은 차량에 다시 Change가 발생하지 않도록 잠금
                self.change_latched = True

                self.change_count += 1

                self.get_logger().warn(
                    f"CHANGE {self.change_count}/2: "
                    f"center=({center_x:.0f}, {center_y:.0f}), "
                    f"size=({width:.0f}, {height:.0f})"
                )

            else:
                # 같은 차량이 계속 화면에 있으면 None 발행
                self.publish_none()

        # --------------------------------------------------
        # 조건을 만족하는 차량이 없는 경우
        # --------------------------------------------------

        else:

            self.publish_none()

            # 이전 차량에서 Change를 발행한 상태인 경우
            if self.change_latched:

                self.clear_frame_count += 1

                # 차량이 일정 프레임 동안 사라지면
                # 다음 차량을 감지할 수 있도록 잠금 해제
                if (
                    self.clear_frame_count
                    >= self.clear_required_frames
                ):

                    self.change_latched = False
                    self.clear_frame_count = 0

                    if self.change_count < MAX_CHANGE_COUNT:
                        self.get_logger().info(
                            "READY FOR NEXT VEHICLE"
                        )

    # ======================================================
    # None 메시지 발행
    # ======================================================

    def publish_none(self):

        none_msg = String()
        none_msg.data = "None"

        self.publisher.publish(
            none_msg
        )


def main(args=None):

    rclpy.init(args=args)

    node = CarDetector()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
