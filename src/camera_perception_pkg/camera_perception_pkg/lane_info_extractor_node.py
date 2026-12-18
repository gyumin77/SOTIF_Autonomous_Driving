#!/usr/bin/env python3

import cv2
import rclpy

from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    QoSHistoryPolicy,
    QoSDurabilityPolicy,
    QoSReliabilityPolicy,
)

from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import String

from interfaces_pkg.msg import (
    DetectionArray,
    LaneInfo,
    TargetPoint,
)

from .lib import camera_perception_func_lib as CPFL


# ==========================================================
# 토픽 설정
# ==========================================================

# YOLO 객체 검출 결과
SUB_DETECTION_TOPIC_NAME = "detections"

# motion_planner_node가 발행하는 lane1 또는 lane2
SUB_TARGET_LANE_TOPIC_NAME = "target_lane"

# 차선 정보 발행 토픽
PUB_TOPIC_NAME = "yolov8_lane_info"

# ROI 영상 발행 토픽
ROI_IMAGE_TOPIC_NAME = "roi_image"


# ==========================================================
# 기본 설정
# ==========================================================

SHOW_IMAGE = True

# 차량 시작 위치는 lane2
INITIAL_TARGET_LANE = "lane2"


class Yolov8InfoExtractor(Node):

    def __init__(self):
        super().__init__("lane_info_extractor_node")

        # ==================================================
        # ROS 파라미터
        # ==================================================

        self.sub_detection_topic = self.declare_parameter(
            "sub_detection_topic",
            SUB_DETECTION_TOPIC_NAME,
        ).value

        self.sub_target_lane_topic = self.declare_parameter(
            "sub_target_lane_topic",
            SUB_TARGET_LANE_TOPIC_NAME,
        ).value

        self.pub_topic = self.declare_parameter(
            "pub_topic",
            PUB_TOPIC_NAME,
        ).value

        self.show_image = self.declare_parameter(
            "show_image",
            SHOW_IMAGE,
        ).value

        self.target_lane = self.declare_parameter(
            "initial_target_lane",
            INITIAL_TARGET_LANE,
        ).value

        self.cv_bridge = CvBridge()

        # ==================================================
        # QoS 설정
        # ==================================================

        self.qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1,
        )

        # motion_planner_node가 마지막으로 발행한 목표 차선을
        # 늦게 실행되어도 받을 수 있도록 설정
        self.target_lane_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth=1,
        )

        # ==================================================
        # Subscriber
        # ==================================================

        self.detection_subscriber = self.create_subscription(
            DetectionArray,
            self.sub_detection_topic,
            self.yolov8_detections_callback,
            self.qos_profile,
        )

        self.target_lane_subscriber = self.create_subscription(
            String,
            self.sub_target_lane_topic,
            self.target_lane_callback,
            self.target_lane_qos,
        )

        # ==================================================
        # Publisher
        # ==================================================

        self.publisher = self.create_publisher(
            LaneInfo,
            self.pub_topic,
            self.qos_profile,
        )

        self.roi_image_publisher = self.create_publisher(
            Image,
            ROI_IMAGE_TOPIC_NAME,
            self.qos_profile,
        )

        self.get_logger().info(
            f"Lane extractor ready: {self.target_lane}"
        )

    # ======================================================
    # 목표 차선 변경 콜백
    # ======================================================

    def target_lane_callback(self, msg: String):

        lane_name = msg.data.strip()

        if lane_name not in ("lane1", "lane2"):
            return

        if lane_name == self.target_lane:
            return

        self.target_lane = lane_name

        self.get_logger().warn(
            f"TARGET LANE CHANGED: {self.target_lane}"
        )

    # ======================================================
    # YOLO 차선 검출 콜백
    # ======================================================

    def yolov8_detections_callback(
        self,
        detection_msg: DetectionArray,
    ):

        if len(detection_msg.detections) == 0:
            return

        # 현재 목표 차선이 YOLO 결과에 존재하는지 확인
        target_lane_detected = any(
            detection.class_name == self.target_lane
            for detection in detection_msg.detections
        )

        if not target_lane_detected:
            return

        # 기존에는 lane2만 고정으로 처리했지만,
        # 이제 self.target_lane에 따라 lane1 또는 lane2를 처리
        target_lane_edge_image = CPFL.draw_edges(
            detection_msg,
            cls_name=self.target_lane,
            color=255,
        )

        height = target_lane_edge_image.shape[0]
        width = target_lane_edge_image.shape[1]

        # ==================================================
        # Bird View 출력 좌표
        # ==================================================

        dst_mat = [
            [
                round(width * 0.3),
                0,
            ],
            [
                round(width * 0.7),
                0,
            ],
            [
                round(width * 0.7),
                height,
            ],
            [
                round(width * 0.3),
                height,
            ],
        ]

        # ==================================================
        # 현재 카메라 설치 기준 좌표
        # ==================================================

        src_mat = [
            [238, 260],
            [415, 260],
            [575, 475],
            [92, 475],
        ]

        # ==================================================
        # Bird View 변환
        # ==================================================

        target_lane_bird_image = CPFL.bird_convert(
            target_lane_edge_image,
            srcmat=src_mat,
            dstmat=dst_mat,
        )

        # 영상 아래쪽 영역만 차선 계산에 사용
        roi_image = CPFL.roi_rectangle_below(
            target_lane_bird_image,
            cutting_idx=300,
        )

        # ==================================================
        # 영상 표시
        # ==================================================

        if self.show_image:

            cv2.imshow(
                "target_lane_edge_image",
                target_lane_edge_image,
            )

            cv2.imshow(
                "target_lane_bird_img",
                target_lane_bird_image,
            )

            cv2.imshow(
                "roi_img",
                roi_image,
            )

            cv2.waitKey(1)

        # ==================================================
        # ROI 이미지 발행
        # ==================================================

        roi_image = cv2.convertScaleAbs(
            roi_image
        )

        try:

            roi_image_msg = (
                self.cv_bridge.cv2_to_imgmsg(
                    roi_image,
                    encoding="mono8",
                )
            )

            self.roi_image_publisher.publish(
                roi_image_msg
            )

        except Exception as error:

            self.get_logger().error(
                f"ROI image publish failed: {error}"
            )

        # ==================================================
        # 차선 기울기 계산
        # ==================================================

        gradient = CPFL.dominant_gradient(
            roi_image,
            theta_limit=70,
        )

        target_points = []

        # 차선 중심점 3개 계산
        for target_point_y in range(
            20,
            141,
            60,
        ):

            target_point_x = CPFL.get_lane_center(
                roi_image,
                detection_height=target_point_y,
                detection_thickness=10,
                road_gradient=gradient,
                lane_width=300,
            )

            target_point = TargetPoint()

            target_point.target_x = round(
                target_point_x
            )

            target_point.target_y = round(
                target_point_y
            )

            target_points.append(
                target_point
            )

        # ==================================================
        # 차선 정보 발행
        # ==================================================

        lane_info = LaneInfo()

        lane_info.slope = gradient
        lane_info.target_points = target_points

        self.publisher.publish(
            lane_info
        )


def main(args=None):

    rclpy.init(args=args)

    node = Yolov8InfoExtractor()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:

        node.destroy_node()

        cv2.destroyAllWindows()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
