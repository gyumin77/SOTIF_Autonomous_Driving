from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():

    model_arg = DeclareLaunchArgument(
        'model',
        default_value='/home/floodmin/autonomous/AI_driving/best2.pt'
    )

    device_arg = DeclareLaunchArgument(
        'device',
        default_value='cuda:0'
    )

    threshold_arg = DeclareLaunchArgument(
        'threshold',
        default_value='0.08'
    )

    # 1. 카메라 영상 발행
    image_publisher_node = Node(
        package='camera_perception_pkg',
        executable='image_publisher_node',
        name='image_publisher_node',
        output='screen',
        emulate_tty=True,
        parameters=[
            {
                'cam_num': 1,
                'logger': True
            }
        ]
    )

    # 2. YOLOv8
    yolov8_node = TimerAction(
        period=1.0,
        actions=[
            Node(
                package='camera_perception_pkg',
                executable='yolov8_node',
                name='yolov8_node',
                output='screen',
                emulate_tty=True,
                parameters=[
                    {
                        'model': LaunchConfiguration('model'),
                        'device': LaunchConfiguration('device'),
                        'threshold': ParameterValue(
                            LaunchConfiguration('threshold'),
                            value_type=float
                        )
                    }
                ]
            )
        ]
    )

    # 3. 차선 정보 추출
    lane_info_extractor_node = TimerAction(
        period=3.0,
        actions=[
            Node(
                package='camera_perception_pkg',
                executable='lane_info_extractor_node',
                name='lane_info_extractor_node',
                output='screen',
                emulate_tty=True
            )
        ]
    )

    # 4. 경로 생성
    path_planner_node = TimerAction(
        period=4.0,
        actions=[
            Node(
                package='decision_making_pkg',
                executable='path_planner_node',
                name='path_planner_node',
                output='screen',
                emulate_tty=True
            )
        ]
    )

    # 5. 조향 및 속도 결정
    motion_planner_node = TimerAction(
        period=5.0,
        actions=[
            Node(
                package='decision_making_pkg',
                executable='motion_planner_node',
                name='motion_planner_node',
                output='screen',
                emulate_tty=True
            )
        ]
    )

    # 6. 차량 시리얼 명령 전송
    serial_sender_node = TimerAction(
        period=6.0,
        actions=[
            Node(
                package='serial_communication_pkg',
                executable='serial_sender_node',
                name='serial_sender_node',
                output='screen',
                emulate_tty=True
            )
        ]
    )

    return LaunchDescription([
        model_arg,
        device_arg,
        threshold_arg,

        image_publisher_node,
        yolov8_node,
        lane_info_extractor_node,
        path_planner_node,
        motion_planner_node,
        serial_sender_node
    ])
