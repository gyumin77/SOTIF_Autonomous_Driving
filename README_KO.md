# SOTIF 최종 ROS2 워크스페이스 (Gazebo 전용)

기존 ROS2 패키지 5개와 최종 시험에서 사용한 환경 필터, Adaptive Gamma + CLAHE,
YOLO, R7 통합 제어기, 명령 Guard를 보존한다. 기존 src는 수정하지 않는다.
새 `sotif_final_pkg`는 원본 코드 복사본과 ROS2 실행 어댑터, 통합 launch를 포함한다.
R7 정상/예측 조향 계산은 기존 통합 제어 노드 내부에 그대로 보존한다.
기존 5개 패키지의 자율주행 launch와 최종 launch를 동시에 실행하지 않는다.

## 환경
Ubuntu 22.04 / ROS2 Humble / Gazebo Classic 11 / 기존 YOLO 환경.
원본 프로젝트의 Python 의존성(ultralytics, torch 등)과 모델을 사용한다.
새 가상환경 설치나 의존성 버전 변경은 하지 않는다.
ROS_DOMAIN_ID=96, GAZEBO_MASTER_URI=http://127.0.0.1:11396.
ROS_LOCALHOST_ONLY=0. Gazebo 전용이며 실제 차량에 사용하지 않는다.

## 실행
```bash
cd ~/AI_driving_final
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
export ROS_DOMAIN_ID=96
export ROS_LOCALHOST_ONLY=0
export GAZEBO_MASTER_URI=http://127.0.0.1:11396
```
Gazebo 트랙 실행:
```bash
ros2 launch gazebo_ros gazebo.launch.py world:="$PWD/src/simulation_pkg/worlds/track.world" gui:=true
```
새 터미널에서 위 환경 설정 후 직접 차량 스폰:
```bash
ros2 run simulation_pkg load_ego_car_node
```
새 터미널에서 환경 설정 후 (기존 YOLO 가상환경을 사용한다면)
```bash
export R7_YOLO_PYTHON="$HOME/AI_driving/.venv-gpu/bin/python"
ros2 launch sotif_final_pkg final_driving.launch.py case_id:=CASE_2931 device:=auto
```
`R7_YOLO_PYTHON`은 실제로 ROS2와 YOLO가 함께 import되는 인터프리터 경로를 지정해야 한다.
해당 가상환경이 없으면 변수를 unset하고 기존 select_yolo 자동 탐색을 사용한다.
환경 필터 없이 실행: `case_id:=RAW`. CASE_3193/CASE_2794 등은 기존 570 카탈로그를 확인한다.
`r7_control:=false`는 기록 전용 R7이며 기존 실험 A/B와 동일한 주행 스택을 의미하지 않는다.
Ctrl+C 후 차량 정지, 프로세스 종료 및 /cmd_vel 발행자 해제를 확인한다.

## 구성 및 토픽
- environment_filter_node: 원본 filter_camera.py, /camera/image_raw → /sotif/camera/image_raw (RAW 시 생략)
- adaptive_gamma_node: 원본 camera_adaptive_node.py, 필터 영상 → /sotif/adaptive_gamma/enhanced_image_raw
- yolo_lane_node: 원본 모델 / 원본 YOLO lifecycle, 보정 영상 → /detections
- lane_maintenance_node: 정상/예측 조향 계산, R7 경로 저장·추적, /detections 및 보정 영상 → /sotif/r7_manual/command_requested
- command_guard_node: 요청 유효성 검사 및 SIM_HOLD_LAST 정책 → /cmd_vel

통합 launch는 기존 run_suite 감독 로직을 사용하여 실제 ROS2 노드 5개(또는 RAW 4개)를 실행한다.
개별 노드는 `ros2 run sotif_final_pkg <위 실행명>`으로 노출하지만, 정상 주행은 통합 launch로 시작한다.
개별 실행은 원본 CLI 및 토픽 충돌에 주의한다.
`ros2 node list`, `ros2 topic info /cmd_vel -v`로 확인한다.

## 검증과 한계
manifest.json에 원본 파일 SHA-256을 보존한다. 재시험 campaign.json에서 확인된 7개 해시가
현재 로컬 소스와 일치하는지 확인하고, 기본값은 불일치 시 중단한다.
감마/필터/모델의 과거 해시는 제공된 campaign에 없으므로 현재 파일의 해시만 기록한다.
원본 알고리즘 수정 없이 패키징했으나 새 환경에서 colcon 및 ROS/Gazebo 통합시험은 필요하다.
설치된 원래 CPFL과 src CPFL의 해시 차이도 확인한다. 차이가 있으면 실행 결과의 동일성을 보장할 수 없다.
기존 570개 시험 runner와 평가 결과는 주행 launch와 분리한다.
이 워크스페이스는 주행 실행용이며 자동 570조건 시험은 기존 프로젝트에서 유지한다.
기존 91.40%는 최초 정책과 후속 정책 및 추가 재시험을 합친 누적 값으로, 이 단일 launch의 재현 성능을 보장하지 않는다.

## 최종 패키징 보완
- 캐시가 아닌 원본 .pyc 라이브러리를 포함한다.
- 통합 launch가 자율주행 자식 프로세스에 ROS_DOMAIN_ID=96,
  ROS_LOCALHOST_ONLY=0, GAZEBO_MASTER_URI=http://127.0.0.1:11396을 전달한다.
- 별도로 실행하는 Gazebo 및 차량 스폰 터미널에도 같은 환경 변수를 설정해야 한다.
- 기본 장치는 cuda:0이며 GPU 인터프리터는 R7_YOLO_PYTHON 또는
  yolo_python:=/path/to/venv/bin/python 을 우선 사용한다.
  지정하지 않으면 기존 AI_driving_final 또는 AI_driving의 .venv-gpu를 탐색한다.
- 가상환경은 ZIP에 포함되지 않는다. 대상 Ubuntu PC의 ROS2 Humble 및
  CUDA/YOLO 의존성이 준비되어 있어야 한다.
- 필터, Adaptive Gamma + CLAHE, YOLO 및 R7 제어 알고리즘은 변경하지 않았다.
- 실제 ROS2/Gazebo 주행 검증은 사용자의 PC에서 진행한다.
