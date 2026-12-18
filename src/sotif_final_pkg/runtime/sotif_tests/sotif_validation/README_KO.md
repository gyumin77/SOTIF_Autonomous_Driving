# Gazebo OBSERVE 개발 및 재현

Ubuntu 22.04, ROS 2 Humble, Gazebo Classic 11, 프로젝트 install overlay, Python 3.10, OpenCV, NumPy, CV Bridge, Ultralytics 및 기존 `best.pt`를 사용한다. rosbag2 sqlite3는 원본·조건 적용·전처리 카메라, 검출, 차선, 상태, /clock, /odom, /cmd_vel을 기록한다. V4.6 기준선의 제어 경로는 원본 C다. V4.7과 V4.9에서도 같은 경로가 Gazebo 차량을 제어한다.

## 오프라인 회귀

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
python3 -m pytest -p no:cacheprovider -q \
  sotif_tests/lane_tracking_v43_blackout/test_blackout.py \
  sotif_tests/driving_experiments/tests \
  sotif_tests/driving_experiments/test_auto_3lap.py \
  sotif_tests/driving_experiments/test_gap_v5_offline.py \
  lane_monitor/tests sotif_tests/sotif_validation/test_*.py
python3 -B sotif_tests/lane_tracking_v43_blackout/test_v46.py
python3 -B sotif_tests/lane_tracking_v43_blackout/replay_v46.py \
  --root sotif_tests/lane_tracking_v43_blackout/visual_v44
```

## 3회 고정 OBSERVE 실행

```bash
export ROS_DOMAIN_ID=96 GAZEBO_MASTER_URI=http://127.0.0.1:11396
export ROS_LOCALHOST_ONLY=0
python3 -B -u sotif_tests/sotif_validation/run_observe.py \
  --version v49 --trials 3 --blackout-s 4 \
  --output "validation_results/v49_recheck_$(date -u +%Y%m%dT%H%M%SZ)"
```

기존 전용 `track.world`와 `ego_vehicle`을 사용한다. 실행기는 외부 /cmd_vel 발행 여부와 월드 서비스의 존재를 확인한다. 시도마다 월드를 1회 초기화하고 CASE_6003 설정으로 2바퀴 또는 기존 종료 조건까지 실행한다. 이 환경에서는 호스트 네임스페이스에서 Gazebo 서비스가 응답했다. 각 시도가 끝나면 소유 자식 프로세스만 정리하며 월드는 일시정지 상태가 된다. 동일 도메인과 월드에 고정 횟수 실행기를 한 번에 하나씩 사용한다. bag은 주행 1회당 대략 1–7 GB를 사용했다.

```bash
python3 -B sotif_tests/sotif_validation/summarize_observe.py <batch-directory>
python3 -B sotif_tests/sotif_validation/blackout_video.py <trial-directory> <output.mp4>
```

## 측정과 데이터 흐름

- V4.6 계측기는 보호된 검색 함수와 런타임을 import한다. 프레임에 수신 단조 시각, 카메라 헤더 시각, 콜백 실행 시간, 검색 결과 및 진단을 연결한다. 로그 파일 준비는 실행 시도 디렉터리에서 이루어진다.
- V4.7은 DetectionArray 헤더로 입력을 순서화하고 같은 콜백에서 원본 추출기의 알고리즘을 호출한다. 차단 경계와 검출 차단, 수락은 같은 단조 시간과 단일 ROS 실행기에서 측정한다. 원본 LaneInfo 사본은 차단 중 도착량 계측에 사용한다. /clock의 사용 목적은 촬영 시각의 범위 검증이다.
- V4.9는 V4.7 관찰기에 경계 기하 보정을 추가한다. 양쪽에 분리된 종방향 실제 픽셀 근거가 있을 때 짝을 보정하며, 폭·형상 및 표식 검사와 재획득 판단을 유지한다.
- 독립 평가기는 Gazebo의 평가 전용 /odom 및 사전에 보존한 차량 형상·트랙 정보를 통해 궤적·랩을 계산한다. 시험 영상에 부여한 라벨은 평가기에만 입력한다.
- `guarded_sender_bench.py`는 경로와 명령의 시간 제한을 검증하는 ROS 벤치 송신기다. `/sotif/v47/bench/` 아래에서만 구동하도록 설계했으며 OBSERVE launch의 Gazebo 제어 경로에 연결하지 않았다.
