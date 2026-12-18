# SOTIF 카메라 필터 570조건 — 상·중·하 × 좌·중·우 역광

기존 `camera_filter_210`의 정상 작동 구조인 **Gazebo 전방 카메라 → 전용 필터 노드 → 기존 YOLO/경로계획/차량 제어**를 보존합니다. 별도 YOLO Worker나 200ms Guard를 추가하지 않습니다.

## 설계

- 조도 10단계: 30,40,50,60,70,80,90,100,120,140% (실제 lux 측정치가 아닌 영상 gain)
- 조명 색상 3종: white, yellow, cool_white
- 역광: 없음 1 + 수직 위치(top/middle/bottom) × 수평 위치(left/center/right) × 강도(35%/70%) = 19
- **10×3×19=570조건**, 조건당 최대 3바퀴 = 1710바퀴
- 그림자 시험 미포함. 역광은 태양의 물리 방향이 아닌 **영상 내 2D 가우시안 밝은 영역의 중심 위치**입니다.

| 위치 | 왼쪽 | 중앙 | 오른쪽 |
|---|---|---|---|
| 상단 | top/left | top/center | top/right |
| 중단 | middle/left | middle/center | middle/right |
| 하단 | bottom/left | bottom/center | bottom/right |

기존 210개 `CASE_XXXX` ID 및 `top` 위치의 기존 출력은 유지합니다. 새로 추가한 360개는 `CASE_6000`~`CASE_6359`입니다. 기존 `CASE_0799`은 그대로 조도 70%/white/역광 없음입니다. 새 컬럼 `glare_row`가 추가되고 `glare_side`는 좌·중·우를 표시합니다.

중심 위치 비율 (영상 원점은 좌상단): X=0.25/0.50/0.75, Y=0.20/0.50/0.80. 기존 top Y=0.20의 영상 모델과 가우시안 폭은 변경하지 않았습니다. 이미지 처리 속도는 호스트에서 다시 측정해야 하며 ROS FPS 보장과 별개입니다.

## 설치 (한글 다운로드 폴더)

```bash
cd ~/AI_driving
unzip -n ~/다운로드/SOTIF_570_BATCH.zip -d ~/AI_driving
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=96
export GAZEBO_MASTER_URI=http://127.0.0.1:11396
/usr/bin/python3 sotif_tests/camera_filter_570/check_install.py
/usr/bin/python3 sotif_tests/camera_filter_570/test_570.py
/usr/bin/python3 sotif_tests/camera_filter_570/test_filter_offline.py --benchmark
/usr/bin/python3 sotif_tests/camera_filter_570/run_three_laps.py plan --mode full
```

`plan`에서 `conditions: 570`, `max_planned_laps: 1710`이 나와야 합니다.

## 특정 조건 1개만 먼저 검증

기존 완주 확인 조건:

```bash
/usr/bin/python3 sotif_tests/camera_filter_570/run_three_laps.py run --case-id CASE_0799 \
 --force-sidecar-baseline --confirm-world-reset \
 --output "$PWD/sotif_tests/camera_filter_570/check_0799_$(date +%Y%m%d_%H%M%S)"
```

신규 위치 예시: `CASE_6146` = 조도 70% / white / 중단·중앙 / 역광 35%, `CASE_6155` = 조도 70% / white / 하단·오른쪽 / 역광 70%. `--case-id`로 하나씩 시험할 수 있습니다.

## 전체 570조건 자동 실험

Gazebo 실행 중이어야 하며, 기존 자율주행 노드와 수동 제어 노드는 종료되어 있어야 합니다. 다른 실험이 없는 전용 시뮬레이터에서만 실행하세요.

```bash
cd ~/AI_driving
set -o pipefail
ROOT="$PWD/sotif_tests/camera_filter_570/results_570_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$ROOT"
/usr/bin/python3 -u sotif_tests/camera_filter_570/run_three_laps.py run \
 --mode full --force-sidecar-baseline --confirm-world-reset \
 --case-wall-timeout 900 --motion-wait 50 --output "$ROOT" 2>&1 | tee "$ROOT/terminal.log"
/usr/bin/python3 sotif_tests/camera_filter_570/report_570.py --results "$ROOT"
```

- 매 조건 시작점에서 정확히 한 번 reset 후 3바퀴 연속 주행, 또는 네 바퀴 모두 차로 밖이면 중단.
- 저조도에서 이동이 없으면 `DRIVING_FAILURE`로 기록하고 다음 조건으로 진행.
- 카메라나 구동 노드 조기 종료/프레임 완전 정지는 `INVALID_SETUP`으로 기록하고 배치 중단.
- 사용자 Ctrl+C 중단 시 기존 결과는 저장되며, `--start-case CASE_XXXX --output "$ROOT"`로 별도 실행 세션으로 재개.
- 결과 `summary_570.csv`, `summary_570.json`과 각 케이스 `case_result.json`.
- 차선 경계 지도 `UNREVIEWED`이므로 `FOUR_WHEELS_OUT`은 임시 판정.
- 테스트는 ROS2/Gazebo 시뮬레이션 전용이며 실차에서 사용하면 안 됩니다.
