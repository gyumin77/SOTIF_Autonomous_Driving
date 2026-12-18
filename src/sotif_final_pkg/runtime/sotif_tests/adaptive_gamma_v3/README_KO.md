# SOTIF V3 — Adaptive Gamma + CLAHE 검증 및 4개 구성 비교

## 확정된 새 시험 프로토콜

**조건 하나(CASE)마다: 2바퀴 연속 완주를 1회 달성하면 성공. 최대 3회 시도(첫 시도 1번 + 실패할 때 재시도 최대 2번).**각 시도는 차량/월드를 새로 초기화하는 *독립 실행*이며, 한 시도 도중 바퀴 사이에는 초기화하지 않는다. 1차에 성공하면 2·3차는 수행하지 않는다. 1·2차가 실패하고 3차가 성공해도 최종 성공, 3차까지 실패하면 최종 실패이다.

| 구성 키 | 비교 대상 | Optical Flow 차선 유지 | 
|---|---|---|
| `filter_only` | A. 원본 환경 필터 + YOLO / 기존 주행 | X |
| `fixed_gamma_clahe` | B. 필터 + 고정 Gamma 1.8 + CLAHE | X |
| `adaptive_gamma_clahe` | C. 필터 + Adaptive Gamma + CLAHE | X |
| `adaptive_gamma_lane_v3` | D. 필터 + Adaptive Gamma + CLAHE + LK/RANSAC 차선 추적 | O |

A 대비 B/C/D 세 개선안을 비교하는 **총 4그룹**이다. 네 그룹은 같은 570 CASE, 같은 시험 규칙과 제한시간, 같은 초기 위치를 사용해야 한다. 2026년 기존 3바퀴/1회 자료(381/570, 401/570)는 배경 자료일 뿐, **새 2바퀴/최대 3회 성과와 같은 그래프에서 수치를 직접 비교하지 않는다**.

## Adaptive Gamma 설계 (실험 후보)

- 필터가 적용된 **실제 카메라 프레임**의 하단 중앙 ROI(세로 58~92%, 가로 12~88%)의 그레이스케일 밝기 P50을 관찰한다.
- P50 ≤ 45: gamma=1.8; P50 ≥ 110: gamma=1.0; 그 사이는 연속 선형 보간. 이 값은 검증된 최적값이 아닌 **검증용 시작값**이다.
- gamma 지수 관례: 밝기 출력 = 255 × (입력 / 255)^(1/gamma).
- 시간 평활화 EMA 0.25, 프레임당 gamma 변화량 상한 0.12, 그다음 LAB-L CLAHE(clipLimit 2.0, grid 8x8).
- 강한 역광의 영향 감소를 위해 화면 전체가 아니라 도로 ROI를 활용한다. 조도 정답값, IMU, Gazebo 정답 위치는 보정기에 쓰지 않는다.
- AGCWD 논문 복제가 아니라 **ROI 밝기 기반 제어기의 자체 구현**이다. 색상·역광별 오검출 위험과 개선 여부를 반드시 실제 실험으로 검증한다.
- D 구성의 LK Optical Flow + RANSAC 추적은 기존 V2 기반 카메라 전용 코드다. Gazebo 성능은 아직 미검증이며, 보완 기능으로서 최후의 안전 정지를 유지한다.

## 0. 설치와 사전 검사

아래 ZIP을 다운로드 폴더에서 설치한다. 기존 코드 파일은 덮어쓰지 않는다.

```bash
cd ~/AI_driving
unzip -n "$(xdg-user-dir DOWNLOAD)/SOTIF_ADAPTIVE_GAMMA_2LAP_3ATTEMPT.zip" -d ~/AI_driving
/usr/bin/python3 sotif_tests/adaptive_gamma_v3/test_adaptive.py
/usr/bin/python3 sotif_tests/adaptive_gamma_v3/test_protocol.py
/usr/bin/python3 sotif_tests/adaptive_gamma_v3/make_profiles.py
```

**의존성:** 기존 프로젝트의 `sotif_tests/camera_filter_570/`(원본 테스트 코드, profile_final.json, cases_570.csv), `sotif_tests/gamma_only_ablation/`(고정 Gamma-only launch), ROS 2 Humble, gazebo, best.pt. 기존 설치된 것 그대로 사용한다. 새 프로파일만 `sotif_tests/adaptive_gamma_v3/profiles/`에 생성한다.

## 1. Adaptive Gamma 효과의 오프라인 확인 (Gazebo 실행 불필요)

기존 진단 사진 폴더가 `sotif_tests/lane_prediction_fallback/diagnostics/CASE_3195_20261128_144008`에 있을 때.
**참고:** 해당 CASE_3195의 저장된 13장에서는 밝기 P50이 낮아 Adaptive Gamma = 1.8로 선택되어 고정 Gamma와 같았다. 적응 효과 확인에는 위 파일럿의 중·고조도 조건이 중요하다.

```bash
cd ~/AI_driving
/usr/bin/python3 sotif_tests/adaptive_gamma_v3/preview_gamma.py \
 --input "$PWD/sotif_tests/lane_prediction_fallback/diagnostics/CASE_3195_20261128_144008" \
 --output "$PWD/sotif_tests/adaptive_gamma_v3/preview_results"

./.venv-gpu/bin/python sotif_tests/adaptive_gamma_v3/offline_yolo_compare.py \
 --input "$PWD/sotif_tests/lane_prediction_fallback/diagnostics/CASE_3195_20261128_144008" \
 --model "$PWD/best.pt" --device cpu \
 --output "$PWD/sotif_tests/adaptive_gamma_v3/offline_results"
```

생성: `preview_three_methods.jpg`, `gamma_per_frame.csv`, `offline_per_frame.csv`, `offline_summary.json`. YOLO 모델로 실험한 결과는 **실행 후에만** 채워진다. 원본 조건/고정 감마/적응 감마 모두 같은 정지 직전 영상 13장으로 비교하므로 *해당 구간의 진단 결과*이며 실제 주행 완주를 보장하지 않는다.

## 2. B vs C 동일 조건 파일럿: 7개 조건 × 최대 3회

실행 전 다른 자율주행 스택을 종료하고 Gazebo를 준비한다.

```bash
cd ~/AI_driving
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=96
export GAZEBO_MASTER_URI=http://127.0.0.1:11396

RUNNER="$PWD/sotif_tests/adaptive_gamma_v3/batch_two_laps.py"
IDS="$PWD/sotif_tests/adaptive_gamma_v3/pilot_cases.txt"
ROOT="$PWD/sotif_tests/adaptive_gamma_v3/results_pilot_C_$(date +%Y%m%d_%H%M%S)"

/usr/bin/python3 "$RUNNER" plan --variant adaptive_gamma_clahe --ids-file "$IDS"
/usr/bin/python3 -u "$RUNNER" run --variant adaptive_gamma_clahe \
 --ids-file "$IDS" --case-wall-timeout 300 --stuck-timeout 20 \
 --motion-wait 50 --confirm-world-reset --output "$ROOT" \
 2>&1 | tee "${ROOT}_terminal.log"
```

**비교 필수:** 위 코드에서 `--variant adaptive_gamma_clahe`를 `--variant fixed_gamma_clahe`로 바꾸고 **서로 다른 ROOT에** B도 같은 7개 CASE를 시험한다. 먼저 B→C 순서 또는 C→B 순서 중 하나를 기록하고 중복 주행 스택 없이 순차 실행한다. 기존 3바퀴 570결과를 이 2바퀴 실험의 B 데이터로 대체하면 안 된다.

**주의:** `--max-retries 2`, `--target-successes 1`이 실행기의 기본이자 고정 프로토콜이다. `plan` 출력에 `per_attempt_laps: 2`, `max_attempts: 3`, `target_successful_attempts: 1`이 나타나는지 반드시 확인한다.

파일럿 CASE는 **7개**: `CASE_1996`(정상), `CASE_3195`와 `CASE_6003`(저조도), `CASE_6015`(Yellow), `CASE_6027`(Cool White 저조도), `CASE_1066`(70% Cool White, 고정 Gamma 성능 감소), `CASE_2263`(100% Cool White, 고정 Gamma 성능 감소). 기존 데이터에서 추린 대표 사례일 뿐 효과 검증 완료를 의미하지 않는다.

시험 중 `EXPIRED`·정체 발생 시 20초간 0.3m 이상 진행하지 못하면 `INCOMPLETE`로 기록해 다음 시도로 이동한다. 실제 차선 추적 D는 별도 파일럿 후에만 대규모 실행한다.

## 3. 네 구성별 570 CASE 비교 (파일럿 통과 후)

각 ARM을 **동시에 실행하지 말고 순차 실행**한다. 서로 다른 결과 ROOT를 사용한다.

```bash
cd ~/AI_driving
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=96
export GAZEBO_MASTER_URI=http://127.0.0.1:11396

ARM=adaptive_gamma_clahe  # filter_only / fixed_gamma_clahe / adaptive_gamma_clahe / adaptive_gamma_lane_v3
ROOT="$PWD/sotif_tests/adaptive_gamma_v3/results_${ARM}_$(date +%Y%m%d_%H%M%S)"
/usr/bin/python3 -u sotif_tests/adaptive_gamma_v3/batch_two_laps.py run \
 --variant "$ARM" --case-wall-timeout 300 --stuck-timeout 20 \
 --motion-wait 50 --confirm-world-reset --output "$ROOT" \
 2>&1 | tee "${ROOT}_terminal.log"
```

단일 CASE 확인 시 `--case-id CASE_1996`, 진행 단계별 5개 조건 시 `--ids-file "$IDS"` 사용. 각 CASE는 최대 세 번 시도하고 성공 시 즉시 종료하므로 570 조건에서 최대 1710개 주행 실행이다. 실행 중 모든 정상 완료 시도는 `attempts.csv`에 추가 기록된다. 동일 ROOT로 재실행하면 기록된 시도는 다시 실행하지 않는다. **진행 중 멈춘 시도는 폴더를 임의로 지우거나 덮어쓰지 말고 로그를 확인**해야 한다.

## 4. 발표용 결과 집계

4그룹 각각의 결과 ROOT를 기록한 뒤:

```bash
/usr/bin/python3 sotif_tests/adaptive_gamma_v3/compare_arms.py \
 --filter-only "/path/to/ROOT_A" \
 --fixed-gamma-clahe "/path/to/ROOT_B" \
 --adaptive-gamma-clahe "/path/to/ROOT_C" \
 --adaptive-gamma-lane-v3 "/path/to/ROOT_D" \
 --output "$PWD/sotif_tests/adaptive_gamma_v3/presentation_report"
```

`presentation_summary.csv`, `presentation_by_environment.csv`, `paired_cases.csv`, `presentation_summary.json` 생성. CASE 집합·시도 규칙·정체/시간 제한이 다르면 집계 오류로 중단된다.

**발표 주 지표:** 570개 중 **3회 이내 2바퀴 완주한 조건 수와 비율**, 보조 지표: **첫 시도 완주율**, 성공까지 시도 횟수, 잠정 `FOUR_WHEELS_OUT`, `INCOMPLETE`, `DRIVING_FAILURE`. Gamma의 ROI 밝기·선택값·처리 지연은 `driving_stack.log`의 `ADAPTIVE_METRIC` 기록으로 제시한다. D에서는 `TRACKING/PREDICTIVE/EXPIRED` 상태 로그까지 기록해 실제 사용 여부를 구분한다.

**주의:** `FOUR_WHEELS_OUT`은 lane_map_reviewed=false인 동안 잠정 판정이다. 재시도 실패를 완주로 계산하지 않는다. 과거 3바퀴 기록은 새 2바퀴 규칙으로 환산하지 않는다.

## 5. 발표용 자동 그래프

4그룹 비교표를 만든 이후에만 실행한다. (matplotlib은 그래프 출력 때만 필요.)

```bash
/usr/bin/python3 sotif_tests/adaptive_gamma_v3/make_presentation_charts.py \
 --report "$PWD/sotif_tests/adaptive_gamma_v3/presentation_report"
```

생성: `chart_overall_success.png`, `chart_by_color.png`, `chart_by_brightness.png`.
처음 시험의 성공률과 3번 이내 성공률을 같이 표시하고, A/B/C/D는 같은 시험 기준으로 측정한 수치만 사용한다.
