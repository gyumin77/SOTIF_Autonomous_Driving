# SOTIF 환경 필터 570조건 + Adaptive Gamma + R7

기존 camera_filter_retry_131 패키지의 CASE 단위 run/report/resume 방식과 기존 run_three_laps.py 평가기를 재사용한다. 기존 사례 카탈로그를 새로 생성하거나 과거 시험 결과를 변경하지 않는다. 각 CASE에서 동일 초기 위치로 world reset 후 연속 3바퀴를 시험한다. 570개 조건 × 연속 3바퀴, 최대 1710바퀴(독립 3회 반복 아님). 사용자가 직접 트랙과 원본 Prius를 스폰해야 하며, 실행기는 새 Gazebo나 차량을 만들지 않는다.

## 설치 / 실행
Ubuntu 브라우저에서 ZIP 다운로드 후:

```bash
cd ~/AI_driving
unzip -n "$(xdg-user-dir DOWNLOAD)/camera_filter_r7_570.zip" -d ~/AI_driving
```

필수 현지 파일: 원본 `sotif_tests/camera_filter_570/{run_three_laps.py,profile_final.json,cases_570.csv,filter_camera.py}`, `sotif_tests/adaptive_gamma_v3/camera_adaptive_node.py`, `sotif_tests/sotif_validation/d2_r7/{r7_core.py,r7_shadow.py}`, `best.pt`, ROS2 설치 및 Gazebo 환경. ZIP에는 원본 현지 파일을 덮어쓰지 않는다.

```bash
cd ~/AI_driving
bash sotif_tests/camera_filter_r7_570/run.sh plan --limit 3
ROOT="$PWD/sotif_tests/camera_filter_r7_570/results_r7_$(date +%Y%m%d_%H%M%S)"
bash sotif_tests/camera_filter_r7_570/run.sh run --confirm-world-reset --limit 3 --output "$ROOT"
# 위 파일럿의 결과와 R7 실제 출력 확인 후 같은 ROOT로 이어서:
bash sotif_tests/camera_filter_r7_570/run.sh run --confirm-world-reset --output "$ROOT"
bash sotif_tests/camera_filter_r7_570/run.sh report --output "$ROOT"
```

단일 조건은 `run --case-id CASE_1996 --confirm-world-reset --output "$ROOT"`로 실행. `--shadow`는 R7을 기록 전용으로 시험한다(별도 결과 폴더 필요). 기본은 Gazebo 전용 실험적 R7 제어. 기존 CUDA 환경 자동 탐색; 필요 시 `R7_YOLO_PYTHON=/path/to/existing/venv/bin/python` 지정. `--device cuda:0`은 CUDA가 실제 사용 가능해야 한다. 이전 자율주행 노드들은 먼저 정상 종료해야 한다. Ctrl+C 시 기존 평가기에 종료를 요청하며, 차량 정지 및 프로세스 정리를 확인한다.

## 변경 내용과 한계
- 새 profile_r7.json은 기존 프로필 복제 후 stack launch만 교체하고 중복 노드 검사 항목을 추가한다. 실제 원본 runner는 사용자 PC에 있고 제공 ZIP에는 없어서 launch 호환 및 실제 초기화/3바퀴 실행은 미검증이다. profile 경로 및 CLI 호환 검사를 실시하며 오류 시 중단한다.
- 환경 필터는 기존 3바퀴 runner가 실행한다. 새 스택은 필터를 중복 실행하지 않고 Adaptive Gamma + CLAHE → 원본 YOLO(best.pt) → R7/원본 계산식 → 독립 명령 guard를 실행한다. 원본 5개 노드를 각각 그대로 실행하는 것은 아니며 앞서 만든 원본 계산식 통합 제어기를 재사용한다. 정상 차선 좌표 계산에 R7 하단 지원 검사도 적용하므로 기존 제어기의 실패 동작과는 다르다.
- 정상 및 R7 유효 제어 목표 속도: 원본 225/255×5 = 4.4118 m/s. 고속 R7 추적 실패가 있었으므로 검증 완료가 아니다. 소스 유효 시간 0.28 s, 명령 watchdog 0.18 s를 그대로 유지한다. 경로 신뢰성 상실 시 정지한다. 모든 프로세스의 동시 강제 종료까지 안전 정지가 보장되지는 않는다. 실제 차량 사용 금지.
- 결과는 새로운 runs/CASE_XXXX/attempt_*/에 저장. 원본 case_result.json 및 trajectory.csv, driving_stack.log 등을 보존. r7_stack/r7.jsonl과 guard.log, cases_summary.csv, summary.json, campaign.json, batch_events.jsonl 추가. R7 요청 수/상단 ROI 사용 요청 수와 guard 비영 출력 전환 수는 별개이며 실제 차선 유지 성공을 의미하지 않는다. 차로 경계 지도 검증 수준은 원본 결과에 따름.
- 문법, CLI, 모의 카탈로그·재개·결과·속도 검사 4개 통과. 실제 ROS/Gazebo 통합 미검증. 먼저 3조건 파일럿 후 판단한다. 570개 완료를 보장하지 않는다.
