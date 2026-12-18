V4.10-B: 우측 경계 기반 제한적 중심 추정, OBSERVE shadow only.
기존 V4.9 관찰기 상태, KF, 검색 앵커, 차선 폭 및 차량 제어 경로를 변경하지 않는다.
PARTIAL_TRACKING은 observer_frames.jsonl의 partial 필드에 별도로 기록된다. 기존 continuity 판정은 그대로 유지한다.
최근 수락된 실제 양측 경계 3개, 폭 spread <=35px, 각 관측 간 0.20s 이하, 마지막 dual 관측 이후 0.85s 이하(수신 및 원본 시각 모두), fit residual <=2px. 추정 좌측 경계는 화면 밖일 수 있으나 제어 출력 금지.
폭 spread와 적합 잔차는 실제 중심 정확도의 통계적 보증이 아니다. 파라미터는 진단용 초기값. 단일 경계로 dual seed 갱신 및 LOST 재획득 금지. 추정 실패 후 새 accepted dual 필요.
설치: ZIP의 파일들을 ~/AI_driving/sotif_tests/sotif_validation/에 unzip -n. 기존 파일 변경 없음.
오프라인: PYTHONPATH에 lane_tracking_v43_blackout 추가 후 test_partial_v410.py, replay_partial_v410.py 실행.
라이브: 기존 전용 world 및 ego_vehicle 준비 상태에서 run_observe_v410b.py --version v410b --trials 1 --blackout-s 4 --output <새 경로>. 기존 runner 복제, 계측기만 변경. 종료 후 summarize_partial_v410.py <새 경로>. 원본 OBSERVE continuity 분류와 shadow 진단은 별도. ROS/Gazebo 런타임은 배포 전 미검증.
