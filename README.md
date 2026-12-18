# SOTIF Autonomous Driving

## Gazebo 기반 SOTIF 관점의 자율주행 차선 인식 및 주행 제어 취약성 분석

**ROS2 Humble · Gazebo Classic 11 · YOLOv8 · 요구사항 기반 개발 · V-Model · RTM · Adaptive Gamma + CLAHE · Optical Flow**

<p align="center"><img src="assets/demo/gazebo_driving.gif" width="720" alt="Gazebo 트랙에서 자율주행 차량이 주행하는 시연 영상"></p>

<p align="center"><i>Gazebo 기반 자율주행 시뮬레이션 — 실제 주행 영상에서 변환한 반복 재생 GIF</i></p>

| 복합 시험 조건 | 기존 완주율 | 최종 누적 완주율 | 기록상 개선 폭 |
|:---:|:---:|:---:|:---:|
| **570** | **66.84%** | **91.40%** | **+24.56%p** |

이 프로젝트는 **기존 자율주행 소프트웨어의 취약점을 위험 시나리오로 정의하고, 요구사항·시험 명세를 수립한 뒤 실제 시험 결과를 바탕으로 소프트웨어를 개선 및 재검증한 프로젝트**이다. 초기 설계 단계에서는 기존 시스템 분석, 위험 분석 및 검증 계획을 수립하고, 구현·검증 단계에서는 시험 환경 구현, 기준선 시험, 개선 설계 및 결과 분석을 수행하였다.

선행 프로젝트: [2026 전국 대학생 AI 자율주행 경진대회](https://github.com/gyumin77/2026_AI_Autonomous_Driving_Competition)

> 본 README는 초기 설계 및 최종 검증 자료와 최종 ROS2 소스를 기반으로 작성한 팀 공동 개발 프로젝트 포트폴리오이다. ISO 21448 적합성 인증, 모든 요구사항의 공식 통과 또는 실제 차량 안전성 입증을 의미하지 않는다.

## 1. 프로젝트 목적 및 개발 범위

### 1.1 문제 정의

카메라 기반 자율주행 시스템에서 하드웨어가 정상 작동하더라도 저조도·역광·그림자 등으로 인지 알고리즘이 차선을 미검출하거나 오검출할 수 있다. 초기 주행 소프트웨어는 차선이 정상적으로 검출된다는 전제를 두고 설계되었으므로 인지 품질 저하가 부정확한 경로 및 조향 명령으로 전파될 수 있다.

```mermaid
flowchart LR
    E["유발 환경: 조도·색상·역광·그림자"] --> I["영상 품질 저하"]
    I --> D["차선 미검출·오검출"]
    D --> P["경로 갱신 중단 또는 오류"]
    P --> C["비정상 조향"]
    C --> H["차로 이탈·주행 실패"]
```

### 1.2 개발 목표 및 범위

| 항목 | 정의 |
|---|---|
| 대상 기능 | 전방 카메라 기반 차선 인식 및 차선 추종 주행 |
| 시험 환경 | Ubuntu 22.04, ROS2 Humble, Gazebo Classic 11 |
| 입력 | 640×480 전방 카메라 영상 |
| 기존 인식 모델 | YOLOv8 기반 차선 Segmentation |
| 개선 범위 | 영상 전처리, 인식 실패 대응, 경로 유지, 조향·명령 유효성 검토 |
| 시험 통제 | 동일 트랙·차량·목표 속도·초기 상태·기존 AI 모델 사용을 원칙으로 설정 |
| 제외 범위 | 실차 일반화 검증, 실제 센서 고장 진단, ISO 21448 인증 |

개발 원칙은 **AI 재학습이 아닌 기존 인식 모델 전후단의 로직 개선**으로 환경 변화에 대응하는 것이었다.

## 2. 요구사항 기반 개발 프로세스

초기 설계 단계에서 V-Model 관점의 요구사항 중심 개발·검증 절차를 수립하였다. 요구사항을 먼저 정의하고 기능시험(FT), 통합시험(IT), 주행 검증(VT) 기준에 연결했다. 구현·검증 단계에서는 기준선 시험의 실패 증거를 바탕으로 개선 기능을 설계하고, 해당 조건을 다시 시험하는 반복 개발을 추진했다.

```mermaid
flowchart TD
    P1["설계 단계 | 기존 SW 아키텍처 및 취약점 분석"] --> H["위험 시나리오 정의: H-01~H-05"]
    H --> S["요구사항 명세: REQ-ILL / REQ-BL / REQ-SH"]
    S --> T["시험조건·판정 기준 / RTM / FT·IT·VT 설계"]
    T --> P2["구현·검증 단계 | 시험환경 구현 및 기준선 시험"]
    P2 --> A["실패 유형·취약 환경·이탈 위치 분석"]
    A --> M["개선 요구 도출 및 로직 설계"]
    M --> I["영상 전처리 및 단기 경로 복원 구현"]
    I --> R["동일 환경 재시험 및 성능 비교"]
    R --> Q{"잔여 취약 조건?"}
    Q -->|추가 개선| A
    Q -->|결과 정리| F["성과·잔여 위험·후속 계획 문서화"]
```

| 단계 | 주요 산출물 | 완료 또는 다음 단계의 기준 |
|---|---|---|
| 기존 SW 분석 | ROS2 아키텍처, 노드별 역할, 취약점 | 환경 변화 시 인지 오류가 제어로 전파되는 경로 식별 |
| 위험 분석 | H-01~H-05, 예상 인식 오류와 감지 항목 | 유발 환경을 수치화 가능한 시험 변수로 변환 |
| 요구사항·시험 명세 | REQ/TC ID, 공통 판정 기준, RTM 계획 | 요구사항과 검증 대상 연결 |
| 시험환경 구현 | 변형 영상, 570개 조건 카탈로그 | 정의된 환경을 설정 및 재현할 수 있도록 구현 |
| 기준선 시험 | 완주·실패 수, 환경 및 이탈 위치 분석 | 개선 우선순위 도출 |
| 개선 설계·구현 | Adaptive Gamma + CLAHE, 상단 ROI·Optical Flow 경로 복원 | 검출 품질 및 경로 유지 문제에 대응 |
| 재검증 | 단계별 시험 결과, 누적 완주 기록, 잔여 실패 분석 | 이전 기록과 비교하고 미해결 조건 분류 |

## 3. 기존 자율주행 SW 분석

### 3.1 실제 차량의 기존 ROS2 아키텍처

<p align="center"><img src="assets/architecture/original_ros2_architecture.png" width="900" alt="기존 차량 ROS2 시스템 아키텍처"></p>

*실차 자율주행 소프트웨어의 인지·판단·제어 연결.*

| 노드 | 입력 | 주요 처리 | 출력 |
|---|---|---|---|
| `image_publisher_node` | 전방 카메라 | 640×480 영상 취득 및 ROS2 Image 변환, 약 0.03초 주기 발행 | `/image_raw` |
| `yolov8_node` | `/image_raw` | YOLO 차선 클래스 검출, Segmentation Mask/Detection 생성 | `/detections` |
| `lane_info_extractor_node` | `/detections` | Edge 추출, Perspective Transform, BEV, Hough Line, 차선 중심점·기울기 계산 | `/yolov8_lane_info` |
| `path_planner_node` | `/yolov8_lane_info` | 중심점 3개와 기준점 (320, 360) 추가, CubicSpline으로 100개 경로점 생성 | `/path_planning_result` |
| `motion_planner_node` | `/path_planning_result` | 경로 후반부 기울기로 조향 단계 선택, 좌·우 모터 속도 결정 | `/topic_control_signal` |
| `serial_sender_node` | `/topic_control_signal` | MotionCommand를 시리얼 형식으로 변환하여 MCU 전송 | Serial → MCU |

<table>
<tr><td align="center"><img src="assets/architecture/yolo_segmentation.png" width="390" alt="YOLO Segmentation"><br>YOLO 차선 영역 검출</td><td align="center"><img src="assets/architecture/lane_edge.png" width="270" alt="차선 에지"><br>Segmentation → Edge</td></tr>
<tr><td align="center"><img src="assets/architecture/lane_bev.png" width="280" alt="BEV"><br>BEV 변환</td><td align="center"><img src="assets/architecture/lane_roi.png" width="390" alt="하단 ROI"><br>하단 ROI 경로점 계산</td></tr>
</table>

### 3.2 Gazebo 시험 시스템으로 이전

<p align="center"><img src="assets/architecture/gazebo_ros2_architecture.jpg" width="900" alt="기존 Gazebo ROS2 아키텍처"></p>

*실제 차량의 카메라·MCU 인터페이스를 Gazebo 카메라·차량 제어 인터페이스로 연결한 구성.*

기존 인지 및 경로 계획 알고리즘을 활용하고 시뮬레이션에서는 Gazebo 카메라 영상과 `/cmd_vel` 차량 제어 인터페이스를 사용하였다. 최종 SOTIF 구현의 실제 노드·Topic은 후반부 구현 부분에 별도로 정리하였다.

### 3.3 기존 SW의 취약점 도출

| 분석 ID¹ | 취약점 | 기존 동작 및 위험 | 개선 방향 |
|---|---|---|---|
| SW-01 | 차선 인식 실패 처리 부족 | 차선 미검출 시 기본 중심값·0° 기울기가 사용될 수 있어 실패를 정상 입력으로 처리할 가능성 | 검출 실패 및 경로 입력 유효성 판별 |
| SW-02 | 경로 갱신 중단 대응 부족 | LaneInfo와 Path 갱신이 멈춰도 이전 Path가 남으며 Timeout이 없어 오래된 경로로 조향할 가능성 | 프레임 시각 매칭 및 경로 유효 시간 검증 |
| SW-03 | 경로 신뢰도 검증 부족 | 잘못된 중심점을 CubicSpline에 바로 적용하고 경로 급변을 판단하지 않아 비정상 조향 가능성 | 목표점 범위·연속성·경로 복원 유효성 검사 |

¹ SW-01~03은 README에서 초기 분석의 세 취약점을 추적하기 위해 부여한 정리용 ID이며 발표자료 원래 ID는 아니다.

## 4. 위험 시나리오 분석 — FMEA-Lite

초기 위험 분석에서 시스템 성능 저하가 위험한 차량 거동으로 이어지는 시나리오를 정의하였다. 환경 자체보다 **환경 → 인식 기능 한계 → 제어 영향 → 감지·검증 방향**을 연결하는 데 중점을 두었다.

| 위험 ID | 유발 환경 | 예상 인식 오류 | 예상 차량 영향 | 감지·기록 항목 | 연결 시험 |
|---|---|---|---|---|---|
| H-01 | 저조도 | 차선 정보 부족, 검출 누락 | 경로 추종 실패·차로 이탈 | 좌·우 검출 여부, 연속 미검출 시간 | TC-ILL |
| H-02 | 고조도·색상 변화 | 차선 대비 변화, 오검출 | 조향 변동·차로 이탈 | ROI 평균 휘도, 검출값 변동 | TC-ILL |
| H-03 | 강한 역광·중앙 역광 | 영상 포화, 차선 경계 손실 | 급조향·차로 이탈 | 포화 픽셀, 차선 인식 상태 | TC-BL |
| H-04 | 양측 차선 가림 | 양측 차선 동시 미검출 | 경로 판단 불확실 | 양측 미검출 및 지속 시간 | TC-SH |
| H-05 | 연속·분산 그림자 | 그림자 경계를 차선으로 오인 | 급조향·반복 조향 | 차선 위치 급변, 조향각·조향률 | TC-SH |

예상 위험 대응: 인식 실패 감시, 비정상 인식값 억제, 제한 주행 또는 정지 검토, 시간적 연속성 검사 및 명령 안정화. 초기 대응 계획이며 모든 항목이 최종 구현되었거나 안전성이 검증되었다는 의미는 아니다.

## 5. 요구사항 명세서 (SRS)

초기 설계 시 정의한 16개 REQ ID를 유지하였다. 요구사항은 환경 변수를 적용·측정할 수 있는지, 해당 조건에서 인식 및 주행 결과를 판정·기록할 수 있는지를 중심으로 작성되었다. 완주율의 정량 합격 목표값은 당시 별도로 명시되지 않았으므로 사후에 임의의 기준을 설정하지 않는다.

### 5.1 조도 및 조명 색상 요구사항

| REQ ID | 요구사항 | 검증 기준 | 단계 |
|---|---|---|---|
| REQ-ILL-01 | 상대 밝기 설정 | 30, 40, 50, 60, 70, 80, 90, 100, 120, 140% 총 10단계 적용 확인 | FT |
| REQ-ILL-02 | 조명 색상 설정 | White / Cool White / Yellow 3종 적용 확인 | FT |
| REQ-ILL-03 | ROI 평균 휘도 측정 | 고정된 동일 ROI의 영상 평균 휘도 기록 | FT |
| REQ-ILL-04 | 차선 인식 상태 기록 | 좌·우 차선 검출 및 미검출·불안정 기록 | IT |
| REQ-ILL-05 | 주행 결과 기록 | 원계획: 3바퀴 완주, 이탈, 비정상 조향, 제어 불안정, 주행 실패 기록 | VT |

### 5.2 역광 요구사항

| REQ ID | 요구사항 | 검증 기준 | 단계 |
|---|---|---|---|
| REQ-BL-01 | 역광 위치 설정 | 영상 내 3×3 정규화 좌표 적용 확인 | FT |
| REQ-BL-02 | 역광 강도 설정 | 상대 강도 α=0.35 / 0.70, 기준 0.00 적용 확인 | FT |
| REQ-BL-03 | 영상 밝기·대비 측정 | 고정 ROI 평균 휘도·차선 주변 대비 기록 | FT |
| REQ-BL-04 | 차선 인식 상태 기록 | 좌·우 차선 검출 및 미검출·불안정 기록 | IT |
| REQ-BL-05 | 주행 결과 기록 | 완주·이탈·조향 이상·제어 불안정·주행 실패 기록 | VT |

### 5.3 그림자 요구사항

| REQ ID | 요구사항 | 검증 기준 | 단계 |
|---|---|---|---|
| REQ-SH-01 | 차선 가림 위치 | 좌측·우측·양측 가림 조건 구분 | FT |
| REQ-SH-02 | 실제 가림률 | 마스크와 정답 차선 교집합 면적 ÷ 정답 차선 면적 × 100, 목표 25/50/75% (±5%p) | FT |
| REQ-SH-03 | 대비 유지율 | 합성 후 차선-도로 대비 ÷ 원본 대비 × 100, 목표 80% 또는 50% | FT |
| REQ-SH-04 | 그림자 형태 | 마스크 연결 구조로 연속·분산 가림 구분 | FT |
| REQ-SH-05 | 전방 분포 | 차량 전방 5~15m 집중 또는 ROI 전반 분포 기록 | FT |
| REQ-SH-06 | 인식·주행 결과 | 차선 검출, 이탈, 조향·제어 불안정 및 주행 실패 기록 | IT / VT |

그림자 시험은 초기 요구사항으로 명세한 개발 범위이다. 최종 **570개 복합 시험에는 포함되지 않았으며 미검증 요구사항으로 유지**한다.

## 6. 검증 계획 및 추적성 (V-Model / RTM)

### 6.1 단계별 검증 전략

```mermaid
flowchart LR
    R["요구사항 정의<br/>REQ / H"] --> S["시스템·인터페이스 설계"]
    S --> D["환경 및 개선 기능 설계"]
    D --> C["구현"]
    C --> FT["FT | 기능시험"]
    FT --> IT["IT | 통합시험"]
    IT --> VT["VT | 주행 검증"]
    D -. "환경 요구 검증" .-> FT
    S -. "연결·데이터 검증" .-> IT
    R -. "주행 성능 검증" .-> VT
```

| 검증 단계 | 검증 대상 | 계획한 완료·판정 기준 | 기록·산출물 |
|---|---|---|---|
| FT (기능시험) | 영상 조건 생성 및 측정 | 설정값 일치, 변형 영상과 ROI·마스크 측정 확인 | 조건표, 영상, ROI·그림자 측정 자료 |
| IT (통합시험) | Gazebo → 영상 변형 → YOLO → 경로·조향·기록 연결 | 노드/Topic 연결 및 영상·검출·조향·상태의 정합성 확인 | ROS2 Topic, 영상 및 검출·제어 로그 |
| VT (주행 검증) | 통합된 차량 모델 주행, 개선 전후 비교 | 원계획 3바퀴, 이탈 및 주행 실패 분류, 동일 조건 반복 및 재시험 | 완주·이탈·종료 기록, 조건별 결과 및 비교 그래프 |

### 6.2 초기 개별 시험 명세

| 시험 그룹 | 조건 ID | 설계 식 | 의미 |
|---|---|---|---|
| 조도/색상 | TC-ILL-001~030 | 밝기 10 × 색상 3 = 30 | 상대 밝기와 조명 색상별 취약성 |
| 역광 | TC-BL-01~19 | 1(없음) + 위치 9 × 강도 2 = 19 | 영상 내 광점 위치·강도의 영향 |
| 그림자 | TC-SH-01~72 + 기준 | 위치 3 × 가림률 3 × 대비 2 × 형태 2 × 분포 2 = 72 | 그림자 가림·오검출 유발 환경, 기준 포함 계획 73조건 |

역광 위치의 정규화 좌표는 가로 x=0.25/0.50/0.75, 세로 y=0.20/0.50/0.80을 기준으로 정의하였다. 초기 계획은 개별 환경 분석을 대상으로 하며 최종 복합 570조건과 동일한 시험 집합으로 보지 않는다.

### 6.3 초기 공통 시험 판정

- 동일 트랙·차량·목표 속도·초기 위치/방향을 유지하도록 계획하였다.
- 동일 AI 모델·가중치·카메라 설정·제어 파라미터를 사용하는 통제 원칙을 세웠다.
- 각 TEST CASE는 3회, 각 주행은 3바퀴를 목표로 계획하였다.
- `FOUR_WHEELS_OUT` 및 `DRIVING_FAILURE`는 FAIL, 시험 무효(INVALID)는 집계 제외로 정의하였다.
- 차선 미검출·검출 불안정은 원인 분석을 위한 관찰 지표로 기록하도록 계획하였다.

| 3회 중 완주 횟수 | 초기 조건 판정 | 후속 조치 |
|---:|---|---|
| 3/3 | 통과 후보 | 추가 환경 검증 |
| 2/3 | 주의 관찰 | 실패 로그 분석 후 추가 반복 |
| 0~1/3 | 잠재 위험 조건 | 원인 분석 → 개선 → 동일 조건 재시험 |

이 판정은 초기 계획의 잠재 위험 분류이며 최종 시험 수치에는 변경된 판정 규칙을 적용하였다.

### 6.4 요구사항 추적표 (RTM: Requirements Traceability Matrix)

초기 설계의 요구사항–위험–시험 연결을 실제 검증 증거 및 최종 코드에 대응시켜 정리하였다. 아래 상태는 자료의 확인 범위를 나타내며 공식 시험성적서상의 PASS 판정이 아니다.

| 위험 | 요구사항 | 검증 | 검증 증거·최종 코드 연결 | 확인 상태 |
|---|---|---|---|---|
| H-01, H-02 | ILL-01~02 | FT | 조도·색상 시험 예시, `cases_570.csv` 및 환경 필터 | 조건 정의 및 적용 예시 확인 |
| H-01, H-02 | ILL-03 | FT | 초기 고정 ROI 평균 휘도 요구, 코드 영상 휘도 통계 | 요구 정의 확인; 전체 평균 휘도 시험 로그 미제공 |
| H-01, H-02 | ILL-04 | IT | YOLO 차선 검출·R7 제어 기록, 감마 보정 비교 | 구현 확인; 좌·우 검출별 전체 검증 기록 미제공 |
| H-01, H-02 | ILL-05 | VT | 570조건 완주 결과, 조도·색상별 성능 | 결과 확인; 잔여 실패 존재 |
| H-03 | BL-01~02 | FT | 최종 역광 위치·강도 영상, `cases_570.csv` | 조건 정의 및 적용 예시 확인 |
| H-03 | BL-03 | FT | 고정 ROI 평균·차선 대비 요구 | 요구 정의 확인; 전체 측정 기록 미제공 |
| H-03 | BL-04 | IT | YOLO 검출 및 R7 경로 복원 구현 | 구현 확인; 개별 검출 로그로 요구 충족 판정하지 않음 |
| H-03 | BL-05 | VT | 역광 위치별 주행 결과 및 잔여 하단 역광 실패 | 결과 확인; 잔여 실패 존재 |
| H-04, H-05 | SH-01~05 | FT | 초기 그림자 시험 변수 및 명세 | 최종 570조건 범위 밖 |
| H-04, H-05 | SH-06 | IT / VT | 초기 인식·주행 평가 항목 | 최종 570조건 범위 밖 |

표의 ILL/BL/SH ID 앞에는 원래 `REQ-` 접두어가 붙는다. 원본 결과 CSV 별도 분석 없이 발표 결과를 사용하므로 통합 로그, 개별 시험 증거 및 공식 요구사항 충족 판정이 확인되지 않은 항목은 각각 구분한다.

## 7. 시험 전략 변경 관리 및 시험환경 구현

### 7.1 요구사항·시험 변경 관리

초기 개발 목표와 위험 시나리오, 요구사항 ID의 추적성을 유지하되 실제 시험 수행 과정에서 시험 효율 및 환경 간 복합 영향 분석을 위해 시험 범위와 판정 기준을 변경하였다. 아래는 초기 명세와 최종 실행 간 변경 내역이다.

| 변경 항목 | 초기 개발 계획 | 최종 시험 적용 | 변경 목적·영향 |
|---|---|---|---|
| 시험 구성 | 조도·색상 30, 역광 19, 그림자 73 개별 계획 | 밝기 10 × 색상 3 × 역광 19 = 570 복합 조건 | 환경 간 결합 영향 탐색 |
| 주행 완료 기준 | 3바퀴 완주 | 2바퀴 연속 완주 | 시험 시간과 효율 고려 |
| 반복 및 판정 | 고정 3회, 3/3·2/3·0~1/3 분류 | 최대 3회, 성공 시 조기 종료 | 반복 시험 효율 확보 |
| 평가 지표 | 영상 밝기, 검출, 완주, 이탈, 조향 | 경로 복원, 거부 원인 및 제어 상태 추가 | 실패 원인과 개선 기능 추적 |
| 그림자 시험 | 개별 73조건 수립 | 최종 570조건에서 제외 | 미검증 범위 및 후속 과제로 유지 |

변경 적용 원칙:

- **추적성 유지:** H-01~H-05 위험 ID와 16개 요구사항 ID는 유지한다.
- **시험 설계 변경:** 개별 환경 시험 대신 밝기·색상·역광의 조합으로 시험 카탈로그를 확장한다. 그림자는 별도 후속 검증 항목으로 남긴다.
- **판정 변경:** 조건당 최대 3회 중 1회라도 2바퀴 연속 완주하면 해당 조건을 성공으로 기록하고 종료한다. 초기 3회 고정 반복의 3/3·2/3·0~1/3 분류와는 구분한다.
- **분석 항목 확장:** 단순 완주 여부뿐 아니라 인식 실패, 경로 유효성, 복원 거부 원인 및 제어 상태를 추적하도록 개선 방향을 구체화한다.

REQ-ILL-05 및 REQ-BL-05의 주행 검증은 최종 2바퀴 연속 완주 기준으로 변경하여 해석한다. 성공률은 개별 시도 성공률이 아닌 완주 조건 수 / 전체 조건 수로 집계한 기록이다.

### 7.2 실제 실행 흐름

```mermaid
flowchart LR
    CASE["조건 ID 선택"] --> ENV["카메라 환경 필터"]
    ENV --> YOLO["기존 YOLO"]
    YOLO --> CTRL["경로 계획 및 조향"]
    CTRL --> RUN["Gazebo 주행"]
    RUN --> TEST{"2바퀴 연속 완주?"}
    TEST -->|Yes| S["성공 조건 기록 / 종료"]
    TEST -->|No| TRY{"3회 미만?"}
    TRY -->|Yes| CASE
    TRY -->|No| F["미완주 조건 기록"]
```

기준선 시험에서 환경 필터만 적용한 기존 시스템을 평가하였다. 이후 동일 시험 카탈로그에서 개선된 정책과 추가 재시험 기록을 정리하였다. 최종 누적 결과를 각 버전에서 570조건을 독립적으로 전부 반복한 시험 결과로 해석하지 않는다.

### 7.3 시뮬레이션 시험환경

Gazebo의 전방 카메라 영상에 ROS2 영상 처리 노드로 조명 조건을 적용한 뒤 기존 YOLO 차선 인식 시스템에 입력하였다. 차량과 도로의 기본 조건을 유지하면서 영상 입력 환경을 변화시키는 방식이다.

```mermaid
flowchart LR
    G["Gazebo 카메라"] --> F["환경 변화 적용<br/>밝기 / 색상 / 역광"]
    F --> P["영상 전처리<br/>Adaptive Gamma + CLAHE"]
    P --> Y["YOLO 차선 검출"]
    Y --> L["BEV 및 차선 정보"]
    L --> C["경로 생성 / 조향 제어"]
    C --> V["Gazebo 차량"]
```

#### 7.3.1 상대 밝기 및 조명 색상

- 상대 밝기: 30, 40, 50, 60, 70, 80, 90, 100, 120, 140% (10단계)
- 조명 색상: 백색, 냉백색, 황색 (3종)
- 저조도에서 차선 가시성 저하, 고조도에서 대비 저하 및 영상 포화 가능성을 분석

<table>
<tr>
<td align="center"><img src="assets/scenarios/brightness_levels.png" width="380" alt="상대 밝기 조건"><br>밝기 변화</td>
<td align="center"><img src="assets/scenarios/light_colors.png" width="430" alt="조명 색상 조건"><br>색상 변화</td>
</tr>
</table>

#### 7.3.2 역광 조건

영상 상·중·하단과 좌·중·우의 조합으로 9개 위치를 정의하고, 역광 강도는 0.35와 0.70의 2단계로 설정하였다. 역광 없음 조건을 포함하여 총 19개 역광 조건을 구성하였다.

<table>
<tr>
<td align="center"><img src="assets/scenarios/glare_positions.png" width="430" alt="역광 위치"><br>9개 역광 위치</td>
<td align="center"><img src="assets/scenarios/glare_strength.png" width="420" alt="역광 강도"><br>2개 역광 강도</td>
</tr>
</table>

#### 7.3.3 복합 시험 조건

**밝기 10 × 색상 3 × 역광 19 = 570개 복합 조건**

<table>
<tr>
<td align="center"><img src="assets/scenarios/combined_1.png" width="260" alt="복합 환경 1"></td>
<td align="center"><img src="assets/scenarios/combined_2.png" width="260" alt="복합 환경 2"></td>
<td align="center"><img src="assets/scenarios/combined_3.png" width="260" alt="복합 환경 3"></td>
</tr>
</table>

그림자 환경은 초기 위험 분석과 시험 설계에 포함되었으나, 최종 570개 복합 시험의 구성에는 포함되지 않았다. 그림자 시험은 후속 검증 과제로 남겼다.

## 8. 기준선 시험 및 실패 원인 분석

기존 차선 추종 알고리즘은 YOLOv8 Segmentation으로 차선 영역을 인식하고 BEV 변환, 하단 ROI 중심점 추출, 경로 보간 및 조향 계산을 수행한다.

- BEV 해상도: 640 × 480 px
- 하단 ROI: y=300~479
- 조향 목표점: BEV 기준 y=320, 380, 440
- 기존 방식의 한계: 현재 프레임에서 유효한 차선 검출 결과를 얻지 못하면 새로운 조향 목표점 계산이 어려움

### 8.1 기준 성능

<p align="center">
  <img src="assets/results/baseline_summary.png" width="780" alt="A 기존 시스템 시험 결과">
</p>

기준선 A(내부 실험 A, 환경 필터만 적용)는 전체 570개 조건 중 381개를 완주하여 66.84%의 조건 완주율을 기록하였다. 실패 조건은 189개였다.

### 8.2 환경별 취약성

<table>
<tr>
<td align="center"><img src="assets/results/baseline_glare.png" width="450" alt="역광 위치별 완주율"><br>역광 위치별 성능</td>
<td align="center"><img src="assets/results/baseline_color.png" width="450" alt="조명 색상별 완주율"><br>조명 색상별 성능</td>
</tr>
</table>

<p align="center">
  <img src="assets/results/baseline_brightness.png" width="780" alt="기존 시스템 밝기별 완주율">
</p>

조도 변화에 따른 시험 결과에서 극저조도 및 극고조도 환경의 주행 성능 저하가 확인되었다. 역광 위치와 조명 색상에 따라서도 성능 차이가 나타났다.

### 8.3 차선 이탈 위치 분석

<p align="center">
  <img src="assets/results/baseline_departure_positions.png" width="540" alt="트랙의 차선 이탈 발생 위치">
</p>

최종 시험 결과 기준 기존 시스템의 차선 이탈 189건 중 132건이 S자 곡선 구간에 집중되었다. 이에 따라 영상 품질 개선과 연속 곡선에서의 경로 유지라는 두 가지 개선 방향을 수립하였다.

### 8.4 실패 분석 → 개선 요구 도출

| 관찰 결과 | 연관 위험/취약점 | 개선 요구 (README 정리용 ID) | 설계 결정 |
|---|---|---|---|
| 극저·극고조도에서 차선/노면 가시성 저하 | H-01, H-02, H-03 / SW-01 | IMP-01: 영상 가시성 개선 | Adaptive Gamma + CLAHE |
| S자 곡선에서 이탈 집중 및 일시적 차선 검출 공백 | H-01~03 / SW-01, SW-02 | IMP-02: 인식 공백의 단기 경로 유지 | 정상 검출시 상·하단 경로 저장, Optical Flow로 좌표 보정 |
| 오래된 경로 및 비정상 목표점으로 제어할 위험 | SW-02, SW-03 | IMP-03: 복원 경로 및 명령 유효성 검토 | 타임스탬프·경로 범위·추적 유효 시간 검사, 제어 상태 분리 |

IMP-01~03은 실제 시험으로 도출된 개선 방향과 최종 소스의 구현 내용을 연결하기 위한 정리용 ID이며, 발표자료에 존재하는 공식 REQ ID나 신규 안전 요구사항 합격 기준은 아니다.

## 9. 개선 설계 및 구현 1 — Adaptive Gamma + CLAHE

**연계:** IMP-01 / H-01·H-02·H-03 / REQ-ILL·BL. 기존 YOLO 모델을 재사용하고 입력 처리 단계에서 로직을 추가하는 설계를 선택하였다.

### 9.1 Gamma 보정

영상의 전체 밝기를 비선형적으로 조정한다. 정규화된 입력 밝기 `I`에 대한 일반적인 Gamma 변환은 다음과 같다.

```text
I_out = I_in ^ gamma
```

- gamma < 1: 어두운 영역을 밝게 보정
- gamma = 1: 밝기 유지
- gamma > 1: 밝은 영역을 상대적으로 억제

고정 Gamma는 서로 다른 조명 조건에 일관되게 대응하기 어렵기 때문에 입력 영상의 밝기 특성에 따라 Gamma 값을 조정하는 Adaptive Gamma 방식을 적용하였다. 위 식은 발표자료의 일반적인 Gamma 정의이다. 아래에서 설명하는 구현은 지수에 Gamma의 역수를 사용한다.

**실제 구현 —** [effects_adaptive.py](src/sotif_final_pkg/runtime/sotif_tests/adaptive_gamma_v3/effects_adaptive.py)

코드의 Gamma 매개변수는 위 개념식의 지수와 역수 관계이다. 원본 BGR 영상의 하단 중앙 ROI (가로 12~88%, 세로 58~92%)를 3픽셀 간격으로 샘플링하여 회색조 밝기의 중앙값 `p50`을 계산한다. 입력 영상의 정상적인 밝기 통계만 사용하며, 시뮬레이터의 환경 설정 또는 차량 정답 위치는 참조하지 않는다.

```text
t = clip((p50 - 45) / (110 - 45), 0, 1)
gamma_target = 1.8 - 0.8 × t
I_out = 255 × (I_in / 255) ^ (1 / gamma)
```

- Gamma 허용 범위: 1.0~1.8 (어두운 입력에서 1.8, 밝은 입력에서 1.0)
- 이전 Gamma에서 목표값까지 지수 평활 계수 0.25 적용
- 프레임당 Gamma 변화량 최대 0.12 제한 (급격한 밝기 변화 억제)
- 256단계 LUT를 사용해 픽셀별 Gamma 계산 최적화
- LAB 색 공간의 L 채널에만 CLAHE 적용: clip limit 2.0, tile grid 8×8

### 9.2 CLAHE (Contrast Limited Adaptive Histogram Equalization)

영상을 작은 영역(Tile)으로 나누어 국부 명암 대비를 개선한다. 대비 증폭에 제한을 두어 히스토그램 평활화 과정에서 발생할 수 있는 과도한 노이즈 증폭을 완화한다.

Gamma가 전체 밝기를 보정한다면, CLAHE는 차선과 노면의 국부적인 밝기 차이를 개선하는 역할을 한다.

### 9.3 적용 구조 및 영상 비교

```text
환경 변화가 적용된 카메라 영상
    → Adaptive Gamma
    → CLAHE
    → YOLO 차선 검출
    → 경로 생성 및 제어
```

<table>
<tr><th>환경</th><th>적용 전</th><th>Adaptive Gamma + CLAHE</th></tr>
<tr><td>저조도 30%</td><td><img src="assets/preprocessing/low_before.png" width="360" alt="저조도 보정 전"></td><td><img src="assets/preprocessing/low_after.png" width="360" alt="저조도 보정 후"></td></tr>
<tr><td>고조도 140%</td><td><img src="assets/preprocessing/high_before.png" width="360" alt="고조도 보정 전"></td><td><img src="assets/preprocessing/high_after.png" width="360" alt="고조도 보정 후"></td></tr>
</table>

저조도 환경에서는 보정 후 차선과 노면 경계가 더욱 명확하게 구분되었다. 반면 고조도 환경에서는 상대적으로 변화가 작았다. 영상 전처리만으로 모든 검출 실패를 해결하기 어려워 추가 경로 유지 알고리즘을 개발하였다.

## 10. 개선 설계 및 구현 2 — 상단 ROI 기반 차선 유지 알고리즘

**연계:** IMP-02·IMP-03 / SW-01·SW-02·SW-03. 새 조향 알고리즘을 전부 개발하기보다 기존 3개 목표점 및 조향 로직을 재사용하고, 인식이 일시적으로 실패할 때 신뢰 가능한 과거 경로를 복원하는 구조를 설계하였다.

### 10.1 기존 방식과 개선 방식

기존에는 640×480 BEV 영상의 하단 ROI에서 추출한 3개 중심점만 조향 계산에 활용하였다. 검출에 성공한 프레임의 상단 ROI에는 차량 앞쪽의 경로가 포함되어 있지만, 기존 주행 제어에서는 사용하지 않았다.

| 영역 | 좌표 범위 | 기존 방식 | 개선 방식 |
|---|---|---|---|
| 상단 ROI | y=0~299 | 미사용 | 전방 차선 중심 경로 저장 |
| 하단 ROI | y=300~479 | 목표점 3개 계산 | 정상 검출 또는 복원 경로에서 목표점 계산 |

### 10.2 정상 검출 시 경로 저장

YOLO에서 차선 검출에 성공한 경우 차선 영역을 BEV로 변환하고 상단과 하단을 포함한 차선 중심 경로를 저장한다. 이후 일시적인 검출 실패가 발생하더라도 이전에 관측한 전방 경로를 활용할 수 있게 한다.

### 10.3 Optical Flow 기반 경로 좌표 보정

연속 영상의 특징점 이동을 Optical Flow로 추적하고 RANSAC으로 이상점을 제거한다. 유효한 이동 정보로 차량 시점의 변화를 추정하여 저장 경로의 좌표를 현재 프레임 기준으로 보정한다.

이 과정은 저장된 경로를 그대로 고정하여 사용하는 것이 아니라 차량 이동에 맞춰 갱신하는 단기 예측 방식이다. **실제 구현 —** [r7_core.py](src/sotif_final_pkg/runtime/sotif_tests/sotif_validation/d2_r7/r7_core.py), [r7_shadow.py](src/sotif_final_pkg/runtime/sotif_tests/sotif_validation/d2_r7/r7_shadow.py)

- BEV 영상에서 Shi–Tomasi 특징점을 최대 400개 추출하고 피라미드 Lucas–Kanade Optical Flow로 프레임 간 이동을 추적한다.
- 정방향/역방향 추적 오차가 1.5픽셀 미만인 대응점 중 최소 12개를 확보한다.
- 지면 좌표계로 투영한 대응점에 RANSAC을 적용한 뒤 강체 이동(회전·병진)을 추정한다.
- 누적 변환 행렬을 이용하여 정상 검출 시점의 차선 경로를 현재 시점으로 이동시킨다.
- 변환 경로에서 y=320/380/440에 해당하는 x좌표를 보간한다. 경로가 불연속이거나 좌표 범위를 벗어나거나 변환의 신뢰도가 낮으면 사용을 거부한다.
- 최종 통합 제어기에서 앵커 경로의 유효 시간은 최대 0.28초, 추적 프레임 간격의 허용 한계는 0.10초로 제한한다.

### 10.4 검출 실패 시 목표점 복원 및 조향 제어

유효한 보정 경로에서 하단 ROI의 3개 조향 목표점을 다시 계산하고 기존 경로 계획 및 조향 계산에 전달한다. 정상 차선 검출이 재개되면 저장 경로를 갱신하고 기존 검출 기반 제어로 복귀한다.

```mermaid
flowchart TD
    I["현재 프레임"] --> Y{"YOLO 차선 검출 성공?"}
    Y -->|Yes| N["BEV 상·하단 차선 중심 경로 저장"]
    N --> T["하단 ROI 목표점 3개 계산"]
    Y -->|No| O["Optical Flow 특징점 추적"]
    O --> R["RANSAC 이상점 제거"]
    R --> W["저장 경로 좌표 보정"]
    W --> V{"유효한 보정 경로?"}
    V -->|Yes| T
    V -->|No| X["복원 경로 사용 불가"]
    T --> P["기존 경로 계획"]
    P --> M["조향 제어 명령"]
```

위 구성도는 검증 자료의 알고리즘 개념을 정리한 것이다. 복원이 불가능한 경우의 구체적인 정지·제어 정책까지 검증했다는 의미는 아니다.

## 11. 개선 후 재검증 및 성능 비교

최종 검증 자료의 A/B/C 결과를 기준으로 한다. 여기서 A는 환경 필터만 적용한 기존 주행, B는 실제 내부 실험 C(Adaptive Gamma + CLAHE), C는 실제 내부 실험 D(차선 유지까지 적용)에 대응한다. 내부 실험 B(고정 Gamma)는 발표 결과 비교에서 제외하였다.

| 실험 | 적용 알고리즘 | 완주 조건 | 실패 조건 | 기록상 완주율 |
|---|---|---:|---:|---:|
| A | 기존 YOLO 자율주행 | 381 | 189 | 66.84% |
| B | Adaptive Gamma + CLAHE | 463 | 107 | 81.23% |
| C | Adaptive Gamma + CLAHE + 차선 유지 | 521 | 49 | 91.40% |

```text
A  66.84%  █████████████░░░░░░░
B  81.23%  ████████████████░░░░
C  91.40%  ██████████████████░░
```

- A → B: +14.39%p
- B → C: +10.17%p (기록상 차이)
- A → C: +24.56%p (기록상 차이)
- 실패 조건 수: 189 → 49, 약 74.07% 감소

**해석상의 주의:** 최종 C 수치는 발표자료에 명시된 누적 완주 기록이다. A/B/C 간 차이를 동일한 독립 전체 반복시험의 인과 효과 또는 실도로 주행 성공 확률로 해석하지 않는다.

### 11.1 밝기별 주행 성능

<p align="center">
  <img src="assets/results/brightness_abc.png" width="800" alt="A B C 밝기별 주행 성공률">
</p>

- 밝기 30~40%: B와 C 모두 114/114조건 완주
- 최종 C의 밝기 30~50%: 171/171조건 완주 (100%)
- 상단 ROI 활용 제어 요청: 19,248회

제어 요청 횟수는 차선 유지 기능이 요청된 기록이며, 개별 요청의 성공이나 안전성이 모두 검증되었다는 의미는 아니다.

### 11.2 개선 요구 추적 및 검증 결과 요약

| 개선 ID | 구현 산출물 | 최종 검증 증거 | 검증 해석 |
|---|---|---|---|
| IMP-01 | Adaptive Gamma + CLAHE | 적용 전후 영상, 밝기 조건별 비교, B 단계 463조건 완주 | 시각적 보정 및 기록상 성능 개선 확인 |
| IMP-02 | 상단 ROI 경로 저장·이동 추정·복원 | C 단계 521조건 누적 완주, 상단 ROI 제어 요청 19,248회 | 기능 사용 기록 및 누적 성과 확인; 개별 요청 성공률 미확인 |
| IMP-03 | 경로 유효 시간, 제어 상태, Guard | 경로 복원·거부·제어상태 평가 방향 및 최종 코드 | 코드 구현 확인; 별도 전체 요구사항 검증 결과 및 실차 안전성 미입증 |

개선 전후 수치는 최종 검증 자료 기준으로 사용하고, 원본 소스 배포본에서의 독립 재현 완주율이나 단일 개선 기능의 인과 효과로 표현하지 않는다.

## 12. 잔여 위험 및 후속 검증 계획

최종 49개 미완주 조건에서 나타난 주요 취약 환경은 다음과 같다.

| 환경 | 최종 실패 조건 중 해당 건수 | 해당 환경의 완주율 |
|---|---:|---:|
| 황색 광원 | 47 / 49 | 75.26% |
| 하단 역광 | 30 / 49 | 83.33% |
| 밝기 140% | 14 / 49 | 75.44% |

하나의 실패 조건이 여러 환경 특성에 동시에 해당할 수 있으므로 위 건수는 상호 배타적인 분류가 아니다.

최종 단계에는 H-01~H-03과 연관된 일부 실패 조건이 여전히 존재한다. H-04~H-05의 그림자 조건은 계획에만 존재하므로 검증이 완료된 위험으로 분류하지 않는다.

### 12.1 향후 개선 방향

1. 황색 광원에서의 색상 및 대비 보정 개선
2. 하단 역광과 고조도에서 차선 인식 성능 보완
3. 그림자 환경에 대한 추가 시험
4. 저장 경로 복원 및 유효성 판단의 실패 유형 세분화
5. 시뮬레이션 결과의 실제 차량 적용 가능성 검토

## 13. 최종 ROS2 구현

대회에서 사용한 기반 ROS2 패키지 5개와 최종 SOTIF 실행 패키지 `sotif_final_pkg`를 하나의 Gazebo 전용 워크스페이스에 구성하였다. 기존 차선 인식·경로 계산 모듈을 재사용하되, 통합 launch는 별도 필터·감마·YOLO·경로 유지·명령 검증 프로세스를 실행한다.

### 13.1 저장소 구성

```text
.
├── README.md               # 포트폴리오 / 개발 및 시험 결과
├── README_KO.md            # 원본 최종 워크스페이스 실행 안내
├── manifest.json          # 소스 무결성 및 기준 시험 해시 기록
├── assets/                # 발표자료 기반 시각 자료
└── src/
    ├── camera_perception_pkg/  # YOLO / 차선 및 객체 인식
    ├── decision_making_pkg/    # 경로 계획 / 주행 판단
    ├── interfaces_pkg/        # ROS2 사용자 정의 메시지
    ├── debug_pkg/             # 영상 및 경로 시각화
    ├── simulation_pkg/        # Gazebo 차량·트랙·시뮬레이션 모델
    └── sotif_final_pkg/
        ├── launch/            # 최종 통합 실행
        ├── scripts/           # 개별 ROS2 실행 어댑터
        └── runtime/
            ├── best.pt        # 최종 YOLO 가중치
            ├── lane_monitor/  # 차선 이탈 판정 및 검증 도구
            └── sotif_tests/
                ├── camera_filter_570/      # 환경 조건 / 필터 / 시험 runner
                ├── adaptive_gamma_v3/     # Adaptive Gamma + CLAHE
                ├── camera_filter_r7_570/   # R7 통합 제어 / Guard / 평가
                └── sotif_validation/      # 추적 및 후속 검증 도구
```

### 13.2 실제 노드·Topic 연결

```mermaid
flowchart TD
    G["Gazebo 전방 카메라"] -->|"/camera/image_raw"| F["sotif_filter_only"]
    F -->|"/sotif/camera/image_raw"| A["sotif_adaptive_gamma_v3"]
    A -->|"/sotif/adaptive_gamma/enhanced_image_raw"| Y["yolov8_node"]
    A -->|"/sotif/adaptive_gamma/enhanced_image_raw"| R["r7_manual_controller"]
    Y -->|"/detections"| R
    R -->|"/sotif/r7_manual/command_requested"| Q["r7_manual_guard"]
    G -->|"/clock"| R
    G -->|"/clock"| Q
    Q -->|"/cmd_vel"| V["Gazebo 차량"]
```

| ROS2 실행 어댑터 | 동작 노드명 | 코드 및 기능 |
|---|---|---|
| `environment_filter_node` | `sotif_filter_only` | [filter_camera.py](src/sotif_final_pkg/runtime/sotif_tests/camera_filter_570/filter_camera.py) — 시험 조건의 밝기·색상·역광을 영상에 적용 |
| `adaptive_gamma_node` | `sotif_adaptive_gamma_v3` | [camera_adaptive_node.py](src/sotif_final_pkg/runtime/sotif_tests/adaptive_gamma_v3/camera_adaptive_node.py) — 영상 보정 및 원본 헤더 보존 |
| `yolo_lane_node` | `yolov8_node` | [r7_original_yolo.py](src/sotif_final_pkg/runtime/sotif_tests/camera_filter_r7_570/r7_original_yolo.py) — YOLO 모델에서 검출 마스크/정보 발행 |
| `lane_maintenance_node` | `r7_manual_controller` | [r7_batch_stack.py](src/sotif_final_pkg/runtime/sotif_tests/camera_filter_r7_570/r7_batch_stack.py) — 영상·검출 시각 매칭, 정상 및 예측 경로 계산, 명령 요청 |
| `command_guard_node` | `r7_manual_guard` | [r7_batch_stack.py](src/sotif_final_pkg/runtime/sotif_tests/camera_filter_r7_570/r7_batch_stack.py) — 명령의 시각, 범위, 발행자 충돌 검사와 Gazebo용 출력 정책 |

`RAW` 조건에서는 환경 필터를 생략하고 Adaptive Gamma 노드가 카메라 원본 영상을 직접 구독한다. 기존 대회 노드와 최종 SOTIF 노드를 동시에 실행하지 않는다.

### 13.3 정상·예측 조향 및 명령 검증

정상 검출 경로에서는 기존 차선 중심점과 조향 계산을 재사용한다. [r7_original_logic.py](src/sotif_final_pkg/runtime/sotif_tests/camera_filter_r7_570/r7_original_logic.py)의 `path_and_command()`은 하단 ROI 좌표 20/80/140 (BEV 전체 좌표 320/380/440)에서 얻은 중심점과 차량 기준점을 사용하여 자연 3차 스플라인으로 100개 경로 샘플을 계산한다. 경로 끝부분의 기울기를 계산하여 기존 조향 단계로 변환한다. R7 예측 경로에서도 동일한 조향 계산을 사용한다.

최종 통합 제어기는 다음과 같이 구분하여 명령을 요청한다.

- `NORMAL`: 정상 검출 결과로 조향.
- `R7_PREDICTED`: 현재 영상에 대해 유효한 복원 경로로 조향.
- `STOP`: 유효한 제어 입력이 없을 때 0속도 요청.

명령 메시지는 `geometry_msgs/msg/TwistStamped`이고 원래 검출 앵커의 시각을 유지한다. Guard는 `/clock`을 바탕으로 원본 검출의 유효 시간 0.28초, 요청 수신 유효 시간 0.18초, 속도·조향 범위 및 발행자 중복 여부를 검사하고 `geometry_msgs/msg/Twist`를 `/cmd_vel`에 발행한다. 기본 주행 속도는 약 4.41 m/s이다.

**중요한 제한:** 현재 Guard에는 특정 STOP 요청 또는 만료된 검출 명령 조건에서 마지막 유효 명령을 유지하는 `SIM_HOLD_LAST` 정책이 있다. 따라서 모든 차선 상실 시 즉시 정지하는 안전 제어기가 아니며 실제 차량에서는 사용하지 않는다.

### 13.4 시험 설계 및 기록 소스

| 파일 | 역할 |
|---|---|
| [cases_570.csv](src/sotif_final_pkg/runtime/sotif_tests/camera_filter_570/cases_570.csv) | 570개 시험 조건 정의 (결과 CSV가 아님) |
| [effects_fast_v3.py](src/sotif_final_pkg/runtime/sotif_tests/camera_filter_570/effects_fast_v3.py) | 환경 변화 영상 처리 |
| [run_r7_2laps_3tries.py](src/sotif_final_pkg/runtime/sotif_tests/camera_filter_r7_570/run_r7_2laps_3tries.py) | 두 바퀴/최대 3회 재시험 runner |
| [lane_monitor_node.py](src/sotif_final_pkg/runtime/lane_monitor/lane_monitor_node.py) | 시뮬레이션 차선 이탈 판정 및 기록 |
| [final_driving.launch.py](src/sotif_final_pkg/launch/final_driving.launch.py) | 최종 실험 주행 스택 구동 |
| [manifest.json](manifest.json) | 기준 시험에서 확인한 소스 해시 및 패키징 기록 |

시험 결과 수치는 발표자료를 기준으로 작성했다. 이 배포본은 최종 주행용 패키징이며 전체 570조건 자동 반복시험 도구를 독립적으로 실행 가능하다고 보증하지 않는다. 별도의 실험 결과 CSV가 제공되지 않았으므로 여기에는 새 통계 분석을 추가하지 않았다.

## 14. 개발 환경 및 실행 방법

| 구분 | 기술 |
|---|---|
| 운영체제 | Ubuntu 22.04 / Python 3.10 (원본 .pyc 의존성) |
| 시뮬레이션 | Gazebo Classic 11 |
| 미들웨어 | ROS2 Humble |
| 인지 | YOLOv8, OpenCV |
| 영상 개선 | Adaptive Gamma, CLAHE |
| 경로 유지 | Optical Flow, RANSAC, BEV |
| 언어 | Python |

원본 [README_KO.md](README_KO.md)의 실행 방법을 따른다. ROS2 Humble, colcon, OpenCV, SciPy, Ultralytics, PyTorch 등 기존 의존성이 설치되어 있어야 한다. CUDA를 사용할 경우 YOLO 실행용 Python 환경도 준비한다.

세 터미널 모두 워크스페이스의 절대 경로로 이동한 뒤 공통 환경 설정을 적용한다.

```bash
cd ~/AI_driving_final
source /opt/ros/humble/setup.bash
# 최초 1회 빌드 (터미널 1)
colcon build --symlink-install
source install/setup.bash
export ROS_DOMAIN_ID=96
export ROS_LOCALHOST_ONLY=0
export GAZEBO_MASTER_URI=http://127.0.0.1:11396
```

**터미널 1 — Gazebo 트랙**

```bash
ros2 launch gazebo_ros gazebo.launch.py world:="$PWD/src/simulation_pkg/worlds/track.world" gui:=true
```

**터미널 2 — 차량 스폰** (공통 환경 설정 후)

```bash
ros2 run simulation_pkg load_ego_car_node
```

**터미널 3 — 최종 주행 스택** (공통 환경 설정 후)

```bash
# 기존 YOLO 가상환경 경로가 실제로 존재할 때만 지정
export R7_YOLO_PYTHON="$HOME/AI_driving/.venv-gpu/bin/python"
ros2 launch sotif_final_pkg final_driving.launch.py case_id:=CASE_2931 device:=auto
```

가상환경 위치는 PC마다 다를 수 있다. 정상 작동하는 Python 경로가 준비되지 않았으면 위 환경 변수 설정을 생략하고 기존 자동 탐색 로직을 사용한다. 환경 필터 없이 확인하려면 `case_id:=RAW`를 사용한다. 로그는 기본적으로 `~/sotif_final_runs/`에 저장된다.

```bash
ros2 node list
ros2 topic info /cmd_vel -v
```

이 저장소의 최종 패키징은 원본 소스 보존을 목표로 한다. 발표자료 수치와 새 워크스페이스의 재현 성능은 구분해야 하며, 해당 환경에서 실제 빌드와 Gazebo 주행을 다시 검증해야 한다.

## 15. 개발 결과 및 결론

초기 기존 SW 취약점 분석 → FMEA-Lite 위험 시나리오 → 요구사항 명세 → FT/IT/VT 검증 계획을 수립한 뒤, 구현 단계에서 구체화한 시험 전략을 적용하였다. 기준선 시험 결과에서 도출한 환경 변화로 인한 영상 인식 품질 저하와 일시적인 차선 검출 실패라는 두 가지 취약성에 대응하기 위해 Adaptive Gamma + CLAHE와 상단 ROI 기반 경로 유지 알고리즘을 개발하였다.

최종 발표 기준 570개 복합 시험 조건에서 누적 완주율 91.40%를 기록하였으며, 기존 시스템 대비 개선 가능성과 잔여 위험 조건을 확인하였다. 다만 시뮬레이션 시험 범위를 넘어선 실차 안전성은 별도의 검증이 필요하다.

## 16. 근거 자료 및 범위

| 자료 | 활용한 범위 |
|---|---|
| 초기 설계 자료 4~15페이지 | 문제 정의, 기존 ROS2 아키텍처와 노드, 초기 SW 취약점 및 개발 범위 |
| 초기 설계 자료 16~19페이지 | REQ-ILL / REQ-BL / REQ-SH 요구사항, TC 및 공통 판정 |
| 초기 설계 자료 20~22페이지 | FMEA-Lite, V-Model FT·IT·VT, RTM 및 개발계획 |
| 최종 검증 자료 2~4페이지 | 위험 분석 재확인, 시험 변경사항, 실제 개발 프로세스 |
| 최종 검증 자료 5~13페이지 | 환경 시험 설계, 기준선 주행과 취약 환경·위치 분석 |
| 최종 검증 자료 14~17페이지 | Adaptive Gamma + CLAHE 및 상단 ROI 기반 경로 유지 설계·동작 |
| 최종 검증 자료 18~19페이지 | 발표 기준 전체 완주 기록, 밝기별 성능, 잔여 위험 및 제어 요청 |
| 최종 ROS2 워크스페이스 | 코드 경로, 노드·Topic, 알고리즘 구현값, 실행 구조, 패키징 한계 |

근거 자료: 초기 설계 발표자료, 최종 개발·검증 발표자료 및 최종 ROS2 워크스페이스.

README의 SW/IMP ID 및 RTM의 증거 상태는 포트폴리오에서 개발 흐름을 명확히 설명하기 위해 기존 자료를 재구성한 것이다. 원본 발표자료에 없던 공식 합격 기준, 별도 재현 시험 결과, 개별 팀원 담당 업무를 추가로 가정하지 않았다. 팀 공동 개발 결과이며 기반 코드·모델·외부 라이브러리의 원래 저작권 및 라이선스를 유지한다.
