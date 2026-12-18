# SOTIF Autonomous Driving

### Gazebo 기반 SOTIF 관점의 자율주행 차선 인식 및 주행 제어 취약성 분석

**ROS2 Humble · Gazebo · YOLOv8 · Adaptive Gamma · CLAHE · Optical Flow**

<p align="center">
  <img src="assets/scenarios/original_camera.png" width="640" alt="Gazebo 전방 카메라 영상">
</p>

| 전체 시험 조건 | 기존 완주율 | 최종 누적 완주율 | 기록상 개선 폭 |
|:---:|:---:|:---:|:---:|
| **570** | **66.84%** | **91.40%** | **+24.56%p** |

## 1. 프로젝트 개요

실차 기반 자율주행 경진대회에서 개발한 카메라 기반 차선 추종 알고리즘을 Gazebo 시뮬레이션 환경으로 확장하여, 조명과 역광 변화에 따른 인지·제어 취약성을 분석한 팀 프로젝트이다.

정상 작동하는 인지 시스템도 환경 조건에 따라 차선을 정확히 인식하지 못할 수 있다는 SOTIF(Safety of the Intended Functionality, 의도된 기능의 안전) 관점에서 접근하였다. 기존 알고리즘의 취약 조건을 시험으로 확인하고, 영상 전처리 및 단기 경로 예측 제어를 추가한 후 동일 시험 조건에서 개선 효과를 검토하였다.

**목표**

- 환경 변화에 따른 차선 인식 및 주행 성능 저하를 정량적으로 평가
- 차선 검출 실패 및 곡선 구간 이탈의 취약 조건 분석
- Adaptive Gamma + CLAHE 영상 전처리로 영상 가시성 개선
- 상단 ROI와 Optical Flow를 활용하여 일시적인 검출 실패 시 기존 주행 경로 복원
- 시험 결과를 바탕으로 개선 성과 및 잔여 위험 조건 도출

선행 프로젝트: [2026 전국 대학생 AI 자율주행 경진대회](https://github.com/gyumin77/2026_AI_Autonomous_Driving_Competition)

> SOTIF 관점의 학습·개발 프로젝트이며, ISO 21448 적합성 인증 또는 실제 도로에서의 안전성 입증을 의미하지 않는다.

## 2. 개발 및 검증 프로세스

PBL1에서 위험 환경과 요구사항, 시험 판정 기준을 정의하고 PBL2에서 실제 시험과 개선 작업을 수행하였다.

```mermaid
flowchart TD
    R["위험 환경 선정 / 요구사항 정의"] --> T["570개 복합 환경 시험 설계"]
    T --> A["기존 시스템 기준 성능 시험"]
    A --> B["실패 유형 및 취약 환경 분석"]
    B --> C["개선 방향 및 검증 기준 선정"]
    C --> D["영상 개선 및 경로 유지 알고리즘 구현"]
    D --> E["동일 시험 조건 재검증"]
    E --> F["잔여 실패 원인 분석 및 보완"]
    F --> G["최종 결과 및 한계 정리"]
```

| 구분 | PBL1 계획 | PBL2 적용 |
|---|---|---|
| 환경 설계 | 조도·색상, 역광, 그림자 개별 설계 | 밝기·색상·역광 복합 570조건 |
| 주행 목표 | 3바퀴 완주 | 2바퀴 연속 완주 |
| 반복 시험 | 동일 조건 3회 실시 | 조건당 최대 3회, 성공 시 조기 종료 |
| 평가 항목 | 검출·완주·이탈·조향 | 경로 복원, 제어 상태, 거부 원인 등 추가 |

## 3. 시뮬레이션 및 시험 환경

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

### 3.1 상대 밝기 및 조명 색상

- 상대 밝기: 30%~140%, 총 10단계
- 조명 색상: 백색, 냉백색, 황색 (3종)
- 저조도에서 차선 가시성 저하, 고조도에서 대비 저하 및 영상 포화 가능성을 분석

<table>
<tr>
<td align="center"><img src="assets/scenarios/brightness_levels.png" width="380" alt="상대 밝기 조건"><br>밝기 변화</td>
<td align="center"><img src="assets/scenarios/light_colors.png" width="430" alt="조명 색상 조건"><br>색상 변화</td>
</tr>
</table>

### 3.2 역광 조건

영상 상·중·하단과 좌·중·우의 조합으로 9개 위치를 정의하고, 역광 강도는 0.35와 0.70의 2단계로 설정하였다. 역광 없음 조건을 포함하여 총 19개 역광 조건을 구성하였다.

<table>
<tr>
<td align="center"><img src="assets/scenarios/glare_positions.png" width="430" alt="역광 위치"><br>9개 역광 위치</td>
<td align="center"><img src="assets/scenarios/glare_strength.png" width="420" alt="역광 강도"><br>2개 역광 강도</td>
</tr>
</table>

### 3.3 복합 시험 조건

**밝기 10 × 색상 3 × 역광 19 = 570개 복합 조건**

<table>
<tr>
<td align="center"><img src="assets/scenarios/combined_1.png" width="260" alt="복합 환경 1"></td>
<td align="center"><img src="assets/scenarios/combined_2.png" width="260" alt="복합 환경 2"></td>
<td align="center"><img src="assets/scenarios/combined_3.png" width="260" alt="복합 환경 3"></td>
</tr>
</table>

그림자 환경은 초기 위험 분석과 시험 설계에 포함되었으나, 최종 570개 복합 시험의 구성에는 포함되지 않았다. 그림자 시험은 후속 검증 과제로 남겼다.

## 4. 기존 시스템 및 기준 성능

기존 차선 추종 알고리즘은 YOLOv8 Segmentation으로 차선 영역을 인식하고 BEV 변환, 하단 ROI 중심점 추출, 경로 보간 및 조향 계산을 수행한다.

- BEV 해상도: 640 × 480 px
- 하단 ROI: y=300~479
- 조향 목표점: BEV 기준 y=320, 380, 440
- 기존 방식의 한계: 현재 프레임에서 유효한 차선 검출 결과를 얻지 못하면 새로운 조향 목표점 계산이 어려움

### 4.1 기준 성능

<p align="center">
  <img src="assets/results/baseline_summary.png" width="780" alt="A 기존 시스템 시험 결과">
</p>

기존 시스템 A는 전체 570개 조건 중 381개를 완주하여 66.84%의 성공률을 기록하였다. 실패 조건은 189개였다.

### 4.2 환경별 취약성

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

### 4.3 차선 이탈 위치 분석

<p align="center">
  <img src="assets/results/baseline_departure_positions.png" width="540" alt="트랙의 차선 이탈 발생 위치">
</p>

PBL2 발표자료 기준 기존 시스템의 차선 이탈 189건 중 132건이 S자 곡선 구간에 집중되었다. 이에 따라 영상 품질 개선과 연속 곡선에서의 경로 유지라는 두 가지 개선 방향을 수립하였다.

## 5. 개선 1 — Adaptive Gamma + CLAHE

### 5.1 Gamma 보정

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

### 5.2 CLAHE (Contrast Limited Adaptive Histogram Equalization)

영상을 작은 영역(Tile)으로 나누어 국부 명암 대비를 개선한다. 대비 증폭에 제한을 두어 히스토그램 평활화 과정에서 발생할 수 있는 과도한 노이즈 증폭을 완화한다.

Gamma가 전체 밝기를 보정한다면, CLAHE는 차선과 노면의 국부적인 밝기 차이를 개선하는 역할을 한다.

### 5.3 적용 구조 및 영상 비교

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

## 6. 개선 2 — 상단 ROI 기반 차선 유지 알고리즘

### 6.1 기존 방식과 개선 방식

기존에는 640×480 BEV 영상의 하단 ROI에서 추출한 3개 중심점만 조향 계산에 활용하였다. 검출에 성공한 프레임의 상단 ROI에는 차량 앞쪽의 경로가 포함되어 있지만, 기존 주행 제어에서는 사용하지 않았다.

| 영역 | 좌표 범위 | 기존 방식 | 개선 방식 |
|---|---|---|---|
| 상단 ROI | y=0~299 | 미사용 | 전방 차선 중심 경로 저장 |
| 하단 ROI | y=300~479 | 목표점 3개 계산 | 정상 검출 또는 복원 경로에서 목표점 계산 |

### 6.2 정상 검출 시 경로 저장

YOLO에서 차선 검출에 성공한 경우 차선 영역을 BEV로 변환하고 상단과 하단을 포함한 차선 중심 경로를 저장한다. 이후 일시적인 검출 실패가 발생하더라도 이전에 관측한 전방 경로를 활용할 수 있게 한다.

### 6.3 Optical Flow 기반 경로 좌표 보정

연속 영상의 특징점 이동을 Optical Flow로 추적하고 RANSAC으로 이상점을 제거한다. 유효한 이동 정보로 차량 시점의 변화를 추정하여 저장 경로의 좌표를 현재 프레임 기준으로 보정한다.

이 과정은 저장된 경로를 그대로 고정하여 사용하는 것이 아니라 차량 이동에 맞춰 갱신하는 단기 예측 방식이다. **실제 구현 —** [r7_core.py](src/sotif_final_pkg/runtime/sotif_tests/sotif_validation/d2_r7/r7_core.py), [r7_shadow.py](src/sotif_final_pkg/runtime/sotif_tests/sotif_validation/d2_r7/r7_shadow.py)

- BEV 영상에서 Shi–Tomasi 특징점을 최대 400개 추출하고 피라미드 Lucas–Kanade Optical Flow로 프레임 간 이동을 추적한다.
- 정방향/역방향 추적 오차가 1.5픽셀 미만인 대응점 중 최소 12개를 확보한다.
- 지면 좌표계로 투영한 대응점에 RANSAC을 적용한 뒤 강체 이동(회전·병진)을 추정한다.
- 누적 변환 행렬을 이용하여 정상 검출 시점의 차선 경로를 현재 시점으로 이동시킨다.
- 변환 경로에서 y=320/380/440에 해당하는 x좌표를 보간한다. 경로가 불연속이거나 좌표 범위를 벗어나거나 변환의 신뢰도가 낮으면 사용을 거부한다.
- 최종 통합 제어기에서 앵커 경로의 유효 시간은 최대 0.28초, 추적 프레임 간격의 허용 한계는 0.10초로 제한한다.

### 6.4 검출 실패 시 목표점 복원 및 조향 제어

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

위 구성도는 PBL2 발표자료의 알고리즘 개념을 정리한 것이다. 복원이 불가능한 경우의 구체적인 정지·제어 정책까지 검증했다는 의미는 아니다.

## 7. 전체 주행 성능 비교

최종 PBL2 발표자료의 A/B/C 결과를 기준으로 한다. 여기서 A는 환경 필터만 적용한 기존 주행, B는 실제 내부 실험 C(Adaptive Gamma + CLAHE), C는 실제 내부 실험 D(차선 유지까지 적용)에 대응한다. 내부 실험 B(고정 Gamma)는 발표 결과 비교에서 제외하였다.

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

### 7.1 밝기별 주행 성능

<p align="center">
  <img src="assets/results/brightness_abc.png" width="800" alt="A B C 밝기별 주행 성공률">
</p>

- 밝기 30~40%: B와 C 모두 114/114조건 완주
- 최종 C의 밝기 30~50%: 171/171조건 완주 (100%)
- 상단 ROI 활용 제어 요청: 19,248회

제어 요청 횟수는 차선 유지 기능이 요청된 기록이며, 개별 요청의 성공이나 안전성이 모두 검증되었다는 의미는 아니다.

## 8. 최종 잔여 한계

최종 49개 미완주 조건에서 나타난 주요 취약 환경은 다음과 같다.

| 환경 | 최종 실패 조건 중 해당 건수 | 해당 환경의 완주율 |
|---|---:|---:|
| 황색 광원 | 47 / 49 | 75.26% |
| 하단 역광 | 30 / 49 | 83.33% |
| 밝기 140% | 14 / 49 | 75.44% |

하나의 실패 조건이 여러 환경 특성에 동시에 해당할 수 있으므로 위 건수는 상호 배타적인 분류가 아니다.

### 향후 개선 방향

1. 황색 광원에서의 색상 및 대비 보정 개선
2. 하단 역광과 고조도에서 차선 인식 성능 보완
3. 그림자 환경에 대한 추가 시험
4. 저장 경로 복원 및 유효성 판단의 실패 유형 세분화
5. 시뮬레이션 결과의 실제 차량 적용 가능성 검토

## 9. 결론

환경 변화로 인한 영상 인식 품질 저하와 일시적인 차선 검출 실패라는 두 가지 취약성에 대응하기 위해 Adaptive Gamma + CLAHE와 상단 ROI 기반 경로 유지 알고리즘을 개발하였다.

최종 발표 기준 570개 복합 시험 조건에서 누적 완주율 91.40%를 기록하였으며, 기존 시스템 대비 개선 가능성과 잔여 위험 조건을 확인하였다. 다만 시뮬레이션 시험 범위를 넘어선 실차 안전성은 별도의 검증이 필요하다.

## 10. 최종 ROS2 구현

대회에서 사용한 기반 ROS2 패키지 5개와 최종 SOTIF 실행 패키지 `sotif_final_pkg`를 하나의 Gazebo 전용 워크스페이스에 구성하였다. 기존 차선 인식·경로 계산 모듈을 재사용하되, 통합 launch는 별도 필터·감마·YOLO·경로 유지·명령 검증 프로세스를 실행한다.

### 10.1 저장소 구성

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

### 10.2 실제 노드·Topic 연결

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

### 10.3 정상·예측 조향 및 명령 검증

정상 검출 경로에서는 기존 차선 중심점과 조향 계산을 재사용한다. [r7_original_logic.py](src/sotif_final_pkg/runtime/sotif_tests/camera_filter_r7_570/r7_original_logic.py)의 `path_and_command()`은 하단 ROI 좌표 20/80/140 (BEV 전체 좌표 320/380/440)에서 얻은 중심점과 차량 기준점을 사용하여 자연 3차 스플라인으로 100개 경로 샘플을 계산한다. 경로 끝부분의 기울기를 계산하여 기존 조향 단계로 변환한다. R7 예측 경로에서도 동일한 조향 계산을 사용한다.

최종 통합 제어기는 다음과 같이 구분하여 명령을 요청한다.

- `NORMAL`: 정상 검출 결과로 조향.
- `R7_PREDICTED`: 현재 영상에 대해 유효한 복원 경로로 조향.
- `STOP`: 유효한 제어 입력이 없을 때 0속도 요청.

명령 메시지는 `geometry_msgs/msg/TwistStamped`이고 원래 검출 앵커의 시각을 유지한다. Guard는 `/clock`을 바탕으로 원본 검출의 유효 시간 0.28초, 요청 수신 유효 시간 0.18초, 속도·조향 범위 및 발행자 중복 여부를 검사하고 `geometry_msgs/msg/Twist`를 `/cmd_vel`에 발행한다. 기본 주행 속도는 약 4.41 m/s이다.

**중요한 제한:** 현재 Guard에는 특정 STOP 요청 또는 만료된 검출 명령 조건에서 마지막 유효 명령을 유지하는 `SIM_HOLD_LAST` 정책이 있다. 따라서 모든 차선 상실 시 즉시 정지하는 안전 제어기가 아니며 실제 차량에서는 사용하지 않는다.

### 10.4 시험 설계 및 기록 소스

| 파일 | 역할 |
|---|---|
| [cases_570.csv](src/sotif_final_pkg/runtime/sotif_tests/camera_filter_570/cases_570.csv) | 570개 시험 조건 정의 (결과 CSV가 아님) |
| [effects_fast_v3.py](src/sotif_final_pkg/runtime/sotif_tests/camera_filter_570/effects_fast_v3.py) | 환경 변화 영상 처리 |
| [run_r7_2laps_3tries.py](src/sotif_final_pkg/runtime/sotif_tests/camera_filter_r7_570/run_r7_2laps_3tries.py) | 두 바퀴/최대 3회 재시험 runner |
| [lane_monitor_node.py](src/sotif_final_pkg/runtime/lane_monitor/lane_monitor_node.py) | 시뮬레이션 차선 이탈 판정 및 기록 |
| [final_driving.launch.py](src/sotif_final_pkg/launch/final_driving.launch.py) | 최종 실험 주행 스택 구동 |
| [manifest.json](manifest.json) | 기준 시험에서 확인한 소스 해시 및 패키징 기록 |

시험 결과 수치는 발표자료를 기준으로 작성했다. 이 배포본은 최종 주행용 패키징이며 전체 570조건 자동 반복시험 도구를 독립적으로 실행 가능하다고 보증하지 않는다. 별도의 실험 결과 CSV가 제공되지 않았으므로 여기에는 새 통계 분석을 추가하지 않았다.

## 11. 개발 환경 및 실행 방법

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

## 12. 자료 출처

- `모빌리티제작실습1_PBL2.pptx` (최종 발표자료): 시험 설계, 알고리즘 개요, 시각 자료 및 최종 성능 기록
- `AI_driving_final_fixed.zip`: 최종 ROS2 워크스페이스의 코드 구조와 구현값 확인에 사용.
- 팀 공동 개발 프로젝트의 자료이며, 기반 코드 및 외부 라이브러리의 원래 저작권과 라이선스를 유지한다.
