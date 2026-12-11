**[2026-2][AI]_텀프로젝트3_21011917_공희철**

# 고속 주행 전방 충돌 경고를 위한 균형 거리 가중 기반 원거리 차량 단안 깊이 추정

**Distance-Balanced Loss for Long-Range Monocular Vehicle Depth Estimation toward High-Speed Collision Warning**

인공지능 텀프로젝트 #3 (2026-2) · 21011917 공희철

경량 단안 깊이 모델 YOLO26n-depth는 고속도로에서 150 m 넘는 차량을 22\~37% 가깝게 추정합니다. 학습 픽셀의 74%가 40 m 이내라서 손실이 가까운 도로에 쏠리기 때문입니다. 본 연구는 거리 구간별 픽셀 빈도의 역수로 가중하는 **균형 거리 가중 SILog(E5)** 를 제안합니다. 구조와 추론 비용은 그대로 두고, 테스트 세트 차량 AbsRel을 0.204에서 0.189로, 150 m 이상에서 18\~19% 줄였습니다.

---

## 1. 결과를 확인하는 세 가지 방법

| 방법 | 필요한 것 | 시간 | 재현하는 내용 |
|---|---|---|---|
| **A. 분석만 다시 계산** | Python (CPU) | 약 1분 | Table 1, Table 2, 4.2절 신뢰구간, 4.4절 경고 분석, Fig. 2 |
| **B. 테스트 평가 다시 실행** | Kaggle GPU + 가중치 | 약 45분 | Table 1, Fig. 3 (예측부터 다시) |
| **C. 처음부터 학습** | Kaggle GPU | 실험당 3\~4시간 | Table 2의 각 실험 |

### A. 분석만 다시 계산 (가장 빠름)
저장소에 들어 있는 차량별 예측 CSV(`results/`)로 논문의 표와 수치를 다시 계산합니다.

```bash
git clone https://github.com/Kongheechul/2026-2_AI_TermProject3_21011917.git
cd 2026-2_AI_TermProject3_21011917
pip install numpy pandas matplotlib jupyter
jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb   # 또는 Jupyter로 열어 전체 실행
```
`notebooks/analysis.ipynb`에 실행 결과가 이미 저장되어 있어, 열어 보기만 해도 확인할 수 있습니다. 그림은 `figures/`에 저장됩니다.

### B. 테스트 평가 다시 실행
1. Kaggle에서 새 노트북을 만들고 `notebooks/test_eval.ipynb`를 업로드합니다 (File → Import Notebook).
2. 오른쪽 패널: Accelerator = **GPU T4**, Internet = **On**, Input → Add Input → 데이터셋 **`kongheechul/2026-2ai`**
3. 노트북이 이 저장소를 자동으로 내려받아(`REPO_URL`) `src/` 코드와 `weights/`의 가중치를 사용합니다.
4. Run All. 출력 `test_summary.csv`가 Table 1, `qualitative_test.png`가 Fig. 3입니다.

### C. 처음부터 학습
1. `notebooks/train.ipynb`를 B와 같은 방법으로 Kaggle에 올리고 같은 설정을 합니다.
2. 설정 셀의 `EXPERIMENT`를 `Baseline`, `E1`, `E3`, `E4`, `S1a`, `B`, `E5`, `E6` 중 하나로 정하고 **Save Version → Save & Run All**로 실행합니다.
3. 학습이 끝나면 검증 세트 결과가 출력되고, `val_<실험>.csv`가 저장됩니다. 이 파일을 `results/val/`에 넣으면 A의 분석에 그대로 쓰입니다.
4. 테스트 평가는 B에서 Input에 학습한 노트북들을 추가하면 됩니다(Input → Your Work → Notebooks).

모든 실험은 시드 0으로 고정했지만, GPU 연산의 비결정성 때문에 다시 학습하면 소수 셋째 자리가 조금 달라질 수 있습니다. 논문 수치를 만든 실제 실행 기록은 `runs/`에 출력까지 그대로 남아 있습니다.

---

## 2. 저장소 구성

```
├── README.md
├── src/                         학습·평가 코드 (모든 노트북이 사용)
│   ├── yolo_depth_baseline.py
│   ├── ld_baseline.py
│   ├── depth_p2.py
│   └── depth_bins.py
├── notebooks/                   다시 실행하기 위한 정리본
│   ├── train.ipynb              실험 하나 학습 + 검증 평가 (EXPERIMENT로 선택)
│   ├── test_eval.ipynb          테스트 세트 평가 → Table 1, Fig. 3
│   └── analysis.ipynb           표·수치 재계산 → Table 1·2, 4.2절, 4.4절, Fig. 2 (실행 결과 포함)
├── runs/                        논문 결과를 만든 Kaggle 실행 기록 (출력 포함, 코드 수정 없음)
│   ├── 00_Baseline.ipynb … 07_E6_E5_bins.ipynb
│   └── 08_test_eval.ipynb
├── results/                     차량별 예측 CSV (analysis.ipynb 입력)
│   ├── val/val_<실험>.csv       검증 세트 8개 실험
│   └── test/test_<모델>.csv     테스트 세트 Baseline·E4·E5
├── weights/                     학습된 가중치 best_<모델>.pt (방법 B용)
└── figures/                     analysis.ipynb가 만든 그림
```

### src/ 코드 설명

| 파일 | 역할 |
|---|---|
| `yolo_depth_baseline.py` | 핵심 코드. 하위 명령 4개: `prepare`(CARLA 데이터를 Ultralytics 깊이 형식으로 연결), `train`(YOLO26n-depth 파인튜닝), `predict`(깊이맵 예측·저장), `eval`(차량별 거리 평가). 손실 실험은 Ultralytics의 `DepthLoss26`에서 SILog 항만 바꿔 끼워 구현합니다(`install_weighted_silog`). `--loss_gamma`, `--loss_alpha`로 거리 비례 가중(E1\~E4), `--loss_balance`로 균형 거리 가중(E5)을 켭니다. 균형 가중치는 `BAL_W = [0.27, 1.54, 2.45, 5.41, 22.24]` (구간 경계 40/80/150/250 m)입니다. 옵션을 주지 않으면 원래 손실과 똑같습니다. |
| `ld_baseline.py` | 차량별 거리 평가. 깊이맵에서 보이는 차량 영역 안 깊이의 하위 10% 값을 예측 거리로 읽고, 거리 구간별 AbsRel·RMSE·δ<1.25를 계산합니다. 학습 없는 기하 베이스라인(핀홀 크기 사전정보, 지면 평면)도 포함합니다. |
| `depth_p2.py` | S1a 실험용 구조. 깊이 헤드에 stride 4(P2) 특징을 잇는 스킵 연결을 추가합니다 (`--arch p2`). |
| `depth_bins.py` | B·E6 실험용 구조. 로그 깊이를 64개 구간으로 나눠 분류하는 헤드를 추가합니다 (`--arch bins`). |

### 논문 ↔ 파일 대응

| 논문 | 실행 기록 (`runs/`) | 다시 계산 |
|---|---|---|
| Table 1 (테스트 세트) | `08_test_eval.ipynb` | `analysis.ipynb` 1번 셀, `test_eval.ipynb` |
| Table 2: Baseline | `00_Baseline.ipynb` | `analysis.ipynb` 2번 셀, `train.ipynb` (`EXPERIMENT="Baseline"`) |
| Table 2: E1 (γ = 1) | `01_E1_gamma1.ipynb` | 〃 (`"E1"`) |
| Table 2: E3 (γ = 1, α = 2) | `02_E3_gamma1_alpha2.ipynb` | 〃 (`"E3"`) |
| Table 2: E4 (γ = 2) | `03_E4_gamma2.ipynb` | 〃 (`"E4"`) |
| Table 2: S1a (E4 + 스킵 연결) | `04_S1a_E4_P2skip.ipynb` | 〃 (`"S1a"`) |
| Table 2: B (E4 + 구간 분류 헤드) | `05_B_E4_bins.ipynb` | 〃 (`"B"`) |
| Table 2: **E5 (제안)** | `06_E5_balanced.ipynb` | 〃 (`"E5"`) |
| Table 2: E6 (E5 + 구간 분류 헤드) | `07_E6_E5_bins.ipynb` | 〃 (`"E6"`) |
| 4.2절 신뢰구간 (C0·C1) | `08_test_eval.ipynb` (C0) | `analysis.ipynb` 3번 셀 |
| 4.4절 경고 분석, Fig. 2 | – | `analysis.ipynb` 4·5번 셀 |
| Fig. 1 손실 비중 | – | `analysis.ipynb` 6번 셀 (데이터셋 필요) |
| Fig. 3 정성적 결과 | `08_test_eval.ipynb` | `test_eval.ipynb` |

`runs/`의 노트북은 개발 중 코드가 조금씩 늘어난 버전이라, 각 노트북 안의 `%%writefile` 셀에 그때의 코드가 들어 있습니다. `src/`는 마지막 버전이며, 새로 추가된 기능은 모두 옵션이라 옵션을 주지 않으면 이전 실험과 똑같이 동작합니다.

---

## 3. 데이터셋

- Kaggle: https://www.kaggle.com/datasets/kongheechul/2026-2ai
- CARLA 0.9.16 고속도로 맵(Town04, Town06)에서 수집한 정지 차량 접근 시퀀스 299개 (15,096장, 차량 74,584행)
- 카메라 1920×1080, 수평 화각 60°, 5 Hz. 시퀀스 단위로 학습 209 / 검증 45 / 테스트 45

```
dataset_kaggle/
├── images/<시퀀스>_<프레임>.jpg     RGB
├── depth/<시퀀스>_<프레임>.png      픽셀 단위 정답 깊이 (uint16, cm)
├── splits/{train,val,test}.txt      분할별 시퀀스 목록
├── vehicles.csv                     차량별 정답 (거리, 박스, 역할 target/lead/traffic, 같은 차로 여부 등)
└── sequences.csv                    시퀀스별 시나리오 정보
```

---

## 4. 실행 환경과 설정

- Kaggle Notebook, GPU Tesla T4, Python 3, **ultralytics 8.4.210** (노트북이 설치)
- 공개 사전학습 가중치 `yolo26n-depth.pt` (Ultralytics가 자동으로 내려받음)
- 모든 실험 공통: 입력 1024 px, 배치 8, AdamW lr 1e-4, 15에폭, 시드 0, 학습 시퀀스는 2장에 1장 사용
- 300 m를 넘는 깊이(하늘)는 정답에서 제외

---

## 5. 주요 결과 (`analysis.ipynb` 출력)

**Table 1. 테스트 세트 차량 AbsRel (C0)**

| 모델 | 전체 | 0\~40 m | 40\~80 m | 80\~150 m | 150\~250 m | 250 m+ | RMSE (m) | δ<1.25 | 로그 기울기 |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 0.204 | 0.149 | 0.151 | 0.177 | 0.234 | 0.342 | 50.2 | 0.614 | 0.833 |
| E4 (γ = 2) | 0.193 | 0.167 | 0.184 | 0.174 | 0.180 | 0.312 | 44.5 | 0.665 | 0.858 |
| **E5 (제안)** | **0.189** | 0.166 | 0.155 | 0.186 | **0.188** | **0.282** | **43.1** | **0.677** | **0.867** |

**Table 2. 검증 세트 제거 조사 (차량 AbsRel)**

| 실험 | 변경 | 전체 C0 | 전체 C1 | 40\~80 m | 150\~250 m | 250 m+ | 로그 기울기 |
|---|---|---|---|---|---|---|---|
| Baseline | 없음 | 0.211 | 0.218 | 0.155 | 0.243 | 0.367 | 0.828 |
| E1 | γ = 1 | 0.202 | 0.209 | 0.173 | 0.220 | 0.340 | 0.845 |
| E3 | γ = 1 + 비대칭 벌점 α = 2 | 0.208 | 0.215 | 0.166 | 0.232 | 0.355 | 0.842 |
| E4 | γ = 2 | 0.199 | 0.206 | 0.172 | 0.193 | 0.325 | 0.863 |
| S1a | E4 + stride 4 스킵 연결 | 0.203 | 0.209 | 0.173 | 0.201 | 0.337 | 0.854 |
| B | E4 + 로그 깊이 구간 분류 헤드 | 0.203 | 0.208 | 0.163 | 0.207 | 0.331 | 0.865 |
| **E5** | **균형 거리 가중** | **0.194** | **0.200** | **0.150** | **0.188** | **0.294** | **0.878** |
| E6 | E5 + 구간 분류 헤드 | 0.197 | 0.205 | 0.154 | 0.190 | 0.300 | 0.878 |

- **C0**: Ultralytics가 학습 때 검증 세트로 자동 보정한 스케일 그대로
- **C1**: 차량의 `정답/예측` 비율 중앙값으로 스케일을 다시 맞춘 결과 (검증 세트는 시퀀스 단위 5-겹 교차검증, 테스트는 검증 세트 전체의 값을 적용)
- 신뢰구간: 시퀀스 단위 부트스트랩 1,000회. E5 − Baseline 전체 AbsRel 차이 C0 −0.014 [−0.024, −0.004], C1 −0.014 [−0.025, −0.003]

**4.4절 정지 차량 경고 분석** (같은 차로 정지 타깃, 테스트 34개 시퀀스)
- 경고 안전거리 여유 M = (첫 경고 시점의 실제 거리) − (필요 거리 d_safe = v·1.5 s + v²/(2·6 m/s²))
- 검증 세트에서 헛경고 5% 이하로 정한 k (Baseline 0.97, E5 1.21)를 테스트에 적용했을 때, 필요 거리보다 늦게 경고한 시퀀스가 Baseline 12/34에서 E5 4/34로 줄었습니다. 자세한 수치와 Fig. 2는 `analysis.ipynb` 5번 셀에 있습니다.
