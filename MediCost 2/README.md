# MediCost · 의료보험료 예측 및 시나리오 시뮬레이터

> 데이터과학과인공지능 개인과제 · **데이터 기반 예측 모델 + 서비스 소프트웨어 개발**
> 공개 데이터로 회귀 모델을 학습하고, 그 모델을 CLI 서비스(기능 A/B/C)로 구현한 결과물입니다.

| 항목 | 내용 |
|---|---|
| 데이터 | Medical Cost Personal Dataset (`data/insurance.csv`, 1,337건) |
| 목표변수 | `charges` — 1인당 연간 의료비(USD) |
| 모델 | Gradient Boosting (학습률 0.03 · 트리 200 · 깊이 2 · 리프 최소표본 3) |
| 성능 | 테스트 **R² = 0.9003**, MAE = 2,463 USD, RMSE = 4,280 USD |
| 구성 | `train.py`(학습·저장) + `app.py`(서비스) + `features.py`(공통 전처리) |

---

## 1. 실행 방법

```bash
pip install -r requirements.txt

python train.py      # 모델 학습 → models/charges_model.joblib 저장 (약 18초)
python app.py        # 메뉴 방식 실행
```

`app.py`는 인자 없이 실행하면 메뉴를 띄우고, 서브커맨드로 개별 기능을 실행합니다.
모델 학습은 최초 한 번만 하면 되고, 이후에는 `app.py`만 실행하면 됩니다.

---

## 2. 기능 A/B/C

### 기능 A · 단일 고객 의료보험료 예측

```bash
python app.py predict
# 또는 인자로 바로 실행
python app.py predict --age 45 --sex male --bmi 33.2 --children 2 --smoker yes --region northeast
```

```
  ▸ 예측 결과
    예상 의료보험료 : USD 42,566
    위험 등급       : 매우 높음  (전체 상위 25% 구간)
    전체 평균 대비  : +220.5%  (평균 USD 13,279)
```

위험 등급은 학습 데이터 의료비의 사분위수(q25/q50/q75)를 기준으로 4단계(낮음·보통·높음·매우 높음)로 나눕니다.

### 기능 B · CSV 파일 일괄 예측

```bash
python app.py batch data/sample_customers.csv --out reports/predictions.csv
```

- 필수 컬럼(`age, sex, bmi, children, smoker, region`)과 행별 값 범위를 검증하고, 문제가 있으면 몇 번째 행인지 알려줍니다.
- 결과 CSV에 `predicted_charges`, `risk_grade` 컬럼을 추가해 저장합니다(Excel 호환 `utf-8-sig`).
- 평균/최소/최대/중앙값, 흡연자·비흡연자 평균, 위험등급 분포, 상위 5건을 요약 출력합니다.

### 기능 C · 건강 개선 시나리오 시뮬레이션

```bash
python app.py simulate --age 45 --sex male --bmi 33.2 --children 2 --smoker yes --region northeast
```

| 시나리오 | 예측 의료비 | 절감액 | 절감률 |
|---|---|---|---|
| 현재 상태 | USD 42,566 | - | - |
| 금연 | USD 9,849 | USD 32,717 | +76.9% |
| 체중 5% 감량 (BMI 31.5) | USD 42,566 | USD 0 | +0.0% |
| 비만 탈출 (BMI 29.9) | USD 27,040 | USD 15,526 | +36.5% |
| 금연 + 비만 탈출 | USD 9,849 | USD 32,717 | +76.9% |
| 자녀 1명 추가 | USD 42,566 | USD 0 | +0.0% |

> BMI 는 30 부근에서 예측이 계단식으로 변합니다(모델이 학습한 구간 효과). 5% 감량처럼 임계값을 넘지 못하면
> 예측이 거의 바뀌지 않으며, 프로그램이 이 점을 안내 문구로 알려줍니다.

### 그 외

```bash
python app.py demo            # 3개 기능 연속 시연
python app.py predict --lang zh   # 중국어 출력
```

---

## 3. 폴더 구조

```
medcost/
├── app.py                     # 서비스: 기능 A/B/C + 메뉴 + 시연
├── train.py                   # 학습: 모델 비교 → 튜닝 → 평가 → 저장/그림
├── features.py                # 공통 특징공학 + 전처리 Pipeline
├── requirements.txt
├── data/
│   ├── insurance.csv          # 원본 데이터 (1,338행)
│   └── sample_customers.csv   # 기능 B 데모용 입력 (모델이 생성)
├── models/
│   └── charges_model.joblib   # 학습된 Pipeline + 메타데이터(joblib)
└── reports/
    ├── metrics.json           # 모델 비교표·최종 성능
    ├── eda_summary.json       # 데이터 기초통계
    ├── model_comparison.csv
    ├── demo_output.txt
    └── figures/               # 보고서 삽입용 그림 6장
```

---

## 4. 설계 메모

- **데이터 누수 방지**: 특징공학·표준화·원-핫 인코딩을 모두 `Pipeline` 안에 넣어, 교차검증의 각 폴드에서
  전처리가 학습 폴드에만 `fit` 되도록 했습니다.
- **특징 공학**: EDA에서 확인한 흡연×BMI 상호작용을 반영해 `bmi_smoker`, `age_smoker`, `is_obese`(BMI≥30)를 추가했습니다.
- **모델 선택**: 5개 후보(선형 2종 + 트리 3종)를 동일한 5-fold CV로 비교하고, 1위 모델에 `GridSearchCV`(24조합)를 적용했습니다.
  CV R² 0.8333 → **0.8460**.
- **모델 저장 단위**: 모델만 저장하지 않고 Pipeline 전체를 저장합니다. 서비스가 전처리를 재구현할 필요가 없고
  학습/서비스의 변환이 어긋날 수 없습니다.
- **입력 방어**: 범위·범주 검증을 통과하지 못하면 예외로 죽지 않고 오류 목록을 보여준 뒤 종료 코드 2를 반환합니다.
- **출력 정렬**: 한글(전각) 폭을 2칸으로 계산해 CLI 표가 깨지지 않게 정렬합니다.

---

## 5. 커밋 이력

| 커밋 | 내용 |
|---|---|
| `chore` | 프로젝트 초기 설정 및 데이터셋 추가 |
| `feat(train)` | 전처리 파이프라인 + 5개 회귀모델 비교·평가·저장 |
| `feat(A)` | 단일 고객 의료보험료 예측 |
| `feat(B)` | CSV 파일 일괄 예측 |
| `feat(C)` | 금연·체중 감량 시나리오 시뮬레이션 |
| `docs` | README 및 보고서 |

---

## 6. 참고자료

1. Lantz, B. (2013). *Machine Learning with R*. Packt Publishing. (insurance.csv 데이터 출처)
2. Medical Cost Personal Dataset — Kaggle: https://www.kaggle.com/datasets/mirichoi0218/insurance
3. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
4. Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. *Annals of Statistics*, 29(5).
5. scikit-learn User Guide — https://scikit-learn.org

> 본 저장소의 코드는 과제 요구사항에 따라 직접 작성했으며, 라이브러리 사용법은 공식 문서를 참고했습니다.
