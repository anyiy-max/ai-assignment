# -*- coding: utf-8 -*-
"""MediCost - 데이터 전처리 / 특징 공학 공통 모듈.

train.py(학습)와 app.py(서비스)가 완전히 같은 전처리를 쓰도록 분리했다.
joblib 으로 저장한 Pipeline 이 이 모듈의 add_features 함수를 참조하므로,
저장된 모델을 다시 불러올 때도 이 파일이 반드시 함께 있어야 한다.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ---------------------------------------------------------------- 상수 정의
TARGET_COL = "charges"

# 사용자가 입력하는 원본 컬럼 (모델의 입력 계약)
BASE_COLS = ["age", "sex", "bmi", "children", "smoker", "region"]

# 특징 공학 이후 모델에 실제로 들어가는 컬럼
NUMERIC_COLS = ["age", "bmi", "children", "bmi_smoker", "age_smoker", "is_obese"]
CATEGORICAL_COLS = ["sex", "smoker", "region"]

# 앱에서 입력값 검증에 쓰는 허용 범주
SEX_VALUES = ["female", "male"]
SMOKER_VALUES = ["yes", "no"]
REGION_VALUES = ["southwest", "southeast", "northwest", "northeast"]


# ---------------------------------------------------------------- 특징 공학
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """원본 6개 컬럼을 모델 입력용 특징으로 확장한다.

    추가하는 특징
      - bmi_smoker : BMI x 흡연여부. 흡연과 비만이 겹칠 때 보험료가
                     선형적으로 설명되지 않을 만큼 급증하는 상호작용을 잡아준다.
      - age_smoker : 나이 x 흡연여부. 고령 흡연자의 가파른 증가를 반영한다.
      - is_obese   : BMI 30 이상(비만) 이진 지표. EDA 에서 확인된 구간 효과.
    """
    out = df.copy()

    # 문자열 범주는 소문자/공백 제거로 정규화 (사용자 입력 오타 방어)
    for col in ("sex", "smoker", "region"):
        out[col] = out[col].astype(str).str.strip().str.lower()

    smoker_flag = (out["smoker"] == "yes").astype(float)
    out["bmi_smoker"] = out["bmi"].astype(float) * smoker_flag
    out["age_smoker"] = out["age"].astype(float) * smoker_flag
    out["is_obese"] = (out["bmi"].astype(float) >= 30).astype(float)
    return out


# ---------------------------------------------------------------- 전처리기
def build_preprocessor() -> ColumnTransformer:
    """수치형 표준화 + 범주형 원-핫 인코딩."""
    numeric = Pipeline([("scaler", StandardScaler())])
    categorical = Pipeline(
        [
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False),
            )
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_COLS),
            ("cat", categorical, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


def build_pipeline(estimator) -> Pipeline:
    """특징공학 -> 전처리 -> 회귀모델 을 하나로 묶은 Pipeline."""
    return Pipeline(
        [
            ("features", FunctionTransformer(add_features)),
            ("preprocess", build_preprocessor()),
            ("model", estimator),
        ]
    )
