# -*- coding: utf-8 -*-
"""MediCost - 의료보험료 예측 모델 학습 스크립트.

실행 예
    python train.py                 # 기본 학습 + 하이퍼파라미터 탐색
    python train.py --no-tune       # 탐색 생략(빠른 확인용)

산출물
    models/charges_model.joblib     학습된 Pipeline + 메타데이터(joblib)
    reports/metrics.json            모델 비교표 / 최종 성능 (보고서용)
    reports/eda_summary.json        데이터 기초통계 (보고서용)
    reports/figures/*.png           보고서 삽입용 그림 6종
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from features import BASE_COLS, TARGET_COL, add_features, build_pipeline

# ---------------------------------------------------------------- 경로
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "insurance.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
FIG_DIR = REPORT_DIR / "figures"

KOREAN_FONTS = [
    "Malgun Gothic", "맑은 고딕", "NanumGothic", "AppleGothic",
    "Noto Sans CJK KR", "Noto Sans KR", "Gulim",
]


# ---------------------------------------------------------------- 유틸
def setup_console() -> None:
    """Windows 콘솔(cp949/cp936)에서 한글이 깨지거나 죽지 않도록 UTF-8 로 전환."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass


def setup_plot_style() -> bool:
    """한글 폰트가 있으면 한글 축 라벨을, 없으면 영문 라벨을 쓴다."""
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in KOREAN_FONTS:
        if name in available:
            plt.rcParams["font.family"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return True
    plt.rcParams["axes.unicode_minus"] = False
    return False


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate(estimator, X, y) -> dict:
    pred = estimator.predict(X)
    return {
        "r2": round(float(r2_score(y, pred)), 4),
        "mae": round(float(mean_absolute_error(y, pred)), 2),
        "rmse": round(rmse(y, pred), 2),
        "mape": round(mape(y, pred), 2),
    }


# ---------------------------------------------------------------- 그림
def make_figures(df: pd.DataFrame, comparison: pd.DataFrame, fitted, X_test, y_test, ko: bool) -> list[str]:
    """보고서에 넣을 그림 6장을 생성하고 파일 경로 목록을 돌려준다."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    L = (lambda a, b: a) if ko else (lambda a, b: b)
    saved: list[str] = []
    color_main, color_accent, color_gray = "#2f5d8a", "#c0504d", "#9aa5b1"

    # (1) 목표변수 분포
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
    axes[0].hist(df[TARGET_COL] / 1000, bins=30, color=color_main, edgecolor="white")
    axes[0].set_title(L("보험료(charges) 분포", "Distribution of charges"), fontsize=10)
    axes[0].set_xlabel(L("보험료 (천 USD)", "charges (k USD)"))
    axes[0].set_ylabel(L("고객 수", "count"))
    axes[1].boxplot(
        [df.loc[df.smoker == "no", TARGET_COL] / 1000, df.loc[df.smoker == "yes", TARGET_COL] / 1000],
        tick_labels=[L("비흡연", "non-smoker"), L("흡연", "smoker")],
        patch_artist=True,
        boxprops=dict(facecolor="#dce6f1", color=color_main),
        medianprops=dict(color=color_accent),
    )
    axes[1].set_title(L("흡연 여부별 보험료", "charges by smoking status"), fontsize=10)
    axes[1].set_ylabel(L("보험료 (천 USD)", "charges (k USD)"))
    fig.tight_layout()
    path = FIG_DIR / "fig1_target_distribution.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    saved.append(str(path))

    # (2) 상관 히트맵
    tmp = df.copy()
    tmp["smoker_flag"] = (tmp.smoker == "yes").astype(int)
    cols = ["age", "bmi", "children", "smoker_flag", TARGET_COL]
    corr = tmp[cols].corr()
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols, fontsize=9)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(corr.values[i, j]) > 0.55 else "black")
    ax.set_title(L("수치형 변수 상관계수", "Correlation matrix"), fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    path = FIG_DIR / "fig2_correlation.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    saved.append(str(path))

    # (3) BMI x 보험료 산점도 (흡연 여부로 색 구분)
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for flag, color, label in [("no", color_main, L("비흡연", "non-smoker")),
                               ("yes", color_accent, L("흡연", "smoker"))]:
        sub = df[df.smoker == flag]
        ax.scatter(sub["bmi"], sub[TARGET_COL] / 1000, s=12, alpha=0.65, color=color, label=label)
    ax.axvline(30, color=color_gray, linestyle="--", linewidth=1)
    ax.text(29.5, ax.get_ylim()[1] * 0.93, "BMI 30", fontsize=8, color=color_gray, ha="right")
    ax.set_xlabel("BMI")
    ax.set_ylabel(L("보험료 (천 USD)", "charges (k USD)"))
    ax.set_title(L("BMI와 보험료의 관계", "BMI vs charges"), fontsize=10)
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    path = FIG_DIR / "fig3_bmi_charges.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    saved.append(str(path))

    # (4) 모델 비교
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    order = comparison["model"].tolist()[::-1]
    values = comparison["cv_r2_mean"].tolist()[::-1]
    errors = comparison["cv_r2_std"].tolist()[::-1]
    colors = [color_accent if m == comparison.iloc[0]["model"] else color_main for m in order]
    ax.barh(order, values, xerr=errors, color=colors, height=0.6, error_kw=dict(ecolor=color_gray, capsize=3))
    ax.axvline(0.8, color=color_gray, linestyle="--", linewidth=1)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel(L("5-fold 교차검증 R²  (점선: 목표 0.80)", "5-fold CV R²  (dashed: target 0.80)"))
    ax.set_title(L("후보 모델 성능 비교", "Model comparison"), fontsize=10)
    ax.tick_params(labelsize=9)
    for i, v in enumerate(values):
        ax.text(0.412, i, f"{v:.3f}", va="center", ha="left", fontsize=8, color="white")
    fig.tight_layout()
    path = FIG_DIR / "fig4_model_comparison.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    saved.append(str(path))

    # (5) 예측값 vs 실제값
    pred = fitted.predict(X_test)
    fig, ax = plt.subplots(figsize=(4.9, 4.4))
    ax.scatter(y_test / 1000, pred / 1000, s=14, alpha=0.7, color=color_main)
    lim = [0, max(y_test.max(), pred.max()) / 1000 * 1.05]
    ax.plot(lim, lim, color=color_accent, linewidth=1.2, linestyle="--")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel(L("실제 보험료 (천 USD)", "actual (k USD)"))
    ax.set_ylabel(L("예측 보험료 (천 USD)", "predicted (k USD)"))
    ax.set_title(L("테스트셋 예측 결과", "Predicted vs actual"), fontsize=10)
    fig.tight_layout()
    path = FIG_DIR / "fig5_pred_vs_actual.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    saved.append(str(path))

    # (6) 변수 중요도 (순열 중요도)
    result = permutation_importance(fitted, X_test, y_test, n_repeats=10, random_state=42, scoring="r2")
    imp = pd.DataFrame({
        "feature": X_test.columns,
        "importance": result.importances_mean,
        "std": result.importances_std,
    }).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.barh(imp["feature"], imp["importance"], xerr=imp["std"], color=color_main, height=0.6,
            error_kw=dict(ecolor=color_gray, capsize=3))
    ax.set_xlabel(L("R² 감소량", "drop in R²"))
    ax.set_title(L("변수 중요도 (순열 중요도)", "Permutation importance"), fontsize=10)
    ax.tick_params(labelsize=9)
    fig.tight_layout()
    path = FIG_DIR / "fig6_importance.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    saved.append(str(path))

    return saved


# ---------------------------------------------------------------- 메인
def main() -> int:
    setup_console()
    ap = argparse.ArgumentParser(description="MediCost 모델 학습")
    ap.add_argument("--data", default=str(DATA_PATH), help="학습 데이터 CSV 경로")
    ap.add_argument("--test-size", type=float, default=0.2, help="테스트 비율 (기본 0.2)")
    ap.add_argument("--seed", type=int, default=42, help="난수 시드")
    ap.add_argument("--no-tune", action="store_true", help="GridSearch 생략")
    args = ap.parse_args()

    started = time.time()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ko = setup_plot_style()

    print("=" * 64)
    print(" MediCost · 의료보험료 예측 모델 학습")
    print("=" * 64)

    # -------------------------------------------------- 1) 데이터 확인
    df = pd.read_csv(args.data)
    raw_rows, raw_cols = df.shape
    missing = {c: int(df[c].isna().sum()) for c in df.columns}
    duplicated = int(df.duplicated().sum())
    if duplicated:
        df = df.drop_duplicates().reset_index(drop=True)

    print(f"[1/6] 데이터 로드: {raw_rows}행 x {raw_cols}열, 결측 {sum(missing.values())}개, 중복 {duplicated}건 제거")

    # -------------------------------------------------- 2) EDA 요약
    desc = {}
    for col in ["age", "bmi", "children", TARGET_COL]:
        s = df[col].astype(float)
        desc[col] = {
            "mean": round(float(s.mean()), 2),
            "std": round(float(s.std()), 2),
            "min": round(float(s.min()), 2),
            "q1": round(float(s.quantile(0.25)), 2),
            "median": round(float(s.median()), 2),
            "q3": round(float(s.quantile(0.75)), 2),
            "max": round(float(s.max()), 2),
        }

    smoker_stats = {}
    for flag in ["no", "yes"]:
        sub = df[df.smoker == flag][TARGET_COL]
        smoker_stats[flag] = {"n": int(sub.shape[0]), "mean": round(float(sub.mean()), 2)}

    corr = {
        "age": round(float(df["age"].corr(df[TARGET_COL])), 4),
        "bmi": round(float(df["bmi"].corr(df[TARGET_COL])), 4),
        "children": round(float(df["children"].corr(df[TARGET_COL])), 4),
        "smoker_flag": round(float((df.smoker == "yes").astype(int).corr(df[TARGET_COL])), 4),
    }

    eda = {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "raw_rows": int(raw_rows),
        "missing": missing,
        "duplicates": duplicated,
        "describe": desc,
        "smoker_stats": smoker_stats,
        "corr": corr,
        "sex_counts": {k: int(v) for k, v in df.sex.value_counts().items()},
        "region_counts": {k: int(v) for k, v in df.region.value_counts().items()},
        "mean_charges": round(float(df[TARGET_COL].mean()), 2),
        "median_charges": round(float(df[TARGET_COL].median()), 2),
        "quantiles": {
            "q25": round(float(df[TARGET_COL].quantile(0.25)), 2),
            "q50": round(float(df[TARGET_COL].quantile(0.50)), 2),
            "q75": round(float(df[TARGET_COL].quantile(0.75)), 2),
            "q90": round(float(df[TARGET_COL].quantile(0.90)), 2),
        },
    }
    print(f"[2/6] EDA 완료: 평균 보험료 {eda['mean_charges']:,.0f} USD, "
          f"흡연자 평균 {smoker_stats['yes']['mean']:,.0f} vs 비흡연 {smoker_stats['no']['mean']:,.0f} USD")

    # -------------------------------------------------- 3) 분할
    X = df[BASE_COLS]
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=args.seed)
    print(f"[3/6] 학습/테스트 분할: {len(X_train)}행 / {len(X_test)}행 (test_size={args.test_size})")

    # -------------------------------------------------- 4) 후보 모델 비교
    candidates = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=400, random_state=args.seed, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=args.seed),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(random_state=args.seed),
    }
    param_grids = {
        "Linear Regression": {},
        "Ridge Regression": {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
        "Random Forest": {
            "model__n_estimators": [300, 600],
            "model__max_depth": [6, 10, None],
            "model__min_samples_leaf": [1, 3, 5],
        },
        "Gradient Boosting": {
            "model__n_estimators": [200, 400],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [2, 3],
            "model__min_samples_leaf": [1, 3],
        },
        "Hist Gradient Boosting": {
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [3, None],
            "model__max_iter": [300, 500],
        },
    }

    rows = []
    for name, est in candidates.items():
        pipe = build_pipeline(est)
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
        pipe.fit(X_train, y_train)
        holdout = evaluate(pipe, X_test, y_test)
        rows.append({
            "model": name,
            "cv_r2_mean": round(float(scores.mean()), 4),
            "cv_r2_std": round(float(scores.std()), 4),
            "test_r2": holdout["r2"],
            "test_mae": holdout["mae"],
            "test_rmse": holdout["rmse"],
            "test_mape": holdout["mape"],
        })
        print(f"      - {name:<24} CV R² = {scores.mean():.4f} ± {scores.std():.4f}")

    comparison = pd.DataFrame(rows).sort_values("cv_r2_mean", ascending=False).reset_index(drop=True)
    best_name = comparison.iloc[0]["model"]
    print(f"[4/6] 모델 비교 완료: 최고 성능 = {best_name}")

    # -------------------------------------------------- 5) 하이퍼파라미터 탐색
    best_model = build_pipeline(candidates[best_name])
    best_params: dict = {}
    if args.no_tune or not param_grids[best_name]:
        best_model.fit(X_train, y_train)
        print("[5/6] 그리드 탐색 생략")
    else:
        search = GridSearchCV(
            best_model, param_grids[best_name], cv=cv, scoring="r2", n_jobs=-1, refit=True
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        best_params = {k: (v if not isinstance(v, np.generic) else v.item()) for k, v in search.best_params_.items()}
        print(f"[5/6] GridSearchCV 완료: {len(search.cv_results_['params'])}개 조합, "
              f"best CV R² = {search.best_score_:.4f}")
        print(f"      best params = {best_params}")

    # -------------------------------------------------- 6) 평가 + 저장
    final = evaluate(best_model, X_test, y_test)
    cv_scores = cross_val_score(best_model, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
    print(f"[6/6] 최종 평가 (테스트 {len(X_test)}건)")
    print(f"      R²   = {final['r2']:.4f}   (목표 0.80 이상 {'충족' if final['r2'] >= 0.8 else '미달'})")
    print(f"      MAE  = {final['mae']:,.2f} USD")
    print(f"      RMSE = {final['rmse']:,.2f} USD")
    print(f"      MAPE = {final['mape']:.2f} %")

    figures = make_figures(df, comparison, best_model, X_test, y_test, ko)

    bundle = {
        "pipeline": best_model,
        "model_name": best_name,
        "best_params": best_params,
        "metrics": final,
        "cv_r2_mean": round(float(cv_scores.mean()), 4),
        "cv_r2_std": round(float(cv_scores.std()), 4),
        "features": BASE_COLS,
        "target": TARGET_COL,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "charge_quantiles": eda["quantiles"],
        "mean_charges": eda["mean_charges"],
    }
    model_path = MODEL_DIR / "charges_model.joblib"
    joblib.dump(bundle, model_path, compress=3)

    metrics = {
        "best_model": best_name,
        "best_params": best_params,
        "final": final,
        "cv_r2_mean": bundle["cv_r2_mean"],
        "cv_r2_std": bundle["cv_r2_std"],
        "train_rows": bundle["train_rows"],
        "test_rows": bundle["test_rows"],
        "model_comparison": comparison.to_dict(orient="records"),
        "figures": figures,
    }
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPORT_DIR / "eda_summary.json").write_text(json.dumps(eda, ensure_ascii=False, indent=2), encoding="utf-8")
    comparison.to_csv(REPORT_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig")

    # 배치 예측 데모용 샘플 입력 (정답 컬럼 제외)
    df.sample(n=12, random_state=7)[BASE_COLS].to_csv(
        BASE_DIR / "data" / "sample_customers.csv", index=False, encoding="utf-8-sig"
    )

    print("-" * 64)
    print(f" 모델 저장 : {model_path.relative_to(BASE_DIR)}")
    print(f" 지표 저장 : reports/metrics.json")
    print(f" 그림 저장 : {len(figures)}장 (reports/figures)")
    print(f" 소요 시간 : {time.time() - started:.1f}초")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
