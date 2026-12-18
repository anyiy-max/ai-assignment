# -*- coding: utf-8 -*-
"""MediCost - 의료보험료 예측 CLI 서비스.

train.py 가 joblib 으로 저장한 모델(models/charges_model.joblib)을 읽어
사용자 입력을 받아 예측 서비스를 제공한다.

사용 예
    python app.py                       # 메뉴 방식으로 실행
    python app.py predict               # 기능 A: 대화형 단일 예측
    python app.py predict --age 35 --sex male --bmi 28.5 --children 2 --smoker no --region southeast
    python app.py demo                  # 제출용 시연(3개 기능 자동 실행)
"""
from __future__ import annotations

import argparse
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from features import BASE_COLS, REGION_VALUES, SEX_VALUES, SMOKER_VALUES

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "charges_model.joblib"
REPORT_DIR = BASE_DIR / "reports"

# 출력 언어: 기본 한국어, --lang zh 로 중국어 전환
LANG = "ko"


def T(ko: str, zh: str) -> str:
    """이중 언어 문자열 선택."""
    return ko if LANG == "ko" else zh


# ---------------------------------------------------------------- 출력 유틸
def setup_console() -> None:
    """Windows 콘솔 코드페이지에서 한글이 깨지거나 예외가 나지 않도록 UTF-8 로 전환."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass


def disp_width(text: str) -> int:
    """한글/한자(전각)를 2칸으로 계산한 표시 폭."""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def pad(text: str, width: int, align: str = "left") -> str:
    text = str(text)
    space = max(0, width - disp_width(text))
    if align == "right":
        return " " * space + text
    if align == "center":
        left = space // 2
        return " " * left + text + " " * (space - left)
    return text + " " * space


def rule(char: str = "─", width: int = 72) -> str:
    return char * width


def title(text: str, width: int = 72) -> None:
    print()
    print(rule())
    print(" " + text)
    print(rule())


def table(headers: list[str], rows: list[list[str]], aligns: list[str] | None = None) -> None:
    """전각 문자 폭을 고려한 간단한 텍스트 표 출력."""
    aligns = aligns or ["left"] * len(headers)
    all_rows = [[str(c) for c in r] for r in rows]
    widths = [
        max([disp_width(str(headers[i]))] + [disp_width(r[i]) for r in all_rows])
        for i in range(len(headers))
    ]
    print("  ".join(pad(str(headers[i]), widths[i], aligns[i]) for i in range(len(headers))))
    print("  ".join("─" * widths[i] for i in range(len(headers))))
    for row in all_rows:
        print("  ".join(pad(row[i], widths[i], aligns[i]) for i in range(len(headers))))


def money(value: float) -> str:
    return f"USD {value:,.0f}"


# ---------------------------------------------------------------- 모델 로드
def load_bundle() -> dict:
    if not MODEL_PATH.exists():
        print(T("✗ 학습된 모델 파일이 없습니다.", "✗ 找不到已训练的模型文件。"))
        print(T(f"  먼저 `python train.py` 를 실행해 주세요. (필요 경로: {MODEL_PATH})",
                f"  请先运行 `python train.py`。（需要路径：{MODEL_PATH}）"))
        raise SystemExit(1)
    return joblib.load(MODEL_PATH)


# ---------------------------------------------------------------- 입력 검증
def validate(age, bmi, children, sex, smoker, region) -> dict:
    """입력값을 검증하고 표준화된 레코드를 돌려준다. 오류가 있으면 ValueError."""
    errors: list[str] = []
    try:
        age = float(age)
    except (TypeError, ValueError):
        raise ValueError(T("나이는 숫자여야 합니다.", "年龄必须是数字。"))
    try:
        bmi = float(bmi)
    except (TypeError, ValueError):
        raise ValueError(T("BMI 는 숫자여야 합니다.", "BMI 必须是数字。"))
    try:
        children = int(float(children))
    except (TypeError, ValueError):
        raise ValueError(T("자녀 수는 정수여야 합니다.", "子女数必须是整数。"))

    if not 18 <= age <= 100:
        errors.append(T("나이는 18~100 사이여야 합니다.", "年龄须在 18~100 之间。"))
    if not 10 <= bmi <= 60:
        errors.append(T("BMI 는 10~60 사이여야 합니다.", "BMI 须在 10~60 之间。"))
    if not 0 <= children <= 10:
        errors.append(T("자녀 수는 0~10 사이여야 합니다.", "子女数须在 0~10 之间。"))

    sex = str(sex).strip().lower()
    smoker = str(smoker).strip().lower()
    region = str(region).strip().lower()
    if sex not in SEX_VALUES:
        errors.append(T(f"성별은 {SEX_VALUES} 중 하나여야 합니다.", f"性别须为 {SEX_VALUES} 之一。"))
    if smoker not in SMOKER_VALUES:
        errors.append(T(f"흡연 여부는 {SMOKER_VALUES} 중 하나여야 합니다.", f"是否吸烟须为 {SMOKER_VALUES} 之一。"))
    if region not in REGION_VALUES:
        errors.append(T(f"지역은 {REGION_VALUES} 중 하나여야 합니다.", f"地区须为 {REGION_VALUES} 之一。"))

    if errors:
        raise ValueError("\n".join("  - " + e for e in errors))

    return {"age": age, "sex": sex, "bmi": bmi, "children": children,
            "smoker": smoker, "region": region}


def to_frame(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(records, columns=BASE_COLS)


# ---------------------------------------------------------------- 위험 등급
def risk_grade(pred: float, quantiles: dict) -> tuple[str, str]:
    q25, q50, q75 = quantiles["q25"], quantiles["q50"], quantiles["q75"]
    if pred < q25:
        return T("낮음", "低"), T("전체 하위 25% 구간", "全体后 25% 区间")
    if pred < q50:
        return T("보통", "中低"), T("전체 25~50% 구간", "全体 25~50% 区间")
    if pred < q75:
        return T("높음", "中高"), T("전체 50~75% 구간", "全体 50~75% 区间")
    return T("매우 높음", "高"), T("전체 상위 25% 구간", "全体前 25% 区间")


def show_record(rec: dict) -> None:
    labels = [
        (T("나이", "年龄"), f"{rec['age']:.0f}{T('세', '岁')}"),
        (T("성별", "性别"), rec["sex"]),
        ("BMI", f"{rec['bmi']:.1f}"),
        (T("자녀 수", "子女数"), f"{rec['children']}"),
        (T("흡연", "吸烟"), rec["smoker"]),
        (T("지역", "地区"), rec["region"]),
    ]
    print("  " + " | ".join(f"{k}: {v}" for k, v in labels))


def prompt_record(default: dict | None = None) -> dict:
    """대화형으로 한 건의 고객 정보를 입력받는다."""
    d = default or {"age": 35, "sex": "male", "bmi": 28.5, "children": 1,
                    "smoker": "no", "region": "southeast"}
    print(T("\n고객 정보를 입력하세요. (Enter 만 누르면 [ ] 안의 기본값 사용)",
            "\n请输入客户信息。（直接回车使用 [ ] 内默认值）"))

    def ask(key, label, cast=str):
        raw = input(f"  {label} [{d[key]}]: ").strip()
        return cast(raw) if raw else d[key]

    age = ask("age", T("나이", "年龄"), float)
    sex = ask("sex", T(f"성별 {SEX_VALUES}", f"性别 {SEX_VALUES}"))
    bmi = ask("bmi", "BMI", float)
    children = ask("children", T("자녀 수", "子女数"), float)
    smoker = ask("smoker", T(f"흡연 여부 {SMOKER_VALUES}", f"是否吸烟 {SMOKER_VALUES}"))
    region = ask("region", T(f"지역 {REGION_VALUES}", f"地区 {REGION_VALUES}"))
    return validate(age, bmi, children, sex, smoker, region)


# ---------------------------------------------------------------- 기능 A
def feature_a(args, bundle: dict) -> None:
    """기능 A : 단일 고객 의료보험료 예측."""
    title(T("기능 A · 단일 고객 의료보험료 예측", "功能 A · 单人医疗费用预测"))

    if args.age is not None:
        rec = validate(args.age, args.bmi, args.children, args.sex, args.smoker, args.region)
    else:
        rec = prompt_record()

    pred = float(bundle["pipeline"].predict(to_frame([rec]))[0])
    grade, band = risk_grade(pred, bundle["charge_quantiles"])
    avg = bundle["mean_charges"]

    print()
    print(T("  ▸ 입력 정보", "  ▸ 输入信息"))
    show_record(rec)
    print()
    print(T("  ▸ 예측 결과", "  ▸ 预测结果"))
    print(f"    {T('예상 의료보험료', '预计医疗费用')} : {money(pred)}")
    print(f"    {T('위험 등급', '风险等级')}       : {grade}  ({band})")
    diff = (pred - avg) / avg * 100
    print(f"    {T('전체 평균 대비', '相对全体均值')}  : {diff:+.1f}%  "
          f"({T('평균', '均值')} {money(avg)})")

    # 결과 해석 한 줄
    if rec["smoker"] == "yes" and rec["bmi"] >= 30:
        note = T("흡연과 비만이 동시에 존재해 보험료가 크게 상승하는 조합입니다.",
                 "吸烟与肥胖同时存在，是费用显著上升的组合。")
    elif rec["smoker"] == "yes":
        note = T("흡연은 이 데이터에서 보험료를 가장 크게 올리는 요인입니다.",
                 "吸烟是该数据中推高费用最主要的因素。")
    elif rec["bmi"] >= 30:
        note = T("비만(BMI 30 이상) 구간에 해당해 비흡연자 평균보다 높게 예측되었습니다.",
                 "处于肥胖区间（BMI≥30），预测值高于不吸烟者均值。")
    else:
        note = T("일반적인 위험 구간에 해당합니다.", "属于一般风险区间。")
    print(f"    {T('해석', '说明')}           : {note}")
    print()


# ---------------------------------------------------------------- 기능 B
def load_batch(path: str) -> pd.DataFrame:
    """배치 입력 CSV 를 읽고 필수 컬럼을 확인한다."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(
            T(f"입력 파일을 찾을 수 없습니다: {src}", f"找不到输入文件：{src}")
        )
    df = pd.read_csv(src)
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in BASE_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            T(f"필수 컬럼이 없습니다: {missing}\n  필요 컬럼: {BASE_COLS}",
              f"缺少必需列：{missing}\n  需要列：{BASE_COLS}")
        )
    return df


def feature_b(args, bundle: dict) -> None:
    """기능 B : CSV 파일 일괄 예측 (건강검진/보험 청구 목록 등)."""
    title(T("기능 B · CSV 파일 일괄 예측", "功能 B · CSV 批量预测"))

    try:
        df = load_batch(args.input)
    except (FileNotFoundError, ValueError) as exc:
        print(T("  ✗ ", "  ✗ ") + str(exc))
        return

    # 행 단위 검증 (몇 번째 줄이 잘못됐는지 알려준다)
    records, errors = [], []
    for pos, row in df.iterrows():
        try:
            records.append(validate(row["age"], row["bmi"], row["children"],
                                    row["sex"], row["smoker"], row["region"]))
        except ValueError as exc:
            errors.append(f"{int(pos) + 2} {T('행', '行')}: {str(exc).replace(chr(10), ' ')}")
    if errors:
        print(T("  ✗ 입력이 올바르지 않은 행이 있어 배치를 중단했습니다.",
                "  ✗ 存在非法行，已中止批量预测。"))
        for err in errors[:10]:
            print("    -", err)
        if len(errors) > 10:
            print(T(f"    ... 외 {len(errors) - 10}건", f"    ... 另有 {len(errors) - 10} 条"))
        return

    preds = bundle["pipeline"].predict(to_frame(records))
    out = Path(args.out) if args.out else REPORT_DIR / f"predictions_{datetime.now():%Y%m%d_%H%M%S}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    result = df.copy()
    result["predicted_charges"] = preds.round(2)
    result["risk_grade"] = [risk_grade(p, bundle["charge_quantiles"])[0] for p in preds]
    result.to_csv(out, index=False, encoding="utf-8-sig")

    print(T(f"\n  입력 파일 : {args.input}", f"\n  输入文件 : {args.input}"))
    print(T(f"  예측 건수 : {len(result)}건", f"  预测条数 : {len(result)} 条"))
    print(T(f"  결과 저장 : {out}", f"  结果保存 : {out}"))

    # 요약 통계
    title(T("  ▸ 요약 통계", "  ▸ 汇总统计"), width=72)
    summary_rows = [
        [T("평균 예측 보험료", "平均预测费用"), money(float(preds.mean()))],
        [T("최소 / 최대", "最小 / 最大"), f"{money(float(preds.min()))} / {money(float(preds.max()))}"],
        [T("중앙값", "中位数"), money(float(pd.Series(preds).median()))],
    ]
    smoker_mask = result["smoker"].astype(str).str.strip().str.lower() == "yes"
    if smoker_mask.any():
        summary_rows.append([T("흡연자 평균", "吸烟者均值"), money(float(preds[smoker_mask.values].mean()))])
    if (~smoker_mask).any():
        summary_rows.append([T("비흡연자 평균", "不吸烟者均值"), money(float(preds[~smoker_mask.values].mean()))])
    table([T("항목", "项目"), T("값", "数值")], summary_rows, ["left", "right"])

    # 위험등급 분포
    print()
    counts = result["risk_grade"].value_counts()
    dist_rows = [[grade, f"{int(counts.get(grade, 0))}" + T("건", " 条")] for grade in
                 [T("낮음", "低"), T("보통", "中低"), T("높음", "中高"), T("매우 높음", "高")]]
    table([T("위험 등급", "风险等级"), T("건수", "条数")], dist_rows, ["left", "right"])

    # 상위 위험 고객
    print()
    print(T("  ▸ 예측 보험료 상위 5건", "  ▸ 预测费用最高的 5 条"))
    top = result.nlargest(5, "predicted_charges")
    table(
        [T("나이", "年龄"), "BMI", T("자녀", "子女"), T("흡연", "吸烟"), T("지역", "地区"),
         T("예측 보험료", "预测费用"), T("등급", "等级")],
        [[f"{int(r['age'])}", f"{float(r['bmi']):.1f}", f"{int(r['children'])}",
          str(r["smoker"]), str(r["region"]), money(float(r["predicted_charges"])),
          str(r["risk_grade"])] for _, r in top.iterrows()],
        ["right", "right", "right", "left", "left", "right", "left"],
    )
    print()


# ---------------------------------------------------------------- 기능 C
def feature_c(args, bundle: dict) -> None:
    """기능 C : 금연·체중 감량 등 건강 개선 시나리오 시뮬레이션."""
    title(T("기능 C · 건강 개선 시나리오 시뮬레이션", "功能 C · 健康改善情景模拟"))

    if args.age is not None:
        rec = validate(args.age, args.bmi, args.children, args.sex, args.smoker, args.region)
    else:
        rec = prompt_record({"age": 45, "sex": "male", "bmi": 32.0, "children": 2,
                             "smoker": "yes", "region": "northeast"})

    bmi_now = float(rec["bmi"])
    smoker_now = rec["smoker"] == "yes"
    obese_now = bmi_now >= 30
    scenarios = [
        (T("현재 상태", "当前状态"), dict(rec), True),
        (T("금연", "戒烟"), {**rec, "smoker": "no"}, smoker_now),
        (T(f"체중 5% 감량 (BMI {bmi_now * 0.95:.1f})", f"体重减 5%（BMI {bmi_now * 0.95:.1f}）"),
         {**rec, "bmi": round(bmi_now * 0.95, 1)}, True),
        (T("비만 탈출 (BMI 29.9)", "脱离肥胖（BMI 29.9）"),
         {**rec, "bmi": 29.9}, obese_now),
        (T("금연 + 비만 탈출", "戒烟 + 脱离肥胖"),
         {**rec, "smoker": "no", "bmi": 29.9}, smoker_now and obese_now),
        (T("자녀 1명 추가", "增加 1 名子女"),
         {**rec, "children": min(int(rec["children"]) + 1, 10)}, True),
    ]

    preds = bundle["pipeline"].predict(to_frame([s[1] for s in scenarios]))
    base = float(preds[0])

    print()
    print(T("  ▸ 대상 고객", "  ▸ 目标客户"))
    show_record(rec)
    print()

    rows, savings = [], []
    for idx, ((label, _, applicable), pred) in enumerate(zip(scenarios, preds)):
        pred = float(pred)
        if not applicable:
            rows.append([label, money(pred), T("해당 없음", "不适用"), "-"])
        elif idx == 0:
            rows.append([label, money(pred), "-", "-"])
        else:
            saved = base - pred
            rate = saved / base * 100 if base else 0.0
            savings.append((label, saved, rate))
            rows.append([label, money(pred), money(saved), f"{rate:+.1f}%"])
    table(
        [T("시나리오", "情景"), T("예측 보험료", "预测费用"),
         T("절감액", "节省额"), T("절감률", "节省率")],
        rows, ["left", "right", "right", "right"],
    )

    # 가장 효과가 큰 시나리오 (개선 효과가 실제로 존재하는 경우만)
    valid = [s for s in savings if s[2] > 0.5]
    print()
    if valid:
        best_label, best_saving, best_rate = max(valid, key=lambda x: x[1])
        print(T(f"  ▸ 가장 효과가 큰 시나리오 : {best_label}",
                f"  ▸ 效果最大的情景：{best_label}"))
        print(T(f"    예상 절감액 {money(best_saving)} (현재 예측 대비 {best_rate:.1f}%)",
                f"    预计节省 {money(best_saving)}（相对当前预测 {best_rate:.1f}%）"))
    else:
        print(T("  ▸ 이 고객은 현재 위험요인이 낮아 뚜렷한 개선 효과가 확인되지 않았습니다.",
                "  ▸ 该客户风险因素较低，未观察到明显的改善效果。"))

    if obese_now:
        print(T("    ※ BMI 는 30 부근에서 예측이 계단식으로 변합니다. "
                "5% 감량처럼 경계를 넘지 못하면 예측이 거의 바뀌지 않습니다.",
                "    ※ BMI 在 30 附近呈阶跃变化；若减重未跨越该临界点，预测几乎不变。"))
    print()


# ---------------------------------------------------------------- 메뉴
def interactive_menu(bundle: dict) -> None:
    while True:
        print()
        print(rule("═"))
        print(T("  MediCost · 의료보험료 예측 서비스", "  MediCost · 医疗费用预测服务"))
        print(rule("═"))
        print(T("  1) 기능 A · 단일 고객 예측", "  1) 功能 A · 单人预测"))
        print(T("  2) 기능 B · CSV 일괄 예측", "  2) 功能 B · CSV 批量预测"))
        print(T("  3) 기능 C · 시나리오 시뮬레이션", "  3) 功能 C · 情景模拟"))
        print(T("  0) 종료", "  0) 退出"))
        choice = input(T("\n  선택 > ", "\n  请选择 > ")).strip()

        if choice == "1":
            ns = argparse.Namespace(age=None, sex=None, bmi=None, children=None,
                                    smoker=None, region=None)
            try:
                feature_a(ns, bundle)
            except ValueError as exc:
                print(T("  ✗ 입력 오류:", "  ✗ 输入有误："))
                print(str(exc))
        elif choice == "2":
            raw = input(T(f"  입력 CSV 경로 [{BASE_DIR / 'data' / 'sample_customers.csv'}] > ",
                          f"  输入 CSV 路径 [{BASE_DIR / 'data' / 'sample_customers.csv'}] > ")).strip()
            path = raw or str(BASE_DIR / "data" / "sample_customers.csv")
            feature_b(argparse.Namespace(input=path, out=None), bundle)
        elif choice == "3":
            feature_c(argparse.Namespace(age=None, sex=None, bmi=None, children=None,
                                         smoker=None, region=None), bundle)
        elif choice in ("0", "q", "quit", "exit"):
            print(T("  서비스를 종료합니다.", "  已退出服务。"))
            return
        else:
            print(T("  올바른 번호를 선택하세요.", "  请输入有效编号。"))


# ---------------------------------------------------------------- 엔트리포인트
def add_record_args(p: argparse.ArgumentParser) -> None:
    """고객 한 건을 구성하는 공통 인자 (기능 A/C 에서 공유)."""
    p.add_argument("--age", type=float, help="나이 (18~100)")
    p.add_argument("--sex", help="female | male")
    p.add_argument("--bmi", type=float, help="체질량지수 (10~60)")
    p.add_argument("--children", type=int, help="자녀 수 (0~10)")
    p.add_argument("--smoker", help="yes | no")
    p.add_argument("--region", help="southwest | southeast | northwest | northeast")


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--lang", choices=["ko", "zh"], default="ko",
                        help="출력 언어 / 输出语言 (기본 ko)")

    ap = argparse.ArgumentParser(
        description="MediCost - 의료보험료 예측 CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="예) python app.py predict --age 35 --sex male --bmi 28.5 "
               "--children 2 --smoker no --region southeast",
    )
    ap.add_argument("--lang", choices=["ko", "zh"], default=None, help="출력 언어 (ko/zh)")
    sub = ap.add_subparsers(dest="command")

    p_a = sub.add_parser("predict", parents=[common], help="기능 A: 단일 고객 예측")
    add_record_args(p_a)

    p_c = sub.add_parser("simulate", parents=[common], help="기능 C: 시나리오 시뮬레이션")
    add_record_args(p_c)

    p_b = sub.add_parser("batch", parents=[common], help="기능 B: CSV 일괄 예측")
    p_b.add_argument("input", help="입력 CSV 경로 (age,sex,bmi,children,smoker,region 컬럼 필요)")
    p_b.add_argument("--out", help="결과 CSV 저장 경로 (기본 reports/predictions_<시각>.csv)")

    sub.add_parser("demo", parents=[common], help="3개 기능 시연")
    return ap

def main(argv: list[str] | None = None) -> int:
    global LANG
    setup_console()
    args = build_parser().parse_args(argv)
    LANG = getattr(args, "lang", None) or "ko"

    bundle = load_bundle()
    print(f"\n  {T('모델 로드 완료', '模型加载完成')} : {bundle['model_name']} "
          f"(테스트 R² = {bundle['metrics']['r2']:.4f}, 학습 {bundle['trained_at']})")

    if args.command == "predict":
        try:
            feature_a(args, bundle)
        except ValueError as exc:
            print(T("✗ 입력 오류:", "✗ 输入有误："))
            print(str(exc))
            return 2
        return 0

    if args.command == "batch":
        feature_b(args, bundle)
        return 0

    if args.command == "simulate":
        try:
            feature_c(args, bundle)
        except ValueError as exc:
            print(T("✗ 입력 오류:", "✗ 输入有误："))
            print(str(exc))
            return 2
        return 0

    if args.command == "demo":
        sample = argparse.Namespace(age=45, sex="male", bmi=33.2, children=2,
                                   smoker="yes", region="northeast")
        feature_a(sample, bundle)
        feature_b(argparse.Namespace(input=str(BASE_DIR / "data" / "sample_customers.csv"),
                                     out=None), bundle)
        feature_c(sample, bundle)
        return 0

    interactive_menu(bundle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
