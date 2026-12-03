"""3차시: 기준선 2개와 모델 4개를 같은 Valid 로 채점해 scoreboard.csv 에 남긴다.

- 1순위 지표 Precision@100: 위험 점수 상위 100명 중 실제 탈락 학생 비율
- 정밀도·재현율·F1 은 임계값 0.5 기준, AUC 는 점수 순서가 얼마나 잘 맞는지
- Train AUC 와 5겹 교차검증 AUC 를 함께 적어 과적합과 흔들림을 본다.
- test.csv 는 읽지 않는다.
"""
import importlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

prep = importlib.import_module("02_preprocess")   # 파일 이름이 숫자로 시작해서 이렇게 불러온다
ROOT = Path(__file__).resolve().parent.parent
RS, K = 42, 100

# 실행 전에 ai_log.md 에 적어 둔 예상 순위
EXPECTED = {"XGBoost": 1, "랜덤포레스트": 2, "로지스틱 회귀": 3, "결정트리": 4,
            "사람 규칙": 5, "아무것도 안 함": 6}


def precision_at_k(y, score, k=K, tiebreak=None):
    """점수가 높은 순서로 k명을 뽑아 그중 실제 양성 비율을 구한다."""
    order = np.lexsort((tiebreak, -score)) if tiebreak is not None else np.argsort(-score, kind="stable")
    return float(np.asarray(y)[order[:k]].mean())


def make_models():
    return {
        "로지스틱 회귀": LogisticRegression(max_iter=2000),
        "결정트리": DecisionTreeClassifier(random_state=RS),
        "랜덤포레스트": RandomForestClassifier(n_estimators=300, random_state=RS, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                                 random_state=RS, n_jobs=1, eval_metric="logloss"),
    }


def human_rule(X, ratio_fill):
    """사람 규칙: 1학기 통과 비율이 낮을수록 위험. 신청 과목 0인 학생은 Train 중앙값 비율로 본다."""
    ratio = X["approved_ratio_1st"].fillna(ratio_fill).to_numpy()
    score = 1 - ratio                       # 높을수록 위험
    pred = (ratio < 0.5).astype(int)        # 통과 비율 절반 미만이면 위험
    return score, pred


def row(name, y_va, score, pred, train_auc, cv=None, tiebreak=None, note=""):
    return {
        "모델": name, "내 예상 순위": EXPECTED.get(name, "-"),
        "정밀도": precision_score(y_va, pred, zero_division=0),
        "재현율": recall_score(y_va, pred), "F1": f1_score(y_va, pred),
        "AUC": roc_auc_score(y_va, score) if np.ptp(score) > 0 else 0.5,
        "Precision@100": precision_at_k(y_va, score, tiebreak=tiebreak),
        "Train AUC": train_auc,
        "CV AUC 평균": cv.mean() if cv is not None else np.nan,
        "CV AUC 표준편차": cv.std() if cv is not None else np.nan,
        "비고": note,
    }


def main():
    X_tr, y_tr = prep.load_split("train")
    X_va, y_va = prep.load_split("valid")
    rows = []

    # 기준선 1: 아무것도 안 함 → 아무도 위험으로 고르지 않음. 100명을 고른다면 무작위와 같다.
    rows.append(row("아무것도 안 함", y_va, np.zeros(len(y_va)), np.zeros(len(y_va), int), 0.5,
                    note="Precision@100 은 무작위 100명의 기대값(=탈락 비율)"))
    rows[-1]["Precision@100"] = float(y_va.mean())

    # 기준선 2: 사람 규칙 (기준값은 Train 중앙값)
    fill = X_tr["approved_ratio_1st"].median()
    s_tr, _ = human_rule(X_tr, fill)
    s_va, p_va = human_rule(X_va, fill)
    rows.append(row("사람 규칙", y_va, s_va, p_va, roc_auc_score(y_tr, s_tr),
                    tiebreak=X_va["Admission grade"].to_numpy(),
                    note="통과 비율 낮은 순, 같으면 입학 점수 낮은 순"))

    # 모델 4개: 같은 전처리 Pipeline + 같은 Valid
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
    for name, clf in make_models().items():
        pipe = Pipeline([("pre", prep.build_preprocessor()), ("model", clf)]).fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_va)[:, 1]
        tr_auc = roc_auc_score(y_tr, pipe.predict_proba(X_tr)[:, 1])
        cv_auc = cross_val_score(Pipeline([("pre", prep.build_preprocessor()), ("model", clf)]),
                                 X_tr, y_tr, cv=cv, scoring="roc_auc")
        rows.append(row(name, y_va, proba, (proba >= 0.5).astype(int), tr_auc, cv_auc))
        print(f"{name} 완료")

    board = pd.DataFrame(rows).sort_values(["Precision@100", "AUC"], ascending=False)
    board.insert(0, "순위", range(1, len(board) + 1))

    # 추가 실험: 기록 시점이 애매한 등록금·채무 열을 뺀 로지스틱 회귀 (순위에는 넣지 않음)
    drop = ("Tuition fees up to date", "Debtor")
    pipe = Pipeline([("pre", prep.build_preprocessor(drop)), ("model", LogisticRegression(max_iter=2000))])
    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_va)[:, 1]
    extra = row("로지스틱 회귀(등록금·채무 제외)", y_va, proba, (proba >= 0.5).astype(int),
                roc_auc_score(y_tr, pipe.predict_proba(X_tr)[:, 1]), note="누수 후보 점검 실험")
    extra["순위"] = "-"
    board = pd.concat([board, pd.DataFrame([extra])], ignore_index=True)

    board.round(4).to_csv(ROOT / "scoreboard.csv", index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(board.drop(columns=["비고"]).round(3).to_string(index=False))
    draw(board[board["순위"] != "-"])


def draw(board):
    installed = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next((f for f in ["AppleGothic", "Malgun Gothic", "NanumGothic"]
                                        if f in installed), "DejaVu Sans")
    plt.rcParams["axes.unicode_minus"] = False
    b = board.sort_values("Precision@100")
    colors = ["#b8b8b8" if m in ("아무것도 안 함", "사람 규칙") else "#257de0" for m in b["모델"]]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    bars = ax.barh(b["모델"], b["Precision@100"], color=colors, height=0.6)
    for bar, v in zip(bars, b["Precision@100"]):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", color="#191919", fontsize=10)
    ax.axvline(0.70, color="#666666", linestyle="--", linewidth=1)
    ax.text(0.70, len(b) - 0.45, " 목표 0.70", color="#666666", fontsize=9)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Precision@100 (Valid, 상위 100명 중 실제 탈락 비율)", color="#666666")
    ax.set_title("순위표: 기준선(회색)과 모델(파랑)", color="#191919", loc="left", fontsize=12)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, colors="#444444")
    ax.xaxis.grid(True, color="#ececec")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "scoreboard_bar.png")


if __name__ == "__main__":
    main()
