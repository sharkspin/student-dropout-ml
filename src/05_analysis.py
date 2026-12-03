"""4차시: 과적합 실험, 최종 후보 비교, 임계값·예산 K, 혼동행렬, 중요도, 틀린 사례. Train·Valid 만 쓴다."""
import importlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

prep = importlib.import_module("02_preprocess")
cmp_ = importlib.import_module("04_compare")
ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
RS, K = 42, 100
BLUE, ORANGE, GRAY, TEXT, SUB = "#257de0", "#f47230", "#b8b8b8", "#191919", "#666666"

installed = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = next((f for f in ["AppleGothic", "Malgun Gothic", "NanumGothic"]
                                    if f in installed), "DejaVu Sans")
plt.rcParams["axes.unicode_minus"] = False


def style(ax, grid="y"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(colors=SUB, length=0)
    getattr(ax, f"{grid}axis").grid(True, color="#ececec")
    ax.set_axisbelow(True)


def pipe(model):
    return Pipeline([("pre", prep.build_preprocessor()), ("model", model)])


def overfit(X_tr, y_tr, X_va, y_va):
    """하이퍼파라미터 하나(결정트리 max_depth)를 바꾸며 Train·Valid AUC 를 비교한다."""
    depths = list(range(1, 16))
    tr, va = [], []
    for d in depths:
        m = pipe(DecisionTreeClassifier(max_depth=d, random_state=RS)).fit(X_tr, y_tr)
        tr.append(roc_auc_score(y_tr, m.predict_proba(X_tr)[:, 1]))
        va.append(roc_auc_score(y_va, m.predict_proba(X_va)[:, 1]))
    best = depths[int(np.argmax(va))]
    print("[과적합] 깊이별 Train/Valid AUC")
    for d, a, b in zip(depths, tr, va):
        print(f"  depth={d:2d}  Train {a:.3f}  Valid {b:.3f}  차이 {a - b:.3f}")
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.plot(depths, tr, color=ORANGE, linewidth=2, marker="o", markersize=4, label="Train")
    ax.plot(depths, va, color=BLUE, linewidth=2, marker="o", markersize=4, label="Valid")
    ax.text(depths[-1] + 0.3, tr[-1], "Train", color=TEXT, va="center", fontsize=9)
    ax.text(depths[-1] + 0.3, va[-1], "Valid", color=TEXT, va="center", fontsize=9)
    ax.axvline(best, color=SUB, linestyle="--", linewidth=1)
    ax.text(best + 0.2, 0.62, f"Valid 최고: 깊이 {best}\nAUC {max(va):.3f}", color=SUB, fontsize=9)
    ax.set_xlim(0.5, 16.5)
    ax.set_ylim(0.6, 1.02)
    ax.set_xlabel("결정트리 최대 깊이 (max_depth)", color=SUB)
    ax.set_ylabel("AUC", color=SUB)
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("깊이가 깊어질수록 Train 만 좋아진다 (과적합)", color=TEXT, loc="left", fontsize=12)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "overfit_depth.png")
    plt.close(fig)


def cv_precision_at_k(X_tr, y_tr):
    """최종 후보 두 모델을 Train 5겹 교차검증으로 다시 비교한다. K 는 묶음 크기에 맞춰 줄인다."""
    models = cmp_.make_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
    out = {}
    for name in ["로지스틱 회귀", "XGBoost"]:
        scores = []
        for a, b in cv.split(X_tr, y_tr):
            m = pipe(clone(models[name])).fit(X_tr.iloc[a], y_tr.iloc[a])
            k = round(len(b) * K / 885)                 # Valid 885명 중 100명과 같은 비율
            scores.append(cmp_.precision_at_k(y_tr.iloc[b], m.predict_proba(X_tr.iloc[b])[:, 1], k=k))
        out[name] = np.array(scores)
        print(f"[교차검증] {name}: Precision@K 묶음별 {np.round(scores, 3)}  평균 {np.mean(scores):.3f} ± {np.std(scores):.3f}")
    return out


def threshold_and_budget(y_va, proba):
    order = np.argsort(-proba, kind="stable")
    thr_k = proba[order[K - 1]]                        # 100번째 학생의 점수 = 예산에 맞춘 임계값
    pos = int(y_va.sum())
    print(f"[임계값] 상위 {K}명에 맞춘 임계값 {thr_k:.3f} (기본값 0.5 와 비교)")
    print("[예산] K별 정밀도·재현율 (Valid 탈락 학생 총", pos, "명)")
    for k in [50, 100, 150, 200, pos]:
        tp = int(np.asarray(y_va)[order[:k]].sum())
        print(f"  K={k:3d}: 맞힌 탈락 {tp:3d}명, 정밀도 {tp / k:.3f}, 재현율 {tp / pos:.3f}, 무작위 대비 {tp / k / y_va.mean():.2f}배")

    thrs = np.linspace(0.05, 0.95, 91)
    prec = [np.asarray(y_va)[proba >= t].mean() if (proba >= t).any() else np.nan for t in thrs]
    rec = [np.asarray(y_va)[proba >= t].sum() / pos for t in thrs]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.plot(thrs, prec, color=BLUE, linewidth=2, label="정밀도")
    ax.plot(thrs, rec, color=ORANGE, linewidth=2, label="재현율")
    ax.text(0.96, prec[-1], "정밀도", color=TEXT, va="center", fontsize=9)
    ax.text(0.96, rec[-1], "재현율", color=TEXT, va="center", fontsize=9)
    for t, lab in [(0.5, "기본 0.5"), (thr_k, f"상위 100명\n{thr_k:.2f}")]:
        ax.axvline(t, color=SUB, linestyle="--", linewidth=1)
        ax.text(t + 0.01, 0.05, lab, color=SUB, fontsize=8)
    ax.set_xlim(0, 1.08)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("임계값 (이 점수 이상이면 위험으로 분류)", color=SUB)
    ax.legend(frameon=False, loc="center left")
    ax.set_title("임계값을 올리면 정밀도는 오르고 재현율은 내려간다 (로지스틱 회귀, Valid)",
                 color=TEXT, loc="left", fontsize=11)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "threshold_pr.png")
    plt.close(fig)
    return thr_k


def confusion(y_va, proba, thr):
    pred = (proba >= thr).astype(int)
    cm = confusion_matrix(y_va, pred)
    print(f"[혼동행렬] 임계값 {thr:.3f}: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")
    fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=150)
    ax.imshow(cm, cmap="Blues")
    names = [["맞게 제외 (TN)", "헛짚음 (FP)"], ["놓침 (FN)", "맞게 선정 (TP)"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}명\n{names[i][j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else TEXT, fontsize=10)
    ax.set_xticks([0, 1], ["상담 안 함", "상담 대상"])
    ax.set_yticks([0, 1], ["실제 재학·졸업", "실제 탈락"])
    ax.set_xlabel("모델 판단", color=SUB)
    ax.set_title(f"혼동행렬 (Valid, 상위 {K}명 선정)", color=TEXT, loc="left", fontsize=12)
    ax.tick_params(length=0, colors=SUB)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "confusion_valid.png")
    plt.close(fig)
    return pred


KOREAN = {
    "Curricular units 1st sem (approved)": "1학기 통과 과목 수",
    "Curricular units 1st sem (enrolled)": "1학기 신청 과목 수",
    "Curricular units 1st sem (credited)": "1학기 인정 학점 과목 수",
    "Curricular units 1st sem (grade)": "1학기 평균 성적",
    "Curricular units 1st sem (evaluations)": "1학기 시험 응시 수",
    "Tuition fees up to date": "등록금 제때 납부",
    "approved_ratio_1st": "1학기 통과 비율(파생)",
    "Course": "학과",
    "Unemployment rate": "실업률",
    "Father's occupation": "아버지 직업",
    "Mother's occupation": "어머니 직업",
    "Scholarship holder": "장학금 수혜",
    "Debtor": "채무 있음",
    "Age at enrollment": "입학 나이",
    "Application mode": "지원 방식",
    "Admission grade": "입학 점수",
}


def importance(model, X_va, y_va):
    r = permutation_importance(model, X_va, y_va, scoring="roc_auc", n_repeats=10, random_state=RS)
    imp = pd.Series(r.importances_mean, index=X_va.columns).sort_values(ascending=False)
    print("[순열 중요도] 열을 뒤섞었을 때 Valid AUC 가 떨어지는 정도, 상위 8개")
    print(imp.head(8).round(4).to_string())
    top = imp.head(8).iloc[::-1].rename(lambda c: KOREAN.get(c, c))
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    bars = ax.barh(top.index, top.values, color=BLUE, height=0.6)
    for b, v in zip(bars, top.values):
        ax.text(v + 0.001, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9, color=TEXT)
    ax.set_xlabel("뒤섞었을 때 AUC 감소량", color=SUB)
    ax.set_title("모델이 본 열 (로지스틱 회귀, 순열 중요도, Valid)", color=TEXT, loc="left", fontsize=12)
    style(ax, grid="x")
    fig.tight_layout()
    fig.savefig(FIG / "importance.png")
    plt.close(fig)


def mistakes(X_va, y_va, proba, pred):
    cols = ["Curricular units 1st sem (enrolled)", "Curricular units 1st sem (approved)",
            "Curricular units 1st sem (grade)", "Tuition fees up to date", "Debtor",
            "Scholarship holder", "Age at enrollment"]
    df = X_va[cols].assign(점수=proba.round(3), 실제=y_va.values, 판단=pred)
    print("[틀린 사례] 상위 100명에 들었지만 탈락하지 않은 학생 (FP)")
    print(df[(df.판단 == 1) & (df.실제 == 0)].sort_values("점수", ascending=False).to_string())
    print("[틀린 사례] 탈락했지만 점수가 가장 낮았던 학생 2명 (FN)")
    print(df[(df.실제 == 1)].sort_values("점수").head(2).to_string())


def main():
    X_tr, y_tr = prep.load_split("train")
    X_va, y_va = prep.load_split("valid")
    overfit(X_tr, y_tr, X_va, y_va)
    cv_precision_at_k(X_tr, y_tr)
    final = pipe(cmp_.make_models()["로지스틱 회귀"]).fit(X_tr, y_tr)
    proba = final.predict_proba(X_va)[:, 1]
    thr = threshold_and_budget(y_va, proba)
    pred = confusion(y_va, proba, thr)
    importance(final, X_va, y_va)
    mistakes(X_va, y_va, proba, pred)


if __name__ == "__main__":
    main()
