"""3단계: 탐색 그래프 2개. Train 데이터만 사용한다.

그림 1: 정답(중도탈락) 비율
그림 2: 1학기 통과 과목 수 구간별 탈락률 → 사람 규칙 기준선을 정할 근거
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# 한글 글꼴: 맥(AppleGothic) → 윈도우(Malgun Gothic) → 리눅스(NanumGothic) 중 설치된 것 하나를 쓴다.
from matplotlib import font_manager
_installed = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = next(
    (f for f in ["AppleGothic", "Malgun Gothic", "NanumGothic"] if f in _installed), "DejaVu Sans")
plt.rcParams["axes.unicode_minus"] = False

BLUE, GRAY, TEXT, SUB = "#257de0", "#b8b8b8", "#191919", "#666666"


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(colors=SUB, length=0)
    ax.yaxis.grid(True, color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    tr = pd.read_csv(ROOT / "data" / "train.csv")
    overall = tr["dropout"].mean()

    # 그림 1: 정답 비율
    counts = tr["dropout"].value_counts().reindex([0, 1])
    fig, ax = plt.subplots(figsize=(5.5, 4), dpi=150)
    bars = ax.bar(["재학·졸업 (0)", "중도탈락 (1)"], counts.values, color=[GRAY, BLUE], width=0.5)
    for b, n in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, n + 25, f"{n:,}명 ({n / len(tr):.1%})",
                ha="center", color=TEXT, fontsize=10)
    ax.set_ylabel("학생 수", color=SUB)
    ax.set_ylim(0, counts.max() * 1.15)
    ax.set_title(f"Train 정답 비율 (n={len(tr):,})", color=TEXT, loc="left", fontsize=12)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "eda1_target_ratio.png")
    plt.close(fig)

    # 그림 2: 1학기 통과 과목 수 구간별 탈락률
    approved = tr["Curricular units 1st sem (approved)"]
    bins = [-1, 0, 2, 4, 6, 100]
    labels = ["0", "1–2", "3–4", "5–6", "7 이상"]
    group = pd.cut(approved, bins=bins, labels=labels)
    rate = tr.groupby(group, observed=False)["dropout"].agg(["mean", "size"])
    print(rate.round(3).to_string())

    fig, ax = plt.subplots(figsize=(6.5, 4), dpi=150)
    ticks = [f"{g}\n(n={int(n)})" for g, n in zip(rate.index.astype(str), rate["size"])]
    bars = ax.bar(ticks, rate["mean"], color=BLUE, width=0.6)
    for b, m in zip(bars, rate["mean"]):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.02, f"{m:.0%}", ha="center", color=TEXT, fontsize=10)
    ax.axhline(overall, color=SUB, linestyle="--", linewidth=1)
    ax.text(len(rate) - 0.5, overall + 0.02, f"전체 평균 {overall:.0%}", ha="right", color=SUB, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("1학기에 통과한 과목 수", color=SUB, labelpad=8)
    ax.set_ylabel("중도탈락 비율", color=SUB)
    ax.set_title("1학기 통과 과목 수가 적을수록 탈락률이 높다 (Train)", color=TEXT, loc="left", fontsize=12)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "eda2_approved_vs_dropout.png")
    plt.close(fig)
    print("저장:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
