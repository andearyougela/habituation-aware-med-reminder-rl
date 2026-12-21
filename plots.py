"""
발표용 그래프 그리기 (train_dqn.py, evaluate.py를 돌린 뒤 실행)

  python plots.py   →  results/figures/ 에 PNG 저장

  fig1_learning_curve.png  학습 곡선 (Training Process 슬라이드)
  fig2_exp1_bars.png       실험 1: 둔감화 ON/OFF × 정책 (Results)
  fig3_weekly.png          실험 1: 주차별 성공률, 둔감화 ON (Results)
  fig4_action_dist.png     실험 2: 유형별 DQN 알림 분포 (Performance Analysis)
  fig5_type_reward.png     실험 2: 유형별 총보상 (Performance Analysis)
  fig6_sensitivity.png     실험 3: 민감도 분석 (Performance Analysis)
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib import font_manager
import pandas as pd

RES, FIG = "results", "results/figures"

# 발표 덱 스타일: 흰 배경, 보라 포인트 / 기준선은 회색 계열
# 사람이 만든 규칙 = 회색 계열(밝을수록 약함), 강화학습 = 보라 계열, 참고용 오라클 = 주황
COLORS = {"알림없음": "#E3E3E3", "고정알림": "#C2C2C2", "규칙기반": "#9E9E9E", "스마트규칙": "#6E6E6E",
          "밴딧(γ=0)": "#C4B5F0", "DQN": "#6B46C1", "DQN γ=0.995": "#3B1F8C", "오라클(참고)": "#F0A868",
          "오라클+예산(참고)": "#C9752E"}
ACT_COLORS = {"sound": "#E9E3FB", "voice": "#C4B5F0", "screen": "#9C83E0", "phone": "#6B46C1", "guardian": "#F2A7A7"}
ACT_KO = {"sound": "스피커 소리", "voice": "음성 안내", "screen": "화면+조명", "phone": "휴대폰·밴드", "guardian": "보호자 연락"}


def set_korean_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for f in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"]:
        if f in names:
            plt.rcParams["font.family"] = f
            break
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 12, "axes.titlesize": 15, "axes.titleweight": "bold",
                         "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("  저장:", os.path.join(FIG, name))


def order(policies):
    return [p for p in COLORS if p in set(policies)]


# ---------------------------------------------------------------- 1. 학습 곡선
def fig_learning_curve():
    files = sorted(glob.glob("logs/dqn_hab*_s*/monitor.csv"))
    if not files:
        print("  (학습 로그 없음 → 학습 곡선 생략)")
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    for f in files:
        name = os.path.basename(os.path.dirname(f))          # dqn_habon_s0
        hab = "on" if "habon" in name else "off"
        df = pd.read_csv(f, skiprows=1)                       # 첫 줄은 Monitor 메타정보
        steps = df["l"].cumsum()
        smooth = df["r"].rolling(20, min_periods=1).mean()    # 20 에피소드 이동평균
        ax.plot(steps, smooth, color="#6B46C1" if hab == "on" else "#A6A6A6", lw=2,
                alpha=0.9 if name.endswith("_s0") else 0.45,
                label=f"DQN 둔감화 {hab.upper()} ({name.split('_')[-1]})")
        val = os.path.join(os.path.dirname(f), "val_log.csv")
        if os.path.exists(val) and name.endswith("_s0"):          # 고정 어르신 20명 검증 점수
            v = pd.read_csv(val)
            ax.plot(v["step"], v["total_reward"], "o", ms=4,
                    color="#6B46C1" if hab == "on" else "#A6A6A6", alpha=0.6)
    ex1 = os.path.join(RES, "exp1_episodes.csv")
    if os.path.exists(ex1):                                   # 기준선 점수를 점선으로
        d = pd.read_csv(ex1)
        d = d[d.setting == "둔감화ON"].groupby("policy").total_reward.mean()
        for p in ["고정알림", "규칙기반", "스마트규칙"]:
            if p in d:
                ax.axhline(d[p], ls="--", color=COLORS[p], lw=1.5)
                ax.text(ax.get_xlim()[1], d[p], f" {p} (둔감화 ON)", va="center", fontsize=10, color="#555")
    ax.set_title("학습 곡선: 에피소드(30일) 총보상 (선: 학습 중 · 점: 고정 검증 20명)")
    ax.set_xlabel("학습 step (만)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1e4:.0f}"))
    ax.set_ylabel("총보상 (20 에피소드 이동평균)")
    ax.legend(frameon=False, fontsize=10)
    save(fig, "fig1_learning_curve.png")


# ---------------------------------------------------------------- 2·3. 실험 1
def fig_exp1():
    f = os.path.join(RES, "exp1_episodes.csv")
    if not os.path.exists(f):
        print("  (exp1 결과 없음)")
        return
    df = pd.read_csv(f)
    pols = order(df.policy.unique())
    settings = ["둔감화OFF", "둔감화ON"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, col, title in [(axes[0], "success_rate", "복약 성공률"), (axes[1], "total_reward", "총보상 (30일)")]:
        m = df.groupby(["setting", "policy"])[col].mean()
        w = 0.8 / len(pols)
        for i, p in enumerate(pols):
            xs = [j + (i - (len(pols) - 1) / 2) * w for j in range(len(settings))]
            vals = [m.get((s, p), 0) for s in settings]
            bars = ax.bar(xs, vals, w * 0.92, color=COLORS[p], label=p)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}" if col == "success_rate" else f"{v:.0f}",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
        ax.set_xticks(range(len(settings)), ["둔감화 OFF", "둔감화 ON"])
        ax.set_title(title)
        ax.axhline(0, color="#999", lw=0.8)
    axes[0].set_ylim(0, 1.08)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=len(pols), loc="lower center", bbox_to_anchor=(0.5, -0.06), fontsize=11)
    save(fig, "fig2_exp1_bars.png")

    on = df[df.setting == "둔감화ON"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for p in pols:
        wk = on[on.policy == p][[f"week{i}" for i in range(1, 5)]].mean()
        ax.plot(range(1, 5), wk.values, marker="o", lw=2.5, color=COLORS[p] if p != "알림없음" else "#BBBBBB", label=p,
                ls=":" if "오라클" in p else "-")
    ax.set_xticks(range(1, 5), [f"{i}주차" for i in range(1, 5)])
    ax.set_ylim(0, 1.05)
    ax.set_title("둔감화 ON: 주차별 복약 성공률")
    ax.set_ylabel("성공률")
    ax.legend(frameon=False, fontsize=10, loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, "fig3_weekly.png")


# ---------------------------------------------------------------- 4·5. 실험 2
def fig_exp2():
    f = os.path.join(RES, "exp2_by_type.csv")
    if not os.path.exists(f):
        print("  (exp2 결과 없음)")
        return
    df = pd.read_csv(f)
    kinds = list(dict.fromkeys(df.elder_kind))

    if "DQN" in df.policy.values:
        acts = ["sound", "voice", "screen", "phone", "guardian"]
        d = df[df.policy == "DQN"].groupby("elder_kind")[[f"act_{a}" for a in acts]].mean().loc[kinds]
        d = d.div(d.sum(axis=1), axis=0)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        left = [0] * len(kinds)
        for a in acts:
            vals = d[f"act_{a}"].values
            ax.barh(kinds, vals, left=left, color=ACT_COLORS[a], label=ACT_KO[a])
            for y, (l, v) in enumerate(zip(left, vals)):
                if v > 0.07:
                    ax.text(l + v / 2, y, f"{v:.0%}", ha="center", va="center", fontsize=9,
                            color="white" if a in ("phone", "screen") else "#333")
            left = [l + v for l, v in zip(left, vals)]
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title("어르신 유형별로 DQN이 고른 알림 (대기 제외)")
        ax.legend(frameon=False, ncol=5, bbox_to_anchor=(0.5, -0.12), loc="upper center", fontsize=10)
        save(fig, "fig4_action_dist.png")
    else:
        print("  (DQN 없음 → 알림 분포 그래프 생략)")

    pols = order(df.policy.unique())
    m = df.groupby(["elder_kind", "policy"]).total_reward.mean()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    w = 0.8 / len(pols)
    for i, p in enumerate(pols):
        xs = [j + (i - (len(pols) - 1) / 2) * w for j in range(len(kinds))]
        ax.bar(xs, [m.get((k, p), 0) for k in kinds], w * 0.92, color=COLORS[p], label=p)
    ax.set_xticks(range(len(kinds)), kinds)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_title("어르신 유형별 총보상 (둔감화 ON)")
    ax.legend(frameon=False, fontsize=10, loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, "fig5_type_reward.png")


# ---------------------------------------------------------------- 6. 실험 3
def fig_exp3():
    f = os.path.join(RES, "exp3_sensitivity.csv")
    if not os.path.exists(f):
        print("  (exp3 결과 없음)")
        return
    df = pd.read_csv(f)
    lams = list(dict.fromkeys(df.lam))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, col, title in [(axes[0], "success_rate", "복약 성공률"), (axes[1], "total_reward", "총보상")]:
        for p in order(df.policy.unique()):
            if p == "알림없음":
                continue
            v = df[df.policy == p].groupby("lam")[col].mean().loc[lams]
            ax.plot(lams, v.values, marker="o", lw=2.5, color=COLORS[p], label=p)
        ax.set_title(f"민감도 분석: {title}")
        ax.set_xlabel("둔감화 속도 λ")
    axes[1].legend(frameon=False, fontsize=10, loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, "fig6_sensitivity.png")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    set_korean_font()
    for f in [fig_learning_curve, fig_exp1, fig_exp2, fig_exp3]:
        f()
