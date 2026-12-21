"""
실험 7 평가: 알고리즘 비교 (현재 둔감화 세기, 평가 어르신 시드 1000~1049)

  표 Q-learning(coarse/fine) · PPO · Recurrent PPO 를 새로 평가하고,
  DQN · 밴딧 · 스마트규칙 · 오라클은 실험 6(results/exp6_strength.csv)의 '1 현재' 결과를 그대로 가져와
  같은 어르신끼리 'DQN − 다른 알고리즘'을 비교한다. (실험 6과 환경 설정·평가 시드가 같음)

실행:  python eval_algos.py
결과:  results/exp7_algos.csv, results/exp7_gaps.csv, results/figures/exp7_algos.png
"""
import glob
import os
import pickle
import re

import numpy as np
import pandas as pd

from metrics import run_episode
from evaluate import rows_to_df, EVAL_SEEDS, OUT
from train_tabular import greedy_policy

COLS = ["success_rate", "alerts_per_day", "guardian", "muted_days", "week4", "total_reward"]


def seeded_dirs(pattern):
    out = []
    for d in sorted(glob.glob(pattern)):
        m = re.search(r"_s(\d+)$", d)
        if m:
            out.append((int(m.group(1)), d))
    return out


def load_new_policies():
    pols = []   # (표시 이름, 학습 시드, policy)
    for label, pat in [("표 Q-learning(거친 칸)", "models/tabq_coarse_s*"), ("표 Q-learning(세밀한 칸)", "models/tabq_fine_s*"),
                       ("표 Q-learning(거친 칸, 500만 step)", "models/tabq_coarse_5M_s*"),
                       ("표 Q-learning(세밀한 칸, 500만 step)", "models/tabq_fine_5M_s*")]:
        for seed, d in seeded_dirs(pat):
            p = os.path.join(d, "best_q.pkl")
            if os.path.exists(p):
                with open(p, "rb") as f:
                    obj = pickle.load(f)
                print(f"  불러옴: {p} (칸 {len(obj['Q']):,}개)")
                pols.append((label, seed, greedy_policy(obj["Q"], obj["bins"])))
    for label, pat, recurrent in [("PPO", "models/ppo_habon_s*", False), ("Recurrent PPO", "models/rppo_habon_s*", True)]:
        for seed, d in seeded_dirs(pat):
            p = next((os.path.join(d, n) for n in ("best_model.zip", "final_model.zip") if os.path.exists(os.path.join(d, n))), None)
            if p is None:
                continue
            try:
                from train_ppo import make_policy
                if recurrent:
                    from sb3_contrib import RecurrentPPO as Algo
                else:
                    from stable_baselines3 import PPO as Algo
                model = Algo.load(p, device="cpu")
            except ImportError as e:
                print(f"  ({label} 건너뜀: {e})")
                continue
            print(f"  불러옴: {p}")
            pols.append((label, seed, make_policy(model, recurrent)))
    return pols


def main():
    os.makedirs(f"{OUT}/figures", exist_ok=True)
    rows = []
    for label, seed, pol in load_new_policies():
        res = [run_episode(pol, s) for s in EVAL_SEEDS]
        rows += rows_to_df(res, level="1 현재", policy=label, train_seed=seed)
    new = pd.DataFrame(rows)
    # 표 Q-learning을 다른 컴퓨터에서 평가해 둔 결과(results/exp7_tabular.csv)가 있고, 여기서 새로 평가하지 않았다면 그대로 합침
    tab_csv = f"{OUT}/exp7_tabular.csv"
    if os.path.exists(tab_csv) and not (len(new) and new.policy.str.startswith("표 Q-learning").any()):
        print(f"  표 Q-learning 결과는 {tab_csv}에서 불러옴")
        new = pd.concat([new, pd.read_csv(tab_csv, encoding="utf-8-sig")], ignore_index=True)

    old = pd.read_csv(f"{OUT}/exp6_strength.csv", encoding="utf-8-sig")
    old = old[(old.level == "1 현재") & old.policy.isin(["DQN", "밴딧(γ=0)", "스마트규칙", "오라클+예산(참고)"])]
    df = pd.concat([old, new], ignore_index=True)
    df.to_csv(f"{OUT}/exp7_algos.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    order = list(dict.fromkeys(df.policy))
    summ = df.groupby("policy", sort=False)[COLS].mean().reindex(order).round(3)
    summ["학습 시드"] = df[df.train_seed >= 0].groupby("policy").train_seed.nunique()
    print("\n[현재 세기, 평가 어르신 50명 평균]\n", summ)

    dqn = df[df.policy == "DQN"].groupby("seed")["total_reward"].mean()
    gaps = []
    for p in order:
        if p == "DQN":
            continue
        diff = (dqn - df[df.policy == p].groupby("seed")["total_reward"].mean()).dropna()
        m, ci = diff.mean(), 1.96 * diff.std() / np.sqrt(len(diff))
        v = "DQN 우세" if m - ci > 0 else ("DQN 열세" if m + ci < 0 else "차이 불확실")
        gaps.append(dict(vs=p, gap=round(m, 1), ci_low=round(m - ci, 1), ci_high=round(m + ci, 1), verdict=v))
    gaps = pd.DataFrame(gaps)
    gaps.to_csv(f"{OUT}/exp7_gaps.csv", index=False, encoding="utf-8-sig")
    print("\n[DQN − 다른 정책] 같은 어르신끼리, 총보상, 95% 신뢰구간\n", gaps.to_string(index=False))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from plots import set_korean_font
        set_korean_font()
        g = df.groupby(["policy", "seed"], sort=False)["total_reward"].mean().groupby("policy", sort=False)
        mean, ci = g.mean().reindex(order), (1.96 * g.std() / np.sqrt(g.count())).reindex(order)
        fig, ax = plt.subplots(figsize=(9, 4.8))
        colors = ["#6B46C1" if p == "DQN" else "#B9A6E8" for p in order]
        ax.barh(range(len(order)), mean, xerr=ci, color=colors, capsize=4)
        ax.set_yticks(range(len(order)), order)
        ax.invert_yaxis()
        ax.axvline(0, color="gray", lw=1)
        ax.set_xlabel("총보상 (평가 어르신 50명 평균, 95% 신뢰구간)")
        ax.set_title("현재 둔감화 세기에서 알고리즘 비교")
        fig.tight_layout()
        fig.savefig(f"{OUT}/figures/exp7_algos.png", dpi=150)
        print(f"\n그래프 저장: {OUT}/figures/exp7_algos.png")
    except Exception as e:
        print("그래프 생략:", e)


if __name__ == "__main__":
    main()
