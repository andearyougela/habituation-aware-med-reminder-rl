"""
실험 6: 둔감화 세기 조절 (12/6 추가)

질문: 둔감화가 강해질수록, 미래를 보는 DQN의 이점(밴딧·스마트규칙 대비)이 커지는가?
방법: 세기마다 '따로 학습한' 모델을 같은 세기의 환경에서 평가한다.
      (실험 3 민감도 분석은 기본 세기에서 학습한 모델을 λ만 바꿔 평가만 한 것 → 이번엔 세기마다 재학습)

세기 (env/elder_env.py 의 hab_scale: λ·μ·알림꺼짐 확률을 함께 곱함)
  0   없음 : 둔감화 OFF             → models/dqn_haboff[_bandit]_s*
  0.5 약   : 배율 0.5               → models/dqn_habon_x0.5[_bandit]_s*
  1   현재 : 기존 모델 그대로        → models/dqn_habon[_bandit]_s*
  2   강   : 배율 2                 → models/dqn_habon_x2[_bandit]_s*
  3   매우강: 배율 3 (12/7 추가)       → models/dqn_habon_x3[_bandit]_s*
  2 강·꺼짐없음 (12/7 추가, 원인 분해) → models/dqn_habon_x2_nomute[_bandit]_s*

실행:  python strength_eval.py
결과:  results/exp6_strength.csv      (어르신 50명 × 정책 × 세기, 에피소드별)
       results/exp6_gaps.csv          (세기별 DQN − 밴딧 / DQN − 스마트규칙, 같은 어르신끼리 비교)
       results/figures/exp6_strength.png
"""
import glob
import os
import re

import numpy as np
import pandas as pd

from metrics import run_episode
from policies import BASELINES, REFERENCE
from evaluate import wrap, rows_to_df, EVAL_SEEDS, OUT

LEVELS = [  # (표시 이름, 환경 설정, 모델 폴더 이름 앞부분, 그래프 가로축에 넣을지)
    ("0 없음", dict(habituation=False), "dqn_haboff", True),
    ("0.5 약", dict(habituation=True, hab_scale=0.5), "dqn_habon_x0.5", True),
    ("1 현재", dict(habituation=True, hab_scale=1.0), "dqn_habon", True),
    ("2 강", dict(habituation=True, hab_scale=2.0), "dqn_habon_x2", True),
    ("3 매우강", dict(habituation=True, hab_scale=3.0), "dqn_habon_x3", True),
    # [12/7] 원인 분해: 강(2배)에서 알림 꺼짐 규칙만 끔 → 차이가 사라지면 '내일로 넘어오는 큰 대가'가 핵심
    ("2 강·꺼짐없음", dict(habituation=True, hab_scale=2.0, mute=False), "dqn_habon_x2_nomute", False),
]
AGENTS = [("DQN", ""), ("밴딧(γ=0)", "_bandit")]


def wrap_ppo(path):
    """[12/7] 저장된 PPO 모델을 policy(obs, env) 형태로 감싼다"""
    from stable_baselines3 import PPO
    model = PPO.load(path, device="cpu")

    def policy(obs, env):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)
    return policy
COLS = ["success_rate", "alerts_per_day", "guardian", "muted_days", "week4", "total_reward"]


def model_paths(prefix, tag):
    """models/{prefix}{tag}_s{숫자} 폴더의 best_model(없으면 final_model) 경로 목록"""
    out = []
    for d in sorted(glob.glob(f"models/{prefix}{tag}_s*")):
        rest = os.path.basename(d)[len(prefix + tag):]
        if not re.fullmatch(r"_s\d+", rest):
            continue
        for n in ("best_model.zip", "final_model.zip"):
            p = os.path.join(d, n)
            if os.path.exists(p):
                out.append((int(rest[2:]), p))
                break
    return out


def paired(d, a, b):
    """같은 어르신(시드)끼리 'a − b' 총보상 차이. 학습 시드가 여러 개면 먼저 시드 평균을 낸다."""
    x = d[d.policy == a].groupby("seed")["total_reward"].mean()
    y = d[d.policy == b].groupby("seed")["total_reward"].mean()
    diff = (x - y).dropna()
    if len(diff) == 0:
        return None
    m, ci = diff.mean(), 1.96 * diff.std() / np.sqrt(len(diff))
    verdict = f"{a} 우세" if m - ci > 0 else (f"{b} 우세" if m + ci < 0 else "차이 불확실")
    return m, m - ci, m + ci, verdict


def main():
    os.makedirs(f"{OUT}/figures", exist_ok=True)
    rows = []
    for lname, kw, prefix, _ in LEVELS:
        print(f"\n=== 세기 {lname} ===")
        pols = {k: BASELINES[k] for k in ("고정알림", "스마트규칙")}
        pols.update(REFERENCE)
        for pname, pol in pols.items():
            res = [run_episode(pol, s, **kw) for s in EVAL_SEEDS]
            rows += rows_to_df(res, level=lname, policy=pname, train_seed=-1)
        for label, tag in AGENTS:
            mp = model_paths(prefix, tag)
            if not mp:
                print(f"  (모델 없음: models/{prefix}{tag}_s* → 건너뜀)")
            for seed, p in mp:
                print(f"  불러옴: {p}")
                pol = wrap(p)
                res = [run_episode(pol, s, **kw) for s in EVAL_SEEDS]
                rows += rows_to_df(res, level=lname, policy=label, train_seed=seed)
        # [12/7] PPO: 같은 세기에서 학습한 모델이 있으면 함께 평가 (예: models/ppo_habon_x2_s0)
        if prefix.startswith("dqn_habon") and "nomute" not in prefix:
            for seed, p in model_paths("ppo" + prefix[3:], ""):
                print(f"  불러옴: {p}")
                pol = wrap_ppo(p)
                res = [run_episode(pol, s, **kw) for s in EVAL_SEEDS]
                rows += rows_to_df(res, level=lname, policy="PPO", train_seed=seed)

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/exp6_strength.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    summ = df.groupby(["level", "policy"], sort=False)[COLS].mean().round(3)
    nseed = df[df.train_seed >= 0].groupby(["level", "policy"], sort=False).train_seed.nunique()
    print("\n[세기 × 정책 평균] (DQN·밴딧은 학습 시드 평균)\n", summ)
    print("\n학습 시드 개수:\n", nseed)

    gaps = []
    for lname, d in df.groupby("level", sort=False):
        for a, other in (("DQN", "밴딧(γ=0)"), ("DQN", "스마트규칙"), ("PPO", "밴딧(γ=0)"), ("DQN", "PPO")):
            r = paired(d, a, other)
            if r is None:
                continue
            m, lo, hi, v = r
            gaps.append(dict(level=lname, a=a, vs=other, gap=round(m, 1), ci_low=round(lo, 1), ci_high=round(hi, 1), verdict=v))
    gaps = pd.DataFrame(gaps)
    gaps.to_csv(f"{OUT}/exp6_gaps.csv", index=False, encoding="utf-8-sig")
    print("\n[핵심] 세기별 DQN − 다른 정책 (같은 어르신끼리, 총보상, 95% 신뢰구간)\n", gaps.to_string(index=False))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from plots import set_korean_font
        set_korean_font()
        fig, ax = plt.subplots(figsize=(8, 4.5))
        axis = [L[0] for L in LEVELS if L[3]]
        main = gaps[gaps.level.isin(axis) & (gaps.a == "DQN") & gaps.vs.isin(["밴딧(γ=0)", "스마트규칙"])]
        for (vs, g), mk in zip(main.groupby("vs", sort=False), ("o", "s")):
            x = [axis.index(l) for l in g.level]
            ax.errorbar(x, g.gap, yerr=[g.gap - g.ci_low, g.ci_high - g.gap], marker=mk, capsize=5, label=f"DQN 대비 {vs}")
        ax.axhline(0, color="gray", lw=1, ls="--")
        ax.set_xticks(range(len(axis)), axis)
        ax.set_xlabel("둔감화 세기")
        ax.set_ylabel("총보상 차이 (같은 어르신끼리)")
        ax.set_title("둔감화가 강할수록 DQN의 이점이 커지는가?")
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"{OUT}/figures/exp6_strength.png", dpi=150)
        print(f"\n그래프 저장: {OUT}/figures/exp6_strength.png")
    except Exception as e:      # 그래프가 실패해도 표·CSV는 남김
        print("그래프 생략:", e)


if __name__ == "__main__":
    main()
