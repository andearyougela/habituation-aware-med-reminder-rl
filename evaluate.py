"""
실험 실행 (학습에 쓰지 않은 어르신 시드 1000~1049로 평가)

  python evaluate.py              # 실험 1~5 모두
  python evaluate.py --exp 1      # 하나만

  실험 1 : 둔감화 ON/OFF × 모든 정책  ← 핵심
  실험 2 : 어르신 유형별 성능 + DQN이 고른 알림 분포 (둔감화 ON)
  실험 3 : 민감도 분석 — λ를 0.5배 / 1배 / 2배로 바꿔도 결론이 유지되는지 (재학습 없이 평가만)
  실험 4 : 교차 평가 — 둔감화 OFF에서 학습한 DQN을 둔감화 ON 환경에 넣으면?
  실험 5 : 시드 반복 — 학습 시드(0, 1, 2 …)마다 결과가 얼마나 다른지 (평균 ± 표준편차)

정책 목록 (모델 파일이 있는 것만 자동으로 포함)
  기준선   : 알림없음, 고정알림, 규칙기반, 스마트규칙
  참고     : 오라클(참고) — 숨겨진 값을 아는 정책 (공정한 비교 대상 아님)
  DQN      : models/dqn_hab{on|off}_s0
  DQN γ.995: models/dqn_hab{on|off}_g995_s0     (python train_dqn.py --gamma 0.995 --tag _g995)
  밴딧(γ=0): models/dqn_hab{on|off}_bandit_s0   (python train_dqn.py --gamma 0 --tag _bandit)

결과는 results/ 폴더에 CSV로 저장 → plots.py가 그래프로 그린다.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from env.elder_env import ACTIONS
from env.profiles import KINDS
from metrics import run_episode
from policies import BASELINES, REFERENCE

EVAL_SEEDS = range(1000, 1050)    # 가상 어르신 50명 (학습에 안 씀)
LAMBDAS = {"λ×0.5": 0.015, "λ×1 (기본)": 0.03, "λ×2": 0.06}
VARIANTS = {"DQN": "", "DQN γ=0.995": "_g995", "밴딧(γ=0)": "_bandit"}   # 표시 이름 → 모델 태그
OUT = "results"


# ---------------------------------------------------------------- 정책 불러오기
def wrap(path):
    """저장된 DQN 모델을 policy(obs, env) 형태로 감싼다"""
    from stable_baselines3 import DQN
    model = DQN.load(path, device="cpu")

    def policy(obs, env):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)
    return policy


def find_model(hab: str, tag: str = "", seed: int = 0):
    for name in ("best_model.zip", "final_model.zip"):
        p = f"models/dqn_hab{hab}{tag}_s{seed}/{name}"
        if os.path.exists(p):
            return p
    return None


def load_dqn(hab: str, tag: str = "", seed: int = 0):
    try:
        import stable_baselines3  # noqa: F401
    except ImportError:
        return None
    p = find_model(hab, tag, seed)
    if p is None:
        return None
    print(f"  불러옴: {p}")
    return wrap(p)


def policies_for(hab: str, reference=True):
    pols = dict(BASELINES)
    for label, tag in VARIANTS.items():
        pol = load_dqn(hab, tag)
        if pol is not None:
            pols[label] = pol
    if "DQN" not in pols:
        print(f"  (둔감화 {hab.upper()} DQN 모델 없음 → 기준선만 평가)")
    if reference:
        pols.update(REFERENCE)
    return pols


def rows_to_df(rows, **meta):
    out = []
    for r in rows:
        d = {**meta, **{k: v for k, v in r.items() if k not in ("weekly", "actions")}}
        for w in range(4):
            d[f"week{w + 1}"] = r["weekly"][w, 0] / max(r["weekly"][w, 1], 1)
        for i, a in enumerate(ACTIONS):
            d[f"act_{a}"] = r["actions"][i]
        out.append(d)
    return out


def table(df, by):
    """평균 + 총보상 95% 신뢰구간 (어르신 50명 기준, ±1.96·표준오차)"""
    cols = ["success_rate", "alerts_per_day", "guardian", "late_success", "week1", "week4", "total_reward"]
    t = df.groupby(by, sort=False)[cols].mean()
    g = df.groupby(by, sort=False)["total_reward"]
    t["reward_ci95"] = 1.96 * g.std() / np.sqrt(g.count())
    return t.round(3)


# ---------------------------------------------------------------- 실험
def exp1():
    print("\n=== 실험 1: 둔감화 ON/OFF × 정책 ===")
    rows = []
    for hab in ("off", "on"):
        for pname, pol in policies_for(hab).items():
            res = [run_episode(pol, s, habituation=(hab == "on")) for s in EVAL_SEEDS]
            rows += rows_to_df(res, setting=f"둔감화{hab.upper()}", policy=pname)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/exp1_episodes.csv", index=False, encoding="utf-8-sig")
    print(table(df, ["setting", "policy"]))
    paired_vs_dqn(df)


def paired_vs_dqn(df):
    """같은 어르신(시드)끼리 짝지어 'DQN − 다른 정책' 총보상 차이의 평균과 95% 신뢰구간.
    어르신마다 점수 차이가 커서(자립형 +600, 건망증형 −600) 그냥 평균끼리 비교하면 신뢰구간이 넓어진다.
    같은 사람끼리 빼면 사람 간 차이가 지워져 정책 차이만 남는다 (대응표본 비교)."""
    if "DQN" not in df.policy.values:
        return
    print("\n[대응 비교] DQN − 다른 정책 (같은 어르신끼리, 총보상)")
    for setting, d in df.groupby("setting", sort=False):
        base = d[d.policy == "DQN"].set_index("seed")["total_reward"]
        for p in d.policy.unique():
            if p == "DQN":
                continue
            diff = base - d[d.policy == p].set_index("seed")["total_reward"]
            m, ci = diff.mean(), 1.96 * diff.std() / np.sqrt(len(diff))
            verdict = "DQN 우세" if m - ci > 0 else ("DQN 열세" if m + ci < 0 else "차이 불확실")
            print(f"  {setting} vs {p:10s}: {m:+8.1f}  (95% CI {m - ci:+.1f} ~ {m + ci:+.1f})  → {verdict}")


def exp2():
    print("\n=== 실험 2: 어르신 유형별 (둔감화 ON) ===")
    rows = []
    for pname, pol in policies_for("on").items():
        for kind in KINDS:
            res = [run_episode(pol, s, elder_kind=kind) for s in EVAL_SEEDS]
            rows += rows_to_df(res, policy=pname, elder_kind=kind)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/exp2_by_type.csv", index=False, encoding="utf-8-sig")
    print(table(df, ["elder_kind", "policy"]))
    for p in ("DQN", "오라클(참고)"):
        if p in df.policy.values:
            acts = df[df.policy == p].groupby("elder_kind", sort=False)[[f"act_{a}" for a in ACTIONS[1:]]].mean()
            acts = acts.div(acts.sum(axis=1), axis=0).round(2)
            print(f"\n{p}가 보낸 알림 비율 (대기 제외):\n", acts)


def exp3():
    print("\n=== 실험 3: 민감도 분석 (둔감화 ON, λ 변경) ===")
    rows = []
    for pname, pol in policies_for("on").items():
        for lname, lam in LAMBDAS.items():
            res = [run_episode(pol, s, lam_override=lam) for s in EVAL_SEEDS]
            rows += rows_to_df(res, policy=pname, lam=lname)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/exp3_sensitivity.csv", index=False, encoding="utf-8-sig")
    print(table(df, ["lam", "policy"]))


def exp4():
    print("\n=== 실험 4: 교차 평가 (어느 환경에서 학습했나 × 어느 환경에서 평가하나) ===")
    rows = []
    for train in ("off", "on"):
        pol = load_dqn(train)
        if pol is None:
            print(f"  (둔감화 {train.upper()} DQN 모델 없음 → 건너뜀)")
            continue
        for test in ("off", "on"):
            res = [run_episode(pol, s, habituation=(test == "on")) for s in EVAL_SEEDS]
            rows += rows_to_df(res, trained=f"학습:둔감화{train.upper()}", tested=f"평가:둔감화{test.upper()}")
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/exp4_cross.csv", index=False, encoding="utf-8-sig")
    print(table(df, ["tested", "trained"]))


def exp5():
    print("\n=== 실험 5: 학습 시드 반복 (같은 설정, 시드만 다르게) ===")
    rows = []
    for hab in ("off", "on"):
        for label, tag in VARIANTS.items():
            dirs = sorted(glob.glob(f"models/dqn_hab{hab}{tag}_s*"))
            for d in dirs:
                seed = int(d.rsplit("_s", 1)[1])
                pol = load_dqn(hab, tag, seed)
                if pol is None:
                    continue
                res = [run_episode(pol, s, habituation=(hab == "on")) for s in EVAL_SEEDS]
                rows += rows_to_df(res, setting=f"둔감화{hab.upper()}", policy=label, train_seed=seed)
    if not rows:
        print("  (모델 없음)")
        return
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/exp5_seeds.csv", index=False, encoding="utf-8-sig")
    per_seed = df.groupby(["setting", "policy", "train_seed"], sort=False)[
        ["success_rate", "week4", "guardian", "total_reward"]].mean()
    print("시드별:\n", per_seed.round(3))
    agg = per_seed.groupby(level=[0, 1], sort=False).agg(["mean", "std", "count"])
    print("\n시드 간 평균 ± 표준편차 (count = 시드 개수):\n", agg.round(3))

    # DQN vs 밴딧: 시드 여러 개를 평균 낸 뒤 같은 어르신끼리 비교 (시드 운을 줄인 가장 공정한 비교)
    on = df[df.setting == "둔감화ON"]
    if {"DQN", "밴딧(γ=0)"} <= set(on.policy):
        a = on[on.policy == "DQN"].groupby("seed")["total_reward"].mean()
        b = on[on.policy == "밴딧(γ=0)"].groupby("seed")["total_reward"].mean()
        d = (a - b).dropna()
        m, ci = d.mean(), 1.96 * d.std() / np.sqrt(len(d))
        na = on[on.policy == "DQN"].train_seed.nunique()
        nb = on[on.policy == "밴딧(γ=0)"].train_seed.nunique()
        verdict = "DQN 우세" if m - ci > 0 else ("밴딧 우세" if m + ci < 0 else "차이 불확실")
        print(f"\n[핵심] 둔감화ON  DQN(시드 {na}개 평균) − 밴딧(시드 {nb}개 평균), 같은 어르신끼리: "
              f"{m:+.1f} (95% CI {m - ci:+.1f} ~ {m + ci:+.1f}) → {verdict}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, choices=[1, 2, 3, 4, 5], default=None)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    for i, f in [(1, exp1), (2, exp2), (3, exp3), (4, exp4), (5, exp5)]:
        if args.exp in (None, i):
            f()
