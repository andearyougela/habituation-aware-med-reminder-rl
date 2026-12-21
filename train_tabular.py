"""
실험 7-A: 표 형태 Q-learning (12/7 추가)

질문: 숫자 18개짜리 State를 칸으로 나눠 '표'로 Q값을 배우면 어떻게 되나? → 왜 신경망(Deep)이 필요한지 데이터로 확인
환경·보상·학습량(100만 step)·ε 탐험 일정·γ는 DQN과 같게, Q값을 저장하는 방식만 '신경망 → 표'로 바꾼다.

State 나누기 (env/elder_env.py 의 _obs 18개를 칸 번호로 바꿈)
  coarse(거친 칸): 회차(3) × 회차 내 step(6) × 센서 복약(2) × 외출(2) × 이번 회차 알림 수(0/1/2/3+)
                   × 채널별 최근 반응률 높음/낮음(2^4) × 오늘 알림 수(0~3/4~5/6+) × 알림 꺼짐(2)  → 최대 약 2.8만 칸
  fine(세밀한 칸): 위에 더해 채널별 사용량 3단계, 반응률 3단계, 어제 알림 수 3단계 → 최대 수천만 칸
  처음 보는 칸은 Q값이 모두 0 → 가장 앞 행동(대기)을 고름

실행:  python train_tabular.py                 # coarse, 100만 step, 시드 0
       python train_tabular.py --bins fine
       python train_tabular.py --steps 5000000  # 데이터를 5배 줘도 따라오는지
결과:  models/tabq_{bins}[_steps]_s{seed}/best_q.pkl, logs/tabq_.../val_log.csv
"""
import argparse
import csv
import os
import pickle
import time
from collections import defaultdict

import numpy as np

from env.elder_env import ElderMedEnv, ACTIONS
from metrics import run_episode

TRAIN_SEED_BASE = 0
VAL_SEEDS = range(500, 520)
NA = len(ACTIONS)


def _b(x, edges):
    """x가 edges의 몇 번째 구간인지 (0, 1, 2 …)"""
    return int(np.searchsorted(edges, x, side="right"))


def discretize(obs, bins="coarse"):
    o = np.asarray(obs, dtype=float)
    slot = int(np.argmax(o[0:3]))
    t = int(round(o[3] * 5))
    det, out = int(o[4] > 0.5), int(o[5] > 0.5)
    a_slot = min(int(round(o[6] * 6)), 3)
    use7, resp7 = o[7:11], o[11:15]
    a_today = _b(round(o[15] * 10), [3.5, 5.5])
    muted = int(o[16] > 0.5)
    if bins == "coarse":
        resp = tuple(int(r >= 0.5) for r in resp7)
        return (slot, t, det, out, a_slot, resp, a_today, muted)
    use = tuple(_b(u, [0.15, 0.5]) for u in use7)
    resp = tuple(_b(r, [0.3, 0.6]) for r in resp7)
    a_yday = _b(round(o[17] * 10), [3.5, 5.5])
    return (slot, t, det, out, a_slot, use, resp, a_today, muted, a_yday)


def greedy_policy(Q, bins):
    def policy(obs, env):
        q = Q.get(discretize(obs, bins))
        return 0 if q is None else int(np.argmax(q))
    return policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bins", choices=["coarse", "fine"], default="coarse")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.1, help="학습률 (표의 한 칸을 목표 쪽으로 옮기는 비율)")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--explore", type=float, default=0.2, help="ε을 1→0.02로 줄이는 데 쓰는 학습 비율 (DQN과 같음)")
    ap.add_argument("--rscale", type=float, default=0.1, help="학습용 보상 배율 (DQN과 같음)")
    ap.add_argument("--val_every", type=int, default=25_000)
    args = ap.parse_args()

    tag = "" if args.steps == 1_000_000 else (f"_{args.steps // 1_000_000}M" if args.steps >= 1_000_000 else f"_{args.steps // 1000}k")
    name = f"tabq_{args.bins}{tag}_s{args.seed}"
    log_dir, model_dir = os.path.join("logs", name), os.path.join("models", name)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "val_log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["step", "total_reward", "success_rate", "alerts_per_day", "guardian", "visited_states"])

    rng = np.random.default_rng(args.seed)
    env = ElderMedEnv(seed=TRAIN_SEED_BASE + args.seed)
    obs, _ = env.reset(seed=TRAIN_SEED_BASE + args.seed)
    Q = defaultdict(lambda: np.zeros(NA))
    s = discretize(obs, args.bins)
    best, t0 = -np.inf, time.time()
    eps_steps = max(1, int(args.explore * args.steps))
    print(f"[{name}] 학습 시작: {args.steps:,} step, 칸 나누기={args.bins}")

    for step in range(1, args.steps + 1):
        eps = max(0.02, 1.0 - (1.0 - 0.02) * step / eps_steps)
        a = int(rng.integers(NA)) if rng.random() < eps else int(np.argmax(Q[s]))
        obs, r, done, _, _ = env.step(a)
        s2 = discretize(obs, args.bins)
        target = r * args.rscale + (0.0 if done else args.gamma * Q[s2].max())
        Q[s][a] += args.alpha * (target - Q[s][a])        # Q-learning: 칸 하나를 목표 쪽으로 alpha만큼
        s = s2
        if done:
            obs, _ = env.reset()
            s = discretize(obs, args.bins)

        if step % args.val_every == 0:
            pol = greedy_policy(dict(Q), args.bins)
            rows = [run_episode(pol, v) for v in VAL_SEEDS]
            m = {k: float(np.mean([x[k] for x in rows])) for k in ["total_reward", "success_rate", "alerts_per_day", "guardian"]}
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([step] + [round(m[k], 3) for k in ["total_reward", "success_rate", "alerts_per_day", "guardian"]] + [len(Q)])
            mark = ""
            if m["total_reward"] > best:
                best = m["total_reward"]
                with open(os.path.join(model_dir, "best_q.pkl"), "wb") as f:
                    pickle.dump({"bins": args.bins, "Q": dict(Q)}, f)
                mark = "  ★ best 저장"
            print(f"  step {step:>9,} | 검증 총보상 {m['total_reward']:7.1f} | 성공률 {m['success_rate']:.2f}"
                  f" | 하루 알림 {m['alerts_per_day']:.1f} | 보호자 {m['guardian']:.1f} | 방문한 칸 {len(Q):,}{mark}")

    print(f"[{name}] 완료: {(time.time() - t0) / 60:.1f}분, 최고 검증 총보상 {best:.1f}, 방문한 칸 {len(Q):,}개")


if __name__ == "__main__":
    main()
