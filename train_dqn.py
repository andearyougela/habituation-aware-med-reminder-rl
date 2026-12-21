"""
DQN 학습 (Stable-Baselines3)  — v2 (11/22)

  python train_dqn.py                      # 둔감화 ON, 100만 step, 시드 0
  python train_dqn.py --hab off            # 둔감화 OFF 환경에서 학습 (실험 1 비교용)
  python train_dqn.py --steps 500000 --seed 1
  python train_dqn.py --gamma 0 --tag _bandit       # 밴딧 비교: 미래를 전혀 안 보는 에이전트
  python train_dqn.py --gamma 0.995 --tag _g995     # 더 먼 미래까지 보는 에이전트

결과
  models/dqn_hab{on|off}_s{seed}/best_model.zip    검증 점수가 가장 좋았던 모델 (평가에 이걸 씀)
  models/dqn_hab{on|off}_s{seed}/final_model.zip   마지막 모델
  logs/dqn_hab{on|off}_s{seed}/monitor.csv         학습 중 에피소드별 총보상 → 학습 곡선
  logs/dqn_hab{on|off}_s{seed}/val_log.csv         검증 기록 (고정된 어르신 20명)

[v1 → v2 바꾼 점]
  1) 검증: 매번 다른 어르신 5명 → '항상 같은' 어르신 20명 (시드 500~519).
     v1은 운 좋게 쉬운 어르신을 만난 모델이 best로 저장되는 문제가 있었다.
  2) 보상 스케일: 학습할 때만 보상 × 0.1 (점수 기록·평가는 원래 단위 그대로).
     Q값이 수백 단위로 커지면 신경망 학습이 불안정해지기 때문.
  3) 학습 길이·설정: 30만 → 100만 step, 신경망 128 → 256, 목표 네트워크 동기화 2천 → 5천 step.

MDP와의 대응
  - 환경(State·Action·Reward 정의) : env/elder_env.py 의 ElderMedEnv
  - Q 네트워크 : 입력 15 (State) → 은닉층 256 → 256 → 출력 6 (행동별 Q값)
  - 정책 : 학습 중엔 ε-greedy(가끔 무작위 행동으로 탐험), 평가 땐 Q값이 가장 큰 행동
"""
import argparse
import csv
import os
import time

import numpy as np
import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

from env.elder_env import ElderMedEnv
from metrics import run_episode

TRAIN_SEED_BASE = 0                 # 학습 환경 시드 (평가 시드 1000~1049와 겹치지 않게)
VAL_SEEDS = range(500, 520)         # 검증용 고정 어르신 20명


class ScaleReward(gym.Wrapper):
    """에이전트가 받는 보상만 줄여준다 (Monitor 기록은 이 바깥이 아니라 안쪽이라 원래 단위로 남음)"""
    def __init__(self, env, scale):
        super().__init__(env)
        self.scale = scale

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return obs, r * self.scale, term, trunc, info


class FixedValCallback(BaseCallback):
    """일정 step마다 고정된 어르신 20명으로 평가하고, 평균 총보상이 가장 높은 모델을 저장"""
    def __init__(self, hab, every, model_dir, log_path, scale=1.0, mute=True):
        super().__init__()
        self.hab, self.every, self.scale, self.mute = hab, every, scale, mute
        self.model_dir, self.log_path = model_dir, log_path
        self.best = -np.inf
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["step", "total_reward", "success_rate", "alerts_per_day", "guardian"])

    def _policy(self, obs, env):
        a, _ = self.model.predict(obs, deterministic=True)
        return int(a)

    def _on_step(self):
        if self.n_calls % self.every != 0:
            return True
        rows = [run_episode(self._policy, s, habituation=self.hab, hab_scale=self.scale, mute=self.mute) for s in VAL_SEEDS]
        m = {k: float(np.mean([r[k] for r in rows]))
             for k in ["total_reward", "success_rate", "alerts_per_day", "guardian"]}
        with open(self.log_path, "a", newline="") as f:
            csv.writer(f).writerow([self.num_timesteps] + [round(m[k], 3) for k in
                                   ["total_reward", "success_rate", "alerts_per_day", "guardian"]])
        mark = ""
        if m["total_reward"] > self.best:
            self.best = m["total_reward"]
            self.model.save(os.path.join(self.model_dir, "best_model"))
            mark = "  ★ best 저장"
        print(f"  step {self.num_timesteps:>9,} | 검증 총보상 {m['total_reward']:7.1f} | 성공률 {m['success_rate']:.2f}"
              f" | 하루 알림 {m['alerts_per_day']:.1f} | 보호자 {m['guardian']:.1f}{mark}")
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hab", choices=["on", "off"], default="on", help="둔감화 ON/OFF")
    ap.add_argument("--steps", type=int, default=1_000_000, help="총 학습 step (1 에피소드 = 540 step)")
    ap.add_argument("--seed", type=int, default=0, help="학습 시드 (안정성 확인 시 0, 1, 2)")
    ap.add_argument("--lr", type=float, default=3e-4, help="학습률")
    ap.add_argument("--gamma", type=float, default=0.99, help="미래 보상 할인율")
    ap.add_argument("--explore", type=float, default=0.2, help="ε을 1→0.02로 줄이는 데 쓰는 학습 비율")
    ap.add_argument("--rscale", type=float, default=0.1, help="학습용 보상 배율")
    ap.add_argument("--val_every", type=int, default=25_000, help="검증 주기 (step)")
    ap.add_argument("--scale", type=float, default=1.0, help="[12/6] 둔감화 세기 배율 (0.5 약, 1 현재, 2 강)")
    ap.add_argument("--no_mute", action="store_true", help="[12/7] 알림 꺼짐 규칙을 끈 환경에서 학습 (원인 분해 실험)")
    ap.add_argument("--tag", default="", help="모델 이름 꼬리표 (예: _g995, _bandit) → 기존 모델을 덮어쓰지 않음")
    args = ap.parse_args()

    hab = args.hab == "on"
    xs = "" if args.scale == 1.0 else f"_x{args.scale:g}"     # 세기 배율이 1이 아니면 이름에 표시 (기존 모델 덮어쓰지 않음)
    if args.no_mute:
        xs += "_nomute"
    name = f"dqn_hab{args.hab}{xs}{args.tag}_s{args.seed}"
    log_dir, model_dir = os.path.join("logs", name), os.path.join("models", name)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    env = ElderMedEnv(habituation=hab, seed=TRAIN_SEED_BASE + args.seed, hab_scale=args.scale, mute=not args.no_mute)
    env = Monitor(env, log_dir)                 # 원래 단위 총보상을 log_dir/monitor.csv에 기록
    env = ScaleReward(env, args.rscale)         # 에이전트에게는 줄인 보상 전달
    env.reset(seed=TRAIN_SEED_BASE + args.seed)

    model = DQN(
        "MlpPolicy", env,
        learning_rate=args.lr,
        buffer_size=200_000,            # 경험 저장소 크기 (과거 경험을 섞어 재사용 → 학습 안정)
        learning_starts=10_000,         # 처음 1만 step은 경험만 모음
        batch_size=128,
        gamma=args.gamma,
        train_freq=4,                   # 4 step마다 한 번 신경망 업데이트
        target_update_interval=5_000,   # 목표 네트워크 동기화 주기 (Q값 목표가 흔들리지 않게)
        exploration_fraction=args.explore,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.02,
        policy_kwargs=dict(net_arch=[256, 256]),
        seed=args.seed,
        verbose=0,
    )

    cb = FixedValCallback(hab, args.val_every, model_dir, os.path.join(log_dir, "val_log.csv"), scale=args.scale, mute=not args.no_mute)
    print(f"[{name}] 학습 시작: {args.steps:,} step (약 {args.steps // 540} 에피소드), "
          f"{args.val_every:,} step마다 고정 어르신 20명으로 검증")
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=cb, progress_bar=False)
    model.save(os.path.join(model_dir, "final_model"))
    print(f"[{name}] 완료: {(time.time() - t0) / 60:.1f}분, 최고 검증 총보상 {cb.best:.1f}, 저장 위치 {model_dir}")


if __name__ == "__main__":
    main()
