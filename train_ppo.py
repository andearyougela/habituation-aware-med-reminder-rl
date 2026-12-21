"""
실험 7-B: PPO / Recurrent PPO (12/7 추가)

질문: 과거를 '기억'하는 에이전트(LSTM)는 숨겨진 피로를 더 잘 짐작해서 나아지는가?
  - PPO          : 정책 기반 강화학습, 지금 State만 봄 (MlpPolicy)          → 'DQN vs 정책 기반' 비교 기준
  - Recurrent PPO: PPO + LSTM 기억 (sb3-contrib의 RecurrentPPO, MlpLstmPolicy) → 'PPO vs 기억 있는 PPO' = 기억의 효과
환경·보상 배율(×0.1)·학습량(100만 step)·γ(0.99)·검증 방식(고정 어르신 20명)은 DQN과 같다.

준비:  pip install sb3-contrib      (Recurrent PPO용, (rl) 환경에서 한 번)
실행:  python train_ppo.py --algo ppo
       python train_ppo.py --algo rppo
       python train_ppo.py --algo rppo --smoke   # 1분 안에 끝나는 동작 확인 (저장 안 함)
결과:  models/{ppo|rppo}_habon_s{seed}/best_model.zip, logs/.../val_log.csv
"""
import argparse
import csv
import os
import time

import numpy as np
import gymnasium as gym
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from env.elder_env import ElderMedEnv
from metrics import run_episode

TRAIN_SEED_BASE = 0
VAL_SEEDS = range(500, 520)


class ScaleReward(gym.Wrapper):
    def __init__(self, env, scale):
        super().__init__(env)
        self.scale = scale

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return obs, r * self.scale, term, trunc, info


def make_policy(model, recurrent):
    """run_episode(policy(obs, env))에 넣을 수 있게 감싼다. LSTM은 에피소드(어르신)가 바뀌면 기억을 비운다."""
    state = {"env": None, "lstm": None}

    def policy(obs, env):
        if not recurrent:
            a, _ = model.predict(obs, deterministic=True)
            return int(a)
        start = state["env"] is not env
        if start:
            state["env"], state["lstm"] = env, None
        a, state["lstm"] = model.predict(obs, state=state["lstm"], episode_start=np.array([start]), deterministic=True)
        return int(a)
    return policy


class ValCallback(BaseCallback):
    def __init__(self, every, model_dir, log_path, recurrent, val_seeds, save=True, env_kw=None):
        super().__init__()
        self.every, self.model_dir, self.log_path = every, model_dir, log_path
        self.recurrent, self.val_seeds, self.save = recurrent, val_seeds, save
        self.best, self.next_at = -np.inf, every
        self.env_kw = env_kw or {}
        if save:
            with open(log_path, "w", newline="") as f:
                csv.writer(f).writerow(["step", "total_reward", "success_rate", "alerts_per_day", "guardian"])

    def _on_step(self):
        if self.num_timesteps < self.next_at:
            return True
        self.next_at += self.every
        pol = make_policy(self.model, self.recurrent)
        rows = [run_episode(pol, s, **self.env_kw) for s in self.val_seeds]
        m = {k: float(np.mean([r[k] for r in rows])) for k in ["total_reward", "success_rate", "alerts_per_day", "guardian"]}
        mark = ""
        if self.save:
            with open(self.log_path, "a", newline="") as f:
                csv.writer(f).writerow([self.num_timesteps] + [round(m[k], 3) for k in
                                       ["total_reward", "success_rate", "alerts_per_day", "guardian"]])
            if m["total_reward"] > self.best:
                self.best = m["total_reward"]
                self.model.save(os.path.join(self.model_dir, "best_model"))
                mark = "  ★ best 저장"
        print(f"  step {self.num_timesteps:>9,} | 검증 총보상 {m['total_reward']:7.1f} | 성공률 {m['success_rate']:.2f}"
              f" | 하루 알림 {m['alerts_per_day']:.1f} | 보호자 {m['guardian']:.1f}{mark}")
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["ppo", "rppo"], required=True)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_envs", type=int, default=4, help="동시에 돌리는 환경 수 (서로 다른 어르신)")
    ap.add_argument("--val_every", type=int, default=25_000)
    ap.add_argument("--scale", type=float, default=1.0, help="[12/7] 둔감화 세기 배율 (2 = 강)")
    ap.add_argument("--smoke", action="store_true", help="짧게 돌려 오류만 확인 (저장 안 함)")
    args = ap.parse_args()
    recurrent = args.algo == "rppo"
    if args.smoke:
        args.steps, args.val_every = 4_096, 2_048

    xs = "" if args.scale == 1.0 else f"_x{args.scale:g}"
    name = f"{args.algo}_habon{xs}_s{args.seed}"
    log_dir, model_dir = os.path.join("logs", name), os.path.join("models", name)
    if not args.smoke:
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)

    def make(i):
        def _f():
            e = ElderMedEnv(seed=TRAIN_SEED_BASE + args.seed * 100 + i, hab_scale=args.scale)
            e = Monitor(e, os.path.join(log_dir, f"env{i}") if not args.smoke else None)
            return ScaleReward(e, 0.1)
        return _f
    venv = DummyVecEnv([make(i) for i in range(args.n_envs)])
    venv.seed(TRAIN_SEED_BASE + args.seed)

    common = dict(learning_rate=3e-4, n_steps=512, batch_size=256, n_epochs=10, gamma=0.99,
                  gae_lambda=0.95, ent_coef=0.01, clip_range=0.2, seed=args.seed, verbose=0, device="cpu")
    if recurrent:
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO("MlpLstmPolicy", venv,
                             policy_kwargs=dict(lstm_hidden_size=128, net_arch=dict(pi=[128], vf=[128])), **common)
    else:
        from stable_baselines3 import PPO
        model = PPO("MlpPolicy", venv, policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])), **common)

    val_seeds = list(VAL_SEEDS)[:2] if args.smoke else VAL_SEEDS
    cb = ValCallback(args.val_every, model_dir, os.path.join(log_dir, "val_log.csv"), recurrent, val_seeds, save=not args.smoke,
                    env_kw={} if args.scale == 1.0 else dict(hab_scale=args.scale))
    print(f"[{name}{' (smoke)' if args.smoke else ''}] 학습 시작: {args.steps:,} step, 환경 {args.n_envs}개 동시")
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=cb, progress_bar=False)
    if args.smoke:
        print(f"[{name}] 동작 확인 완료 ({time.time() - t0:.0f}초)")
        return
    model.save(os.path.join(model_dir, "final_model"))
    print(f"[{name}] 완료: {(time.time() - t0) / 60:.1f}분, 최고 검증 총보상 {cb.best:.1f}, 저장 위치 {model_dir}")


if __name__ == "__main__":
    main()
