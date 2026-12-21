"""
시뮬레이터로 step 단위 데이터 모으기 (세밀한 분석·시연용)

  정책 × 둔감화 ON/OFF × 시드 조합마다 30일을 돌리면서 매 step을 한 줄씩 기록한다.
  정책 비교표·그래프는 evaluate.py + plots.py가 담당하고, 이 파일은
  "어느 날 몇 분에 어떤 알림을 보냈고 결과가 어땠는지"를 남기는 용도다.

결과: results/steps.csv  (1 에피소드 = 540줄)
실행: python collect.py
"""
import csv
import os

from env.elder_env import ElderMedEnv, ACTIONS
from evaluate import policies_for

SEEDS = range(1000, 1010)        # 평가용 어르신 10명 (파일이 너무 커지지 않게)
OUT = "results"


def run(policy, seed, hab, writer, meta):
    env = ElderMedEnv(habituation=hab, seed=seed)
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        day, slot, t = env.day, env.slot, env.t        # step 전에 '언제'인지 기억
        action = policy(obs, env)
        sensor_before = int(obs[4] > 0.5)               # 에이전트가 본 정보
        obs, reward, done, _, info = env.step(action)
        writer.writerow({**meta, "seed": seed, "elder": env.elder.name,
                         "day": day + 1, "slot": ["아침", "점심", "저녁"][slot], "minute": t * 10,
                         "action": ACTIONS[action], "sensor_taken_before": sensor_before,
                         "out": int(info["out"]), "taken": int(info["taken"]),   # 실제 정답
                         "reward": reward})


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cols = ["policy", "setting", "seed", "elder", "day", "slot", "minute", "action",
            "sensor_taken_before", "out", "taken", "reward"]
    with open(f"{OUT}/steps.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for hab in ("off", "on"):
            for pname, pol in policies_for(hab).items():
                for seed in SEEDS:
                    run(pol, seed, hab == "on", w, {"policy": pname, "setting": f"둔감화{hab.upper()}"})
    print(f"저장 → {OUT}/steps.csv")
