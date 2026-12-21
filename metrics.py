"""
한 에피소드(30일)를 돌리고 평가 지표를 계산하는 공통 함수
test_env.py, evaluate.py에서 같이 쓴다.
"""
import numpy as np

from env.elder_env import ElderMedEnv, DAYS, ACTIONS


def run_episode(policy, seed, **env_kw):
    """policy(obs, env) -> action 으로 30일을 돌리고 지표를 돌려준다"""
    env = ElderMedEnv(seed=seed, **env_kw)
    obs, _ = env.reset(seed=seed)
    total, done = 0.0, False
    weekly = np.zeros((5, 2))                 # [주차(0~4)][성공, 전체]  (29~30일은 5주차)
    act_count = np.zeros(len(ACTIONS))
    late = np.zeros(2)                        # 21~30일차 [성공, 전체]
    while not done:
        a = int(policy(obs, env))
        act_count[a] += 1
        obs, r, done, _, info = env.step(a)
        total += r
        if info["slot_done"] is not None:     # 이번 step에 회차가 끝남
            ok = float(info["slot_done"])
            weekly[min(info["day"] // 7, 4)] += [ok, 1]
            if info["day"] >= 20:
                late += [ok, 1]
    s = env.stats
    return {
        "seed": seed,
        "elder": env.elder.name,
        "success_rate": s["taken"] / (s["taken"] + s["missed"]),
        "alerts_per_day": s["alerts"] / DAYS,
        "guardian": s["guardian"],
        "total_reward": total,
        "late_success": late[0] / late[1],     # 21~30일차 유지율
        "muted_days": s.get("muted_days", 0),  # [12/6] 집 알림이 꺼져 있던 날 수
        "weekly": weekly,
        "actions": act_count,
    }


def summarize(rows):
    """에피소드 여러 개의 평균"""
    keys = ["success_rate", "alerts_per_day", "guardian", "total_reward", "late_success"]
    out = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in keys}
    w = sum(r["weekly"] for r in rows)
    out["weekly"] = [round(float(a / b), 2) for a, b in w[:4]]
    return out
