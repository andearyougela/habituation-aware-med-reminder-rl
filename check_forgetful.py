"""건망증형(알림이 있어야 복용하는 어르신)에게 DQN이 30일 내내 알림을 계속 보내는지 주차별로 확인한다.

실행:  python check_forgetful.py            (DQN 시드 0 모델)
       python check_forgetful.py --seed 1   (다른 시드 모델)
결과:  화면 표 + results/check_forgetful.csv
"""
import argparse
import numpy as np
import pandas as pd

from env.elder_env import ElderMedEnv
from policies import never, smart_rule, oracle_budget
from evaluate import load_dqn

WEEKS = ["1주", "2주", "3주", "4주"]          # 29~30일차는 4주차에 합침


def weekly_log(policy, seed, kind):
    """한 어르신(30일)을 돌리며 주차별 [알림 수, 보호자 수, 성공, 회차 수, 알림 꺼진 날]을 센다"""
    env = ElderMedEnv(seed=seed, elder_kind=kind)
    obs, _ = env.reset(seed=seed)
    w = np.zeros((4, 5))
    done = False
    while not done:
        day = env.day
        wk = min(day // 7, 3)
        a = int(policy(obs, env))
        muted_before = env.muted
        obs, r, done, _, info = env.step(a)
        if 1 <= a <= 4:
            w[wk, 0] += 1
        elif a == 5:
            w[wk, 1] += 1
        if info["slot_done"] is not None:
            w[wk, 2] += float(info["slot_done"])
            w[wk, 3] += 1
            if info["slot"] == 2:              # 하루의 마지막 회차가 끝날 때 그날 꺼짐 여부 기록
                w[wk, 4] += float(muted_before)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kind", default="건망증형")
    args = ap.parse_args()

    pols = {"알림없음": never, "스마트규칙": smart_rule, "오라클+예산(참고)": oracle_budget}
    dqn = load_dqn("on", "", args.seed)
    if dqn is None:
        raise SystemExit("models/dqn_habon_s%d 모델을 찾지 못했습니다" % args.seed)
    pols = {"DQN": dqn, **pols}

    rows = []
    for name, pol in pols.items():
        for s in range(1000, 1050):
            w = weekly_log(pol, s, args.kind)
            for k in range(4):
                days = w[k, 3] / 3
                rows.append({"policy": name, "seed": s, "week": WEEKS[k],
                             "alerts_per_day": w[k, 0] / days,
                             "guardian_per_day": w[k, 1] / days,
                             "success": w[k, 2] / w[k, 3],
                             "muted_days": w[k, 4]})
    df = pd.DataFrame(rows)
    df.to_csv("results/check_forgetful.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    for col, title in [("alerts_per_day", "하루 알림 수 (휴대폰·소리 등, 보호자 제외)"),
                       ("guardian_per_day", "하루 보호자 연락 수"),
                       ("success", "복약 성공률"),
                       ("muted_days", "알림이 꺼져 있던 날 (주당, 평균)")]:
        t = df.pivot_table(index="policy", columns="week", values=col, aggfunc="mean")[WEEKS]
        print(f"\n[{args.kind}] {title}")
        print(t.round(2).to_string())

    # 개별 어르신: 4주차 성공률이 낮은 경우 알림을 줄였는지
    d4 = df[(df.policy == "DQN")]
    p = d4.pivot_table(index="seed", columns="week", values="alerts_per_day")[WEEKS]
    s4 = d4[d4.week == "4주"].set_index("seed")["success"]
    low = s4[s4 < 0.6].index
    print(f"\nDQN 4주차 성공률 0.6 미만 어르신: {len(low)}명")
    if len(low):
        g = d4[d4.week == "4주"].set_index("seed")["guardian_per_day"]
        out = p.loc[low].round(1)
        out["4주 보호자/일"] = g.loc[low].round(2)
        out["4주 성공률"] = s4.loc[low].round(2)
        print("하루 알림 수 (주차별)")
        print(out.to_string())


if __name__ == "__main__":
    main()
