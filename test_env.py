"""
시뮬레이터가 상식적으로 동작하는지 확인하는 테스트
  1) Gymnasium 형식 검사
  2) 간단한 정책들로 30일 돌려서 지표 비교 (둔감화 OFF / ON)
  3) 둔감화 확인: 같은 채널만 쓰면 주차가 갈수록 복약률이 떨어지는지
실행: python test_env.py
"""
from env.elder_env import ElderMedEnv
from metrics import run_episode, summarize
from policies import never, fixed, always_sound, rule


def evaluate(policy, n=50, **kw):
    return summarize([run_episode(policy, seed, **kw) for seed in range(n)])


if __name__ == "__main__":
    try:
        from gymnasium.utils.env_checker import check_env
        check_env(ElderMedEnv(seed=0))
        print("Gymnasium 형식 검사 통과\n")
    except ImportError:
        print("(형식 검사 생략)\n")

    for hab in (False, True):
        print(f"=== 둔감화 {'ON' if hab else 'OFF'} ===")
        for name, pol in [("알림 없음", never), ("고정 알림", fixed),
                          ("매번 소리", always_sound), ("규칙 기반", rule)]:
            print(f"{name:6s}", evaluate(pol, habituation=hab))
        print()

    print("=== 둔감화 확인: 건망증형에게 같은 소리만 (센서 오차 끔) ===")
    for name, pol in [("고정 알림(하루 3번)", fixed), ("매번 소리", always_sound)]:
        for hab in (False, True):
            r = evaluate(pol, habituation=hab, elder_kind="건망증형", sensor_noise=False)
            print(f"{name} 둔감화 {'ON ' if hab else 'OFF'} 1~4주차 복약률: {r['weekly']}  하루 알림 {r['alerts_per_day']}")
