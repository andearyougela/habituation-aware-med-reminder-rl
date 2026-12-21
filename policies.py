"""
비교용 기준선 정책 (모두 policy(obs, env) -> action 형식)
obs[4] = 센서상 복약 여부, obs[5] = 외출 여부, env.t = 회차 안에서 몇 번째 step(0~5)

행동 번호: 0 대기 · 1 소리 · 2 음성 · 3 화면 · 4 휴대폰 · 5 보호자

[11/23 추가]
  - smart_rule : 사람이 '잘 짠' 규칙. 소리 대신 음성부터, 외출 중이면 휴대폰.
                 DQN의 이득이 '약한 기준선' 덕분인지 확인하기 위한 더 강한 비교 대상.
  - oracle     : 에이전트는 모르는 숨겨진 값(반응도, 둔감화, 피로)을 '훔쳐보고', 지금 당장 이득인 알림을
                 가장 잘 닿는 채널로 보내는 참고용 정책 = '정보를 다 아는 밴딧'. 공정한 경쟁자가 아니라 참고치.
[11/24 추가]
  - oracle_budget : 오라클 + 하루 알림 예산 6회. 알림을 '아껴서' 미래 반응을 지키는 계획형 참고치.
                    둔감화 ON에서 이것이 oracle보다 좋고 OFF에서는 나쁘면 → 장기 판단이 필요한 환경이라는 뜻.
"""
import numpy as np


def never(obs, env):            # 알림 없음 (하한선)
    return 0


def fixed(obs, env):            # 현재 서비스: 회차 시작에 소리 1회
    return 1 if env.t == 0 else 0


def always_sound(obs, env):     # 안 드셨으면 10분마다 소리 (둔감화 확인용)
    return 1 if obs[4] < 0.5 else 0


def rule(obs, env):             # 규칙 기반: 소리 → 음성 → 화면 → 보호자
    if obs[4] > 0.5:
        return 0
    return {0: 1, 1: 0, 2: 2, 3: 0, 4: 3, 5: 5}[env.t]


def smart_rule(obs, env):       # 잘 짠 규칙: 음성 → 화면 → 휴대폰 → 보호자, 외출 중이면 휴대폰
    if obs[4] > 0.5:
        return 0
    if env.t == 5:
        return 5
    if obs[5] > 0.5:            # 외출 중: 집 채널은 소용없음
        return 4 if env.t in (0, 2, 4) else 0
    return {0: 2, 1: 0, 2: 3, 3: 0, 4: 4}[env.t]


def _best_channel(env):
    probs = [env._response_prob(c) for c in ("sound", "voice", "screen", "phone")]
    k = int(np.argmax(probs))
    return k, probs[k]


def oracle(obs, env):           # 참고: 숨겨진 반응도·둔감화를 알고 '지금 당장' 이득이면 알림 (정보를 다 아는 근시안)
    if obs[4] > 0.5:
        return 0
    if env.t == 5:
        return 5
    k, p = _best_channel(env)
    gain = p * (1 - env.elder.self_take) * (10 - env.t)   # 이 알림 덕분에 지금 더 받을 기대 보상
    return k + 1 if gain > 1.0 else 0                      # 알림 비용(1)보다 크면 보냄 → 미래 피로는 계산 안 함


def oracle_budget(obs, env, budget=6):   # 참고: 위와 같되 하루 알림 예산을 둠 (미래 반응을 지키는 '계획형')
    if obs[4] > 0.5:
        return 0
    if env.t == 5:
        return 5
    left_slots = 2 - env.slot                # 남은 회차 몫으로 하루 1회씩은 남겨둠
    if env.alerts_today >= budget - left_slots:
        return 0
    return oracle(obs, env)


BASELINES = {"알림없음": never, "고정알림": fixed, "규칙기반": rule, "스마트규칙": smart_rule}
REFERENCE = {"오라클(참고)": oracle, "오라클+예산(참고)": oracle_budget}
