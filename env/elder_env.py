"""
가상 어르신 복약 알림 환경 (Gymnasium 형식)

  - 하루 3회 복약, 회차마다 복약 허용 시간 60분
  - 에이전트는 10분마다 결정 → 회차당 6 step
  - 1 에피소드 = 30일 = 3 × 6 × 30 = 540 step

MDP 대응
  State  : _obs()      Action : ACTIONS      Reward : step() 안의 reward 계산

[11/24 추가] 장기 판단이 필요한 구조로 보강
  - 전체 알림 피로: 채널과 상관없이 받은 알림 총량 g만큼 모든 반응이 exp(−μ·g)배 (profiles.py)
  - 알림 끄기: 하루 알림이 mute_tol(5)회를 넘으면 넘은 1회당 15% 확률로 다음 날 집 알림(소리·음성·화면)을 꺼버림
  - State에 '오늘 보낸 알림 수' 추가 → 15차원에서 16차원
  - 근거: 숨겨진 값을 아는 오라클로 확인했을 때, 이전 환경에선 '매번 알림'이 최선이었지만(465 vs 예산 404)
          보강 후엔 '하루 예산을 두고 아끼기'가 이긴다(114 vs 155). 즉 미래를 내다봐야 이기는 환경이 됐다.

[11/27 v3] 부분 관찰 완화: State에 '오늘 집 알림이 꺼져 있는지', '어제 보낸 알림 수' 추가 (16 → 18차원)
  - v2에서 학습된 DQN이 오라클보다 100점 가까이 낮았고, 원인 후보가 숨겨진 상태(알림 꺼짐, 전체 피로)였다.
  - 실제 스마트 약통 앱은 사용자가 알림을 꺼둔 것을 알 수 있으므로 숨길 이유가 없는 정보다.
  - 전체 피로량 g 자체는 여전히 숨김 (실제로도 직접 측정할 수 없음) → 사용 기록으로 추론해야 함.

[11/22 조정]
  - 보호자 연락: 성공률 0.9 → 0.7, 비용 −5 → −8 (너무 쉬운 탈출구가 되지 않도록)
  - 실험용 스위치 추가: lam_override(민감도 분석), guardian_success, guardian_cost
"""
from collections import deque

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .profiles import CHANNELS, HOME_ONLY, sample_profile

N_SLOTS = 3           # 아침·점심·저녁
STEPS_PER_SLOT = 6    # 60분 / 10분
DAYS = 30

# 행동 번호 → 의미
ACTIONS = ["wait", "sound", "voice", "screen", "phone", "guardian"]
#           0       1        2        3         4        5

# 보상
R_TAKEN = 10.0        # 제때 복약
R_LATE = 1.0          # 한 step 늦을 때마다 깎이는 양 → 0분 +10, 50분 +5
R_MISSED = -10.0      # 허용 시간 끝까지 미복약
R_ALERT = -1.0        # 알림 1회 (피로 비용)
R_GUARDIAN = -8.0     # 보호자 연락 (보호자 부담)
GUARDIAN_SUCCESS = 0.7  # 보호자가 연락받고 챙겨드릴 확률


class ElderMedEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, habituation: bool = True, sensor_noise: bool = True,
                 elder_kind: str | None = None, safety_rule: bool = False, seed: int | None = None,
                 lam_override: float | None = None, global_fatigue: bool = True, mu_override: float | None = None,
                 mute: bool = True, mute_tol: int = 5, mute_rate: float = 0.15,
                 guardian_success: float = GUARDIAN_SUCCESS, guardian_cost: float = R_GUARDIAN,
                 hab_scale: float = 1.0):
        super().__init__()
        self.habituation = habituation      # 둔감화 ON/OFF 실험용 스위치
        self.sensor_noise = sensor_noise    # 센서 오차 ON/OFF
        self.elder_kind = elder_kind        # None이면 매 에피소드 유형 무작위
        self.safety_rule = safety_rule      # 마지막 step까지 미복약이면 보호자 연락 강제
        self.lam_override = lam_override    # 민감도 분석용 λ
        self.global_fatigue = global_fatigue  # 전체 알림 피로 ON/OFF (둔감화 ON일 때만 의미 있음)
        self.mu_override = mu_override      # 민감도 분석용 μ
        self.mute = mute                    # 알림 끄기: 하루 알림이 너무 많으면 다음 날 집 알림을 꺼버림
        self.mute_tol, self.mute_rate = mute_tol, mute_rate
        self.guardian_success = guardian_success
        self.guardian_cost = guardian_cost
        self.hab_scale = hab_scale          # [12/6] 둔감화 세기 배율: λ·μ·알림꺼짐 확률을 함께 곱함 (1.0 = 기존과 동일)

        self.action_space = spaces.Discrete(len(ACTIONS))
        # 관찰 18개, 모두 0~1로 정규화
        self.observation_space = spaces.Box(0.0, 1.0, shape=(18,), dtype=np.float32)
        self._rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self.elder = sample_profile(self._rng, self.elder_kind, lam_override=self.lam_override,
                                    mu_override=self.mu_override)
        if self.hab_scale != 1.0:                               # 세기 조절 실험용 (난수를 더 뽑지 않음 → 같은 시드 = 같은 어르신)
            self.elder.lam *= self.hab_scale
            self.elder.mu *= self.hab_scale
        self.day, self.slot, self.t = 0, 0, 0
        self.h = {c: 0.0 for c in CHANNELS}                      # 채널별 둔감화 누적량 (에이전트는 못 봄)
        self.g = 0.0                                            # 전체 알림 피로 누적량 (에이전트는 못 봄)
        self.muted = False                                      # 오늘 집 알림을 꺼둔 상태인지 (v3부터 에이전트가 봄)
        self.alerts_today = 0
        self.alerts_yesterday = 0
        self.hist_use = deque([np.zeros(4)] * 7, maxlen=7)      # 최근 7일 채널별 사용 횟수
        self.hist_resp = deque([np.zeros(4)] * 7, maxlen=7)     # 최근 7일 채널별 '반응해서 드신' 횟수
        self.today_use, self.today_resp = np.zeros(4), np.zeros(4)
        self.stats = {"taken": 0, "missed": 0, "alerts": 0, "guardian": 0}
        self._start_slot()
        return self._obs(), {}

    def _start_slot(self):
        """새 복약 회차 시작: 외출 여부를 정하고 회차 기록을 초기화"""
        self.t = 0
        self.taken = False          # 실제로 드셨는지 (진짜 정답, 보상 계산에 사용)
        self.detected = False       # 센서가 '드셨다'고 감지했는지 (에이전트가 보는 값)
        self.out = bool(self._rng.random() < self.elder.out_prob)
        self.alerts_this_slot = 0

    # ------------------------------------------------------------------ step
    def step(self, action):
        action = int(action)
        if self.safety_rule and self.t == STEPS_PER_SLOT - 1 and not self.taken:
            action = 5
        reward = 0.0
        used_channel = None
        slot_done_taken = None      # 이번 step에 회차가 끝났다면 성공 여부

        # 1) 행동 비용
        if 1 <= action <= 4:
            reward += R_ALERT
            self.alerts_this_slot += 1
            self.alerts_today += 1
            self.stats["alerts"] += 1
            used_channel = CHANNELS[action - 1]
        elif action == 5:
            reward += self.guardian_cost
            self.stats["guardian"] += 1

        # 2) 어르신 반응 (아직 안 드셨을 때만)
        if not self.taken:
            p = self.elder.self_take                        # 알림 없이 스스로 드실 확률
            if used_channel is not None:
                p_alert = self._response_prob(used_channel)
                p = 1 - (1 - p) * (1 - p_alert)             # 스스로 드시거나, 알림 보고 드시거나
            elif action == 5:
                p = self.guardian_success

            if self._rng.random() < p:
                self.taken = True
                reward += R_TAKEN - R_LATE * self.t         # 늦을수록 보상 감소
                self.stats["taken"] += 1
                if used_channel is not None:
                    self.today_resp[CHANNELS.index(used_channel)] += 1

        # 3) 둔감화: 채널을 쓰면 누적량 증가 (외출 중 집 채널은 아예 전달이 안 됐으니 제외)
        if used_channel is not None and self._delivered(used_channel):
            self.h[used_channel] += 1.0
            self.g += 1.0
        if used_channel is not None:
            self.today_use[CHANNELS.index(used_channel)] += 1

        # 4) 센서 감지 (오차 포함)
        if self.taken and not self.detected:
            self.detected = (not self.sensor_noise) or (self._rng.random() > self.elder.sensor_miss)
        elif not self.taken and self.sensor_noise and self._rng.random() < self.elder.sensor_false:
            self.detected = True                            # 약통만 열고 안 드신 경우

        # 5) 시간 진행
        info_day, info_slot, info_out = self.day, self.slot, self.out
        self.t += 1
        terminated = False
        if self.t >= STEPS_PER_SLOT:
            slot_done_taken = self.taken
            if not self.taken:
                reward += R_MISSED
                self.stats["missed"] += 1
            self.slot += 1
            if self.slot >= N_SLOTS:
                self._end_day()
            if self.day >= DAYS:
                terminated = True
            else:
                self._start_slot()

        info = {"taken": self.taken, "out": info_out, "day": info_day, "slot": info_slot,
                "slot_done": slot_done_taken, "elder": self.elder.name, **self.stats}
        return self._obs(), reward, terminated, False, info

    # ------------------------------------------------------------------ 내부 계산
    def _delivered(self, channel):
        if self.muted and channel in HOME_ONLY:
            return False
        return not (self.out and channel in HOME_ONLY)

    def _response_prob(self, channel):
        """반응 확률 = 기본 반응도 × exp(−λ·h)  (외출 중 집 채널은 0)"""
        if not self._delivered(channel):
            return 0.0
        base = self.elder.base_resp[channel]
        if not self.habituation:
            return base
        p = base * np.exp(-self.elder.lam * self.h[channel])
        if self.global_fatigue:
            p *= np.exp(-self.elder.mu * self.g)            # 어떤 채널이든 알림이 많으면 전부 무뎌짐
        return p

    def _end_day(self):
        """하루가 끝나면 둔감화가 조금 회복되고, 7일 기록을 한 칸 민다"""
        self.day += 1
        self.slot = 0
        # 알림이 하루 mute_tol회를 넘으면, 넘은 만큼 확률이 올라가며 다음 날 집 알림을 꺼버린다
        excess = max(0, self.alerts_today - self.mute_tol)
        u = self._rng.random()                  # 둔감화 ON/OFF와 상관없이 항상 뽑아서 난수 순서를 맞춤 (같은 시드 = 같은 어르신·같은 하루)
        self.muted = bool(self.habituation and self.mute and u < min(1.0, self.mute_rate * self.hab_scale * excess))
        self.stats["muted_days"] = self.stats.get("muted_days", 0) + int(self.muted)
        self.alerts_yesterday = self.alerts_today
        self.alerts_today = 0
        for c in CHANNELS:
            self.h[c] *= self.elder.recovery
        self.g *= self.elder.recovery
        self.hist_use.append(self.today_use)
        self.hist_resp.append(self.today_resp)
        self.today_use, self.today_resp = np.zeros(4), np.zeros(4)

    def _obs(self):
        """State: 에이전트가 볼 수 있는 정보만 (h나 어르신 유형은 숨겨져 있음)"""
        use7 = sum(self.hist_use) + self.today_use
        resp7 = sum(self.hist_resp) + self.today_resp
        slot_onehot = np.eye(N_SLOTS)[min(self.slot, N_SLOTS - 1)]
        obs = np.concatenate([
            slot_onehot,                                    # 3: 아침/점심/저녁
            [self.t / (STEPS_PER_SLOT - 1)],                # 1: 회차 안에서 몇 번째 step
            [float(self.detected)],                         # 1: 센서상 복약 여부
            [float(self.out)],                              # 1: 외출 중
            [self.alerts_this_slot / STEPS_PER_SLOT],       # 1: 이번 회차 알림 수
            np.minimum(use7 / (7 * N_SLOTS), 1.0),          # 4: 최근 7일 채널별 사용량
            resp7 / np.maximum(use7, 1.0),                  # 4: 최근 7일 채널별 반응률 → 둔감화 단서
            [min(self.alerts_today / 10.0, 1.0)],           # 1: 오늘 보낸 알림 수 → 하루 예산·알림 끄기 판단
            [float(self.muted)],                            # 1: 오늘 집 알림이 꺼져 있는지 (앱은 알 수 있는 정보)
            [min(self.alerts_yesterday / 10.0, 1.0)],       # 1: 어제 보낸 알림 수 → 피로 누적 단서
        ]).astype(np.float32)
        return np.clip(obs, 0.0, 1.0)
