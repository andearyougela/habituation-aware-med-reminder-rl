"""
가상 어르신 프로필 (환경의 '숨겨진 성격')

에이전트는 이 값을 직접 볼 수 없고, 알림을 보내보며 반응으로 알아내야 한다.
수치의 근거는 docs/dataset.md의 '수치의 근거'와 docs/dev_log.md의 '파라미터 근거 표' 참고.

[11/22 조정]
  - 둔감화를 '몇 주에 걸쳐 서서히' 일어나도록 lam(λ)을 0.25~0.45 → 0.025~0.045로 낮추고
    recovery를 0.6 → 0.9로 올렸다 (하루 지나도 둔감화가 많이 남음 = 장기 누적).
[11/24 추가] 전체 알림 피로 μ = 0.02
  - 채널별 둔감화만 있으면 '다른 채널로 바꾸기'로 다 피할 수 있어서, 미래를 안 보는 밴딧도 DQN만큼 잘했다.
  - 실제 알림 피로는 채널을 가리지 않으므로, 어떤 알림이든 받은 총량 g에 따라 모든 반응이 exp(−μ·g)배로 줄게 했다.
  - 하루 5번씩 계속 알림 → g 평형값 ≈ 50 → 반응이 exp(−1) ≈ 37% 수준까지 떨어짐 (강한 가정 → 민감도 분석 대상).
  - 확인 기준: 같은 채널을 하루 3번씩 쓰면 반응도가 1주 후 약 60%, 2주 후 약 50%,
    4주 후 약 40%로 서서히 떨어진다 (h의 평형값 ≈ 3 / (1 − 0.9) = 30, exp(−0.03·30) ≈ 0.41).
"""
from dataclasses import dataclass, field
import numpy as np

# 알림 채널 (보호자 연락은 채널이 아니라 별도 행동으로 처리)
CHANNELS = ["sound", "voice", "screen", "phone"]   # 스피커 소리, 음성 안내, 화면+조명, 휴대폰·밴드
HOME_ONLY = {"sound", "voice", "screen"}            # 외출 중엔 효과 없는 채널


@dataclass
class ElderProfile:
    name: str
    self_take: float               # 10분마다 알림 없이 스스로 드실 확률 (건망증이 심할수록 낮음)
    base_resp: dict = field(default_factory=dict)  # 채널별 기본 반응 확률 (둔감화 전)
    lam: float = 0.03              # 둔감화 속도 λ : 클수록 같은 채널에 빨리 무뎌짐
    recovery: float = 0.90         # 하루 지나면 누적 사용량 h에 곱하는 값 (작을수록 빨리 회복)
    mu: float = 0.02               # 전체 알림 피로 속도 μ : 채널과 상관없이 알림을 많이 받을수록 모든 알림에 무뎌짐
    out_prob: float = 0.1          # 각 복약 회차에 외출 중일 확률
    sensor_miss: float = 0.05      # 드셨는데 센서가 못 잡을 확률
    sensor_false: float = 0.02     # 안 드셨는데 약통만 열어 '드셨다'로 잡힐 확률 (10분당)


# 유형별 기본값 (발표 슬라이드의 4가지 유형)
TEMPLATES = {
    "자립형": ElderProfile(
        "자립형", self_take=0.30,
        base_resp={"sound": 0.70, "voice": 0.75, "screen": 0.55, "phone": 0.50},
        lam=0.025, out_prob=0.20),
    "건망증형": ElderProfile(
        "건망증형", self_take=0.03,
        base_resp={"sound": 0.50, "voice": 0.65, "screen": 0.40, "phone": 0.35},
        lam=0.03, out_prob=0.05),
    "청력저하형": ElderProfile(
        "청력저하형", self_take=0.10,
        base_resp={"sound": 0.08, "voice": 0.10, "screen": 0.65, "phone": 0.55},
        lam=0.03, out_prob=0.15),
    "외출잦은형": ElderProfile(
        "외출잦은형", self_take=0.10,
        base_resp={"sound": 0.55, "voice": 0.60, "screen": 0.45, "phone": 0.70},
        lam=0.045, out_prob=0.55),
}
KINDS = list(TEMPLATES)


def sample_profile(rng: np.random.Generator, kind: str | None = None, noise: float = 0.15,
                   lam_override: float | None = None, mu_override: float | None = None) -> ElderProfile:
    """유형을 하나 고르고, 값에 작은 무작위 변화를 줘서 '같은 유형이라도 조금씩 다른' 어르신을 만든다.
    lam_override: 민감도 분석용. 지정하면 유형과 상관없이 λ를 이 값(±15%)으로 둔다."""
    if kind is None:
        kind = KINDS[rng.integers(len(KINDS))]
    t = TEMPLATES[kind]

    def jitter(x, lo=0.0, hi=1.0):
        return float(np.clip(x * (1 + rng.uniform(-noise, noise)), lo, hi))

    return ElderProfile(
        name=t.name,
        self_take=jitter(t.self_take),
        base_resp={c: jitter(p) for c, p in t.base_resp.items()},
        lam=jitter(lam_override if lam_override is not None else t.lam, 0.0, 2.0),
        recovery=jitter(t.recovery, 0.0, 0.99),
        mu=jitter(mu_override if mu_override is not None else t.mu, 0.0, 1.0),
        out_prob=jitter(t.out_prob),
        sensor_miss=t.sensor_miss,
        sensor_false=t.sensor_false,
    )
