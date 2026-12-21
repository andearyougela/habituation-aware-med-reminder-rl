# 둔감화를 고려한 강화학습 기반 어르신 맞춤 복약 알림

> 알림은 '보내는 것'이 아니라 '닿는 것'이어야 한다.

어르신마다 잘 닿는 알림이 다르고(개인차), 같은 알림을 반복하면 반응이 줄어듭니다(둔감화). 이 프로젝트는 가상 어르신 시뮬레이터를 직접 만들고, 그 안에서 강화학습 에이전트(DQN)가 **언제, 어떤 알림을 보낼지** 스스로 배우게 했습니다. 그리고 미래를 내다보는 것이 정말 도움이 되는지 확인하려고, 지금만 보는 밴딧(γ = 0)과 공정하게 비교했습니다.

## 핵심 결과

| 질문 | 결과 (처음 보는 어르신 50명, 같은 어르신끼리 비교한 95% 신뢰구간) |
|---|---|
| 기본 설정에서 DQN이 밴딧보다 나은가? | 차이 없음: 총점 68 vs 69, 차이 −1.1 (−23.6 ~ +21.3). 다만 DQN은 알림을 하루 3.9번(밴딧 5.8번)으로 아끼는 다른 전략을 배움 |
| 둔감화가 더 강하면? | 2배 세기에서 DQN 우세: +38.2 (+18.6 ~ +57.8) |
| 이긴 이유가 '알림 꺼짐' 규칙 때문인가? | 아님: 규칙을 끄고 다시 학습해도 +34.5 (+13.7 ~ +55.3) |
| 다른 알고리즘이면? | 표 Q-learning은 DQN보다 확실히 낮음(신경망 필수). PPO는 DQN과 비슷하고, 2배 세기에서 밴딧보다 +41.4 (+15.9 ~ +67.0) |
| 둔감화를 모르고 학습하면? | 둔감화 없는 환경에서 학습한 DQN은 둔감화 환경에서 −182점, 둔감화 환경에서 학습한 DQN은 +87점 |

**결론:** 둔감화를 반영해 학습하는 것은 필수이고, 미래까지 내다보는 강화학습(DQN·PPO)은 둔감화가 강할 때 지금만 보는 밴딧보다 확실히 낫다.

![둔감화 세기별 DQN − 밴딧](code/results/figures/exp6_strength.png)

자세한 내용은 [프로젝트 보고서](docs/report.md)에 정리했습니다.

<details>
<summary>English summary</summary>

**Habituation-Aware Medication Reminders for Older Adults with Reinforcement Learning**

Medication reminders today ring at fixed times, in the same way, for everyone. But each older adult responds to different kinds of alerts (individual differences), and repeated alerts lose their effect over time (habituation). This project builds a simulated elderly-patient environment (Gymnasium) with four hidden user types, per-channel habituation, overall alert fatigue, and alert muting, and trains a DQN agent (Stable-Baselines3) to decide **when and how** to send reminders.

To test whether planning ahead matters, the DQN (γ = 0.99) is compared with an identical agent that only looks at the present (a bandit, γ = 0), on 50 unseen simulated users with paired 95% confidence intervals.

- At the default habituation strength, DQN and the bandit score the same (68 vs 69), but DQN learns a different strategy: fewer alerts per day (3.9 vs 5.8).
- At 2× habituation strength, DQN clearly wins (+38.2, CI +18.6 to +57.8), and PPO also beats the bandit (+41.4, CI +15.9 to +67.0).
- The gain is not caused by the muting rule (still +34.5 with muting off).
- Tabular Q-learning is clearly worse than DQN, so function approximation is needed.
- A DQN trained without habituation collapses in a habituation environment (−182 vs +87).

**Conclusion:** Training with habituation is essential, and forward-looking RL (DQN, PPO) clearly beats a present-only bandit when habituation is strong. All data come from a self-built simulator; see `docs/dataset.md`.

</details>

## 폴더 구성

```
README.md
requirements.txt
code/
├─ env/
│  ├─ profiles.py        가상 어르신 만들기 (유형 4개 + ±15% 무작위)
│  └─ elder_env.py       가상 어르신 시뮬레이터 (Gymnasium 형식) = State · Action · Reward
├─ policies.py           비교용 정책 (알림없음 · 고정알림 · 규칙기반 · 스마트규칙 · 오라클)
├─ metrics.py            한 에피소드(30일)를 돌리고 지표를 계산하는 공통 함수
├─ test_env.py           시뮬레이터 동작 확인 (Gymnasium 형식 검사 포함)
├─ train_dqn.py          DQN / 밴딧(γ=0) 학습
├─ train_ppo.py          PPO / Recurrent PPO 학습
├─ train_tabular.py      표 형태 Q-learning 학습
├─ evaluate.py           실험 1~5 (ON/OFF 비교, 유형별, 민감도, 교차 평가, 시드 반복)
├─ strength_eval.py      실험 6 (둔감화 세기별 비교)
├─ eval_algos.py         실험 7 (알고리즘 비교)
├─ plots.py              그래프 그리기
├─ collect.py, check_forgetful.py   보조 분석 스크립트
├─ run_*.bat             여러 학습을 한 번에 돌리는 Windows 배치 파일
├─ models/               학습된 모델 (각 폴더의 best_model.zip)
├─ logs/                 학습 기록 (검증 점수, 에피소드별 보상)
└─ results/              실험 결과 CSV와 그래프 (figures/)
docs/
├─ report.md             프로젝트 보고서 (문제 · 설계 · 결과 · 깨달은 점 · 한계)
├─ dataset.md            데이터(시뮬레이터)를 만든 방법
├─ dev_log.md            개발 기록 (환경 v1 → v3 수정 과정, 파라미터 조정 내역)
└─ slides/               프로포절 · 최종 발표 자료 (PDF)
```

## 실행 환경

- Python 3.11 (Windows 11 + Anaconda에서 개발)
- CPU만으로 학습 (외장 GPU 없음). 100만 step 학습 한 번에 약 18~48분
- 필요한 라이브러리: gymnasium, stable-baselines3, sb3-contrib, numpy, pandas, matplotlib

```bash
conda create -n rl python=3.11 -y
conda activate rl
pip install -r requirements.txt
```

## 실행 방법

모든 명령은 `code/` 폴더 안에서 실행합니다.

```bash
cd code
```

### 1. 시뮬레이터 확인 (1분 이내)

```bash
python test_env.py
```

### 2. 포함된 모델로 평가만 다시 하기 (학습 없이)

`models/`에 학습된 모델이 들어 있어서, 아래 명령으로 결과 CSV와 그래프를 다시 만들 수 있습니다.

```bash
python evaluate.py        # 실험 1~5  → results/exp1~5_*.csv
python strength_eval.py   # 실험 6    → results/exp6_*.csv, figures/exp6_strength.png
python plots.py           # 그래프    → results/figures/
```

실험 7(`eval_algos.py`)은 표 Q-learning 모델이 필요해서, 먼저 아래 3번의 `train_tabular.py`를 실행해야 합니다.

### 3. 처음부터 학습하기

```bash
# DQN (γ = 0.99)과 밴딧 (같은 DQN에서 γ만 0)
python train_dqn.py --hab on --seed 0
python train_dqn.py --hab on --gamma 0 --tag _bandit --seed 0
python train_dqn.py --hab off --seed 0                     # 둔감화 없는 환경 (교차 평가용)

# 둔감화 세기 실험: --scale 0.5 / 2 / 3, 알림 꺼짐 규칙 끄기: --no_mute
python train_dqn.py --hab on --scale 2 --seed 0
python train_dqn.py --hab on --scale 2 --no_mute --seed 0

# 다른 알고리즘
python train_ppo.py --algo ppo --seed 0                     # PPO
python train_ppo.py --algo rppo --seed 0                    # Recurrent PPO (LSTM)
python train_tabular.py --bins coarse                       # 표 Q-learning (거친 칸)
python train_tabular.py --bins fine --steps 5000000         # 표 Q-learning (세밀한 칸, 500만 step)

# 평가
python evaluate.py && python strength_eval.py && python eval_algos.py && python plots.py
```

- 발표 결과는 DQN 학습 3번(시드 0, 1, 2), 밴딧 2~3번, PPO 2번의 평균입니다. 시드는 `--seed`로 바꿉니다.
- Windows에서는 `run_strength.bat`, `run_strength2.bat`, `run_seed2.bat`, `run_algos.bat`을 더블클릭하면 해당 실험의 학습과 평가를 순서대로 실행합니다.
- 학습 중에는 노트북 전원을 연결하고 절전 모드를 꺼 두는 것을 권장합니다.

## 데이터셋

공개 데이터셋은 사용하지 않았습니다. 데이터는 직접 만든 가상 어르신 시뮬레이터(`code/env/`)가 에이전트와 상호작용하며 그 자리에서 만듭니다. 만든 방법, 어르신 유형과 수치, 둔감화 공식, 시드 구분은 [docs/dataset.md](docs/dataset.md)에 정리했습니다.

## 발표 자료

- [프로포절 발표 (PDF)](docs/slides/proposal.pdf)
- [최종 발표 (PDF)](docs/slides/final.pdf)

## 사용한 도구

- [Gymnasium](https://gymnasium.farama.org/): 강화학습 환경의 표준 형식
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/): DQN, PPO 구현
- [SB3-Contrib](https://sb3-contrib.readthedocs.io/): Recurrent PPO 구현
