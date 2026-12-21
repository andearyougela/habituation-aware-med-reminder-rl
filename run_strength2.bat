@echo off
chcp 65001 > nul
cd /d "%~dp0"
echo ============================================================
echo  실험 6-2: 매우 강한 세기(3배) + 원인 분해(강·꺼짐없음)
echo  학습 8번 + 평가 (약 3~4시간 예상)
echo  전원 연결, 절전/화면 꺼짐 끄기, 이 창 안은 클릭하지 않기
echo ============================================================

python -c "import gymnasium, stable_baselines3, pandas, matplotlib" 2> nul
if errorlevel 1 (
  echo.
  echo [멈춤] 이 창의 Python에 학습 패키지가 없습니다. Anaconda Prompt에서 conda activate rl 후 다시 실행하세요.
  echo.
  pause
  exit /b 1
)
where python
python --version

rem --- 1순위: 매우 강한 세기 (3배) ---
python train_dqn.py --hab on --scale 3 --seed 0
python train_dqn.py --hab on --scale 3 --gamma 0 --tag _bandit --seed 0

rem --- 2순위: 강(2배)에서 알림 꺼짐만 끈 환경 ---
python train_dqn.py --hab on --scale 2 --no_mute --seed 0
python train_dqn.py --hab on --scale 2 --no_mute --gamma 0 --tag _bandit --seed 0

rem --- 시드 1 (결과가 운이 아닌지 확인) ---
python train_dqn.py --hab on --scale 3 --seed 1
python train_dqn.py --hab on --scale 3 --gamma 0 --tag _bandit --seed 1
python train_dqn.py --hab on --scale 2 --no_mute --seed 1
python train_dqn.py --hab on --scale 2 --no_mute --gamma 0 --tag _bandit --seed 1

rem --- 평가 (기존 세기 + 새 조건 모두) ---
python strength_eval.py

echo.
echo 끝났습니다. results\exp6_gaps.csv 와 results\figures\exp6_strength.png 를 확인하세요.
pause
