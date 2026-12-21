@echo off
chcp 65001 > nul
cd /d "%~dp0"
echo ============================================================
echo  실험 6-3: 강(2배)·매우강(3배) 시드 2 추가 + 강(2배) PPO
echo  학습 6번 + 평가 (약 2시간 30분 예상)
echo  전원 연결, 절전/화면 꺼짐 끄기, 이 창 안은 클릭하지 않기
echo ============================================================

python -c "import gymnasium, stable_baselines3, pandas, matplotlib" 2> nul
if errorlevel 1 goto nopkg
where python

rem --- 1분짜리 동작 확인 (바뀐 PPO 코드) ---
python train_ppo.py --algo ppo --scale 2 --smoke
if errorlevel 1 goto fail

rem --- 2순위 먼저 (짧음): 강(2배)에서 PPO ---
python train_ppo.py --algo ppo --scale 2 --seed 0
python train_ppo.py --algo ppo --scale 2 --seed 1

rem --- 1순위: 시드 2 추가 ---
python train_dqn.py --hab on --scale 2 --seed 2
python train_dqn.py --hab on --scale 2 --gamma 0 --tag _bandit --seed 2
python train_dqn.py --hab on --scale 3 --seed 2
python train_dqn.py --hab on --scale 3 --gamma 0 --tag _bandit --seed 2

rem --- 평가 (모든 세기 다시) ---
python strength_eval.py

echo.
echo 끝났습니다. results\exp6_gaps.csv 와 results\figures\exp6_strength.png 를 확인하세요.
pause
exit /b 0

:nopkg
echo.
echo [멈춤] 이 창의 Python에 학습 패키지가 없습니다. Anaconda Prompt에서 conda activate rl 후 다시 실행하세요.
echo.
pause
exit /b 1

:fail
echo.
echo [멈춤] 동작 확인에서 오류가 났습니다. 위 오류 메시지를 확인하세요.
pause
exit /b 1
