@echo off
chcp 65001 > nul
cd /d "%~dp0"
echo ============================================================
echo  실험 7-B: PPO / Recurrent PPO - 현재 둔감화 세기
echo  전원 연결, 절전/화면 꺼짐 끄기, 이 창 안은 클릭하지 않기
echo ============================================================

python -c "import gymnasium, stable_baselines3, sb3_contrib" 2> nul
if errorlevel 1 goto nopkg
where python

rem --- 1분짜리 동작 확인: 오류가 나면 여기서 멈춤 ---
python train_ppo.py --algo ppo --smoke
if errorlevel 1 goto fail
python train_ppo.py --algo rppo --smoke
if errorlevel 1 goto fail

rem --- 본 학습: 시드 0 먼저, 그다음 시드 1 ---
python train_ppo.py --algo ppo --seed 0
python train_ppo.py --algo rppo --seed 0
python train_ppo.py --algo ppo --seed 1
python train_ppo.py --algo rppo --seed 1

rem --- 평가: 표 Q-learning 결과도 함께 묶음 ---
python eval_algos.py

echo.
echo 끝났습니다. results\exp7_gaps.csv 와 results\figures\exp7_algos.png 를 확인하세요.
pause
exit /b 0

:nopkg
echo.
echo [멈춤] 패키지가 없습니다. rl 환경에서 pip install sb3-contrib 를 실행한 뒤 다시 실행하세요.
echo.
pause
exit /b 1

:fail
echo.
echo [멈춤] 동작 확인에서 오류가 났습니다. 위 오류 메시지를 확인하세요.
pause
exit /b 1
