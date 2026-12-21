@echo off
chcp 65001 > nul
cd /d "%~dp0"
echo ============================================================
echo  실험 6: 둔감화 세기 조절 - 학습 11번 + 평가 (약 4~5시간 예상)
echo  노트북 전원 연결, 절전 모드 끄기를 확인하세요.
echo  중간에 멈춰도 끝난 모델은 models 폴더에 남습니다.
echo ============================================================

python -c "import gymnasium, stable_baselines3, pandas, matplotlib" 2> nul
if errorlevel 1 (
  echo.
  echo [멈춤] 지금 이 창의 Python에는 학습에 필요한 패키지가 없습니다.
  echo   - 아나콘다를 쓰셨다면: Anaconda Prompt에서 conda activate 환경이름 후 다시 실행
  echo   - 처음 설치라면: python -m pip install gymnasium stable-baselines3 pandas matplotlib
  echo.
  pause
  exit /b 1
)
where python
python --version

rem --- 1순위: 약(0.5) / 강(2) 세기, 시드 0 ---
python train_dqn.py --hab on --scale 2 --seed 0
python train_dqn.py --hab on --scale 2 --gamma 0 --tag _bandit --seed 0
python train_dqn.py --hab on --scale 0.5 --seed 0
python train_dqn.py --hab on --scale 0.5 --gamma 0 --tag _bandit --seed 0

rem --- 2순위: 둔감화 없음(OFF) 밴딧 ---
python train_dqn.py --hab off --gamma 0 --tag _bandit --seed 0

rem --- 3순위: 시드 1 (결과가 운이 아닌지 확인) ---
python train_dqn.py --hab on --scale 2 --seed 1
python train_dqn.py --hab on --scale 2 --gamma 0 --tag _bandit --seed 1
python train_dqn.py --hab on --scale 0.5 --seed 1
python train_dqn.py --hab on --scale 0.5 --gamma 0 --tag _bandit --seed 1
python train_dqn.py --hab off --seed 1
python train_dqn.py --hab off --gamma 0 --tag _bandit --seed 1

rem --- 평가 ---
python strength_eval.py

echo.
echo 끝났습니다. results\exp6_gaps.csv 와 results\figures\exp6_strength.png 를 확인하세요.
pause
