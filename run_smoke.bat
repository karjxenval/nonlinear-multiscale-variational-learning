@echo off
setlocal
python -m pytest -q
if errorlevel 1 exit /b 1
python RUN_EXPERIMENTS.py --config configs/smoke.json --output outputs_smoke
endlocal
