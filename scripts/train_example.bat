@echo off
REM Example: train PiSSA on Qwen2.5-1.5B with seed 42
set ROOT=%~dp0..
cd /d "%ROOT%"
python scripts\run_train.py --method pissa --model qwen2.5-1.5b --seed 42
echo Adapter saved under outputs\qwen2.5-1.5b_pissa_seed42
