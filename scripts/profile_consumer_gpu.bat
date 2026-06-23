@echo off
REM Profile LoRA vs QLoRA on current GPU (matches paper methodology)
set ROOT=%~dp0..
cd /d "%ROOT%"
python peft_slm\profile.py --config configs\default.yaml --peft_method lora --output_json outputs\profile_lora.json
python peft_slm\profile.py --config configs\methods\qlora.yaml --output_json outputs\profile_qlora.json
echo Done. See outputs\profile_*.json
