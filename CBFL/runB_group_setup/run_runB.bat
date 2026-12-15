@echo off
cd /d "%~dp0"
echo === 1. Build cohort and features from eICU (first 24 h, 5 region clients) ===
python preprocess_eicu.py --eicu ..\eicu --out data_demo --client-by region --min-train-admissions 50
if errorlevel 1 (echo FAILED at preprocessing & pause & exit /b 1)
echo === 2. CBFL vs local, centralised and FedAvg (prolonged LOS) ===
python cbfl_shared.py --task prolonged_los --k 2 --ae-rounds 10 --ae-noise 0.1 --out results_headline
if errorlevel 1 (echo FAILED at CBFL & pause & exit /b 1)
echo === 3. Same for mortality ===
python cbfl_shared.py --task mortality --k 2 --ae-rounds 10 --ae-noise 0.1 --out results_headline
echo ALL DONE - see results_headline
pause
