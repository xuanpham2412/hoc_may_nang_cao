@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Chua co moi truong .venv. Tao bang py -3.11 -m venv .venv va cai requirements.txt.
  pause
  exit /b 1
)
if not exist "models\best_return_risk_model.joblib" (
  echo Thieu models\best_return_risk_model.joblib. Chay .\.venv\Scripts\python.exe train_model.py truoc.
  pause
  exit /b 1
)
if not exist "models\candidate_models.joblib" (
  echo Thieu models\candidate_models.joblib. Chay .\.venv\Scripts\python.exe train_model.py truoc.
  pause
  exit /b 1
)
if not exist "models\model_metrics.json" (
  echo Thieu models\model_metrics.json. Chay .\.venv\Scripts\python.exe train_model.py truoc.
  pause
  exit /b 1
)
if not exist "models\verification.json" (
  echo Thieu models\verification.json. Chay .\.venv\Scripts\python.exe train_model.py truoc.
  pause
  exit /b 1
)
if not exist "models\revision_results.json" (
  echo Thieu models\revision_results.json. Chay .\.venv\Scripts\python.exe run_revision_experiments.py truoc.
  pause
  exit /b 1
)
echo.
echo ===============================================================
echo   ShoeGuard Web Demo (Flask) dang khoi chay tai: http://127.0.0.1:8502
echo   Nhan Ctrl+C trong cua so nay de dung ung dung.
echo ===============================================================
echo.
".venv\Scripts\python.exe" app.py
pause
