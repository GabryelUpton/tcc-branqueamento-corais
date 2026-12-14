@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo O app ainda nao foi instalado neste computador. Rode primeiro o instalar.bat.
  pause & exit /b 1
)
echo Abrindo o app em http://localhost:8501 ...
echo (Deixe esta janela aberta durante a apresentacao. Para encerrar, feche-a.)
start "" cmd /c "timeout /t 10 >nul & start http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run app.py
pause
