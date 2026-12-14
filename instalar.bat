@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo  Instalacao do app do TCC (faca isto em casa, COM internet)
echo ============================================================
echo.
set "PY="
py -3.11 --version >nul 2>nul && set "PY=py -3.11"
if not defined PY (py -3.12 --version >nul 2>nul && set "PY=py -3.12")
if not defined PY (py -3.13 --version >nul 2>nul && set "PY=py -3.13")
if not defined PY (py -3.10 --version >nul 2>nul && set "PY=py -3.10")
if not defined PY (python --version >nul 2>nul && set "PY=python")
if not defined PY (
  echo Python nao encontrado neste computador.
  echo Instale o Python 3.11 em https://www.python.org/downloads/
  echo e marque a opcao "Add python.exe to PATH" na instalacao.
  pause & exit /b 1
)
echo Usando: %PY%
%PY% --version
echo.
echo Criando ambiente isolado (.venv)...
%PY% -m venv .venv || (echo Falha ao criar o ambiente. & pause & exit /b 1)
echo Instalando bibliotecas (pode levar de 5 a 15 minutos)...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo Falha na instalacao. Verifique a internet. & pause & exit /b 1)
echo.
echo Testando...
".venv\Scripts\python.exe" -c "import tensorflow as tf, streamlit as st; m=tf.keras.models.load_model('models/coral_cnn_v2.keras'); print('TUDO OK - TensorFlow', tf.__version__, '- Streamlit', st.__version__)"
echo.
echo Se apareceu "TUDO OK" acima, use o iniciar_app.bat para abrir o app.
pause
