@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo No existe el entorno virtual de este proyecto.
    echo Ejecute preparar_entorno.bat para crearlo.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" --version >nul 2>&1
if errorlevel 1 (
    echo El entorno .venv no puede iniciar. Puede apuntar a una instalacion de Python anterior.
    echo Lea README.md y ejecute recrear_entorno.bat despues de instalar Python 3.12.
    pause
    exit /b 1
)
set PYTHONUTF8=1
".venv\Scripts\python.exe" -m streamlit run app.py %*
if errorlevel 1 pause
