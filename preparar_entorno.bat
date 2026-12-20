@echo off
cd /d "%~dp0"
set PYTHONUTF8=1

py -3.12 --version >nul 2>&1
if errorlevel 1 (
    echo No se encontro Python 3.12 mediante el lanzador py.
    echo Instale Python 3.12 y vuelva a ejecutar este archivo.
    echo Luego confirme que el comando "py -3.12 --version" funciona.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" py -3.12 -m venv .venv
if errorlevel 1 (
    echo No se pudo crear .venv. Revise la instalacion de Python 3.12.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto error
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto error

echo Entorno listo. Inicie la app con iniciar_app.bat.
pause
exit /b 0

:error
echo Fallo la instalacion de dependencias. Revise la conexion y el mensaje anterior.
pause
exit /b 1
