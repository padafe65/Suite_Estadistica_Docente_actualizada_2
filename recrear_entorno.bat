@echo off
cd /d "%~dp0"
set PYTHONUTF8=1

py -3.12 --version >nul 2>&1
if errorlevel 1 (
    echo No se encontro Python 3.12 mediante el lanzador py.
    echo No se modifico la carpeta .venv.
    echo Instale Python 3.12 y confirme que "py -3.12 --version" funciona.
    pause
    exit /b 1
)

echo Este archivo eliminara y reconstruira solo la carpeta .venv de este proyecto.
echo El codigo fuente, data y datos_ejemplo no se modificaran.
set /p CONFIRMAR=Escriba RECREAR para continuar: 
if /I not "%CONFIRMAR%"=="RECREAR" (
    echo Cancelado. No se modifico .venv.
    pause
    exit /b 0
)

if exist ".venv" rmdir /s /q ".venv"
if exist ".venv" (
    echo No se pudo eliminar .venv. Cierre PyCharm y Streamlit e intentelo otra vez.
    pause
    exit /b 1
)

call preparar_entorno.bat
exit /b %errorlevel%
