# Suite Estadística Docente actualizada 2

Aplicación interactiva de estadística construida con Python y Streamlit.

## Abrir el proyecto en PyCharm

Abra como proyecto la carpeta `Suite_Estadistica_Docente_actualizada_2` que contiene este archivo `README.md`. El proyecto usa rutas relativas a su propia carpeta; no necesita estar en `F:` ni depender de la versión 1.

En PyCharm, seleccione como intérprete `G:\Suite_Estadistica_Docente_actualizada_2\.venv\Scripts\python.exe` después de preparar el entorno. No copie `.venv` desde otra carpeta o equipo.

## Preparar y ejecutar

Instale Python 3.12 para Windows y verifique en PowerShell:

```powershell
py -3.12 --version
```

Luego haga doble clic en `preparar_entorno.bat` y después en `iniciar_app.bat`. El primero crea un entorno propio para esta carpeta e instala `requirements.txt`.

Si ya existe un `.venv` que apunta a otra instalación de Python, cierre PyCharm y Streamlit, ejecute `recrear_entorno.bat` y escriba `RECREAR` cuando lo solicite. Ese archivo reconstruye solo `.venv`.

También puede hacerlo desde PowerShell, dentro de esta carpeta:

```powershell
Remove-Item -Recurse -Force .venv
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

## Datos

- Coloque datos privados o propios en `data/`. Git ignora su contenido y conserva `.gitkeep` para mantener la carpeta.
- `datos_ejemplo/` contiene los archivos de ejemplo que sí forman parte del proyecto.
- La carga de archivos seleccionados se mantiene en la sesión y se invalida cuando cambia el archivo. Esto evita volver a interpretar los mismos Excel/CSV en cada interacción.

## Preparar un repositorio de GitHub

Este proyecto es independiente si se abre y se versiona desde esta carpeta. `.gitignore` excluye `.venv`, configuraciones locales de PyCharm, `data/` y el ZIP de respaldo.

Para publicar en un repositorio nuevo llamado `Suite_Estadistica_Docente_actualizada_2`, cree primero un repositorio vacío en GitHub. Luego ejecute desde PowerShell aquí:

```powershell
git init -b main
git add .
git status
git commit -m "Preparar Suite Estadística Docente actualizada 2"
git remote add origin https://github.com/USUARIO/Suite_Estadistica_Docente_actualizada_2.git
git push -u origin main
```

Reemplace `USUARIO` por su usuario de GitHub y revise `git status` antes del primer commit.
