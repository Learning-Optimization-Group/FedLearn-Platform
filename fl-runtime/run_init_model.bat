@echo OFF
setlocal

if defined FEDLEARN_PYTHON (
    "%FEDLEARN_PYTHON%" "%~dp0init_model.py" %*
    exit /b %errorlevel%
)

if exist "%~dp0..\.venv\Scripts\python.exe" (
    "%~dp0..\.venv\Scripts\python.exe" "%~dp0init_model.py" %*
    exit /b %errorlevel%
)

if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0init_model.py" %*
    exit /b %errorlevel%
)

python "%~dp0init_model.py" %*
exit /b %errorlevel%
