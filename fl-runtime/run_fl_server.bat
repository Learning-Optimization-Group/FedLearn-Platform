@echo OFF
setlocal

if defined FEDLEARN_PYTHON (
    "%FEDLEARN_PYTHON%" "%~dp0fl_server.py" %*
    exit /b %errorlevel%
)

if exist "%~dp0..\.venv\Scripts\python.exe" (
    "%~dp0..\.venv\Scripts\python.exe" "%~dp0fl_server.py" %*
    exit /b %errorlevel%
)

if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0fl_server.py" %*
    exit /b %errorlevel%
)

python "%~dp0fl_server.py" %*
exit /b %errorlevel%
