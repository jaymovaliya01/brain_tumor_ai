@echo off
REM Launch the Flask app using the virtualenv Python executable.
setlocal
if exist "%~dp0.venv\Scripts\python.exe" (
  "%~dp0.venv\Scripts\python.exe" "%~dp0app.py" %*
) else (
  python "%~dp0app.py" %*
)
endlocal
