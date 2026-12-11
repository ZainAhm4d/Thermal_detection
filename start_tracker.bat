@echo off
rem Person scan + follow: finds the motor's COM port and the scope camera by itself.
rem Extra options can be added after the name, e.g.  start_tracker.bat --record
cd /d "%~dp0"
python scripts\person_follow.py %*
pause
