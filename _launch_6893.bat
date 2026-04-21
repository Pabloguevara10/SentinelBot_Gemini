@echo off
title T4 Diagnostico del Sistema
color 09
cd /d "C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2\.claude\worktrees\reverent-leavitt"
C:\Users\Santi\AppData\Local\Programs\Python\Python313\python.exe -X utf8 diagnostico_sistema.py --watch
echo.
echo [Proceso terminado]
pause > nul
del "%~f0"