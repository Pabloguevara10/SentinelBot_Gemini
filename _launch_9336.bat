@echo off
title T7 Monitor Pasivo AAVEUSDT
color 08
cd /d "C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2\.claude\worktrees\reverent-leavitt"
C:\Users\Santi\AppData\Local\Programs\Python\Python313\python.exe -X utf8 monitor_gestion_standalone.py --symbol AAVEUSDT --intervalo 15
echo.
echo [Proceso terminado]
pause > nul
del "%~f0"