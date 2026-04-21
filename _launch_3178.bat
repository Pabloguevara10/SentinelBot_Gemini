@echo off
title T3 BOT PRINCIPAL AAVEUSDT
color 0A
cd /d "C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2\.claude\worktrees\reverent-leavitt"
C:\Users\Santi\AppData\Local\Programs\Python\Python313\python.exe -X utf8 main_orquestador.py
echo.
echo [Proceso terminado]
pause > nul
del "%~f0"