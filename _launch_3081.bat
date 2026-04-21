@echo off
title T2 Servidor IA 8080
color 5F
cd /d "C:\Users\Santi\Downloads\pablo\ecosistema_evolutivo_bot_2\.claude\worktrees\reverent-leavitt"
C:\Users\Santi\AppData\Local\Programs\Python\Python313\python.exe -X utf8 -m ia_local.inference.model_server
echo.
echo [Proceso terminado]
pause > nul
del "%~f0"