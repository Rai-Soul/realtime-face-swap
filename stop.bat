@echo off
echo Stopping FaceMorph processes...
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name = 'python.exe' AND CommandLine LIKE '%%main.py%%'\" | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
echo Done! FaceMorph has been closed.
