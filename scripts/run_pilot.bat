@echo off
cd /d "%~dp0"
echo [%date% %time%] START batch b005 >> pilot_log.txt
.venv\Scripts\python.exe -m langexp.batch --seeds 0-1 --workers 6 --agents A,B,E,E2 --vocabs easy --out runs_pilot_b005 -- --beta 0.05 >> pilot_log.txt 2>&1
echo [%date% %time%] END batch b005 exit=%errorlevel% >> pilot_log.txt
echo [%date% %time%] START batch b02 >> pilot_log.txt
.venv\Scripts\python.exe -m langexp.batch --seeds 0-1 --workers 6 --agents B,E,E2 --vocabs easy --out runs_pilot_b02 -- --beta 0.2 >> pilot_log.txt 2>&1
echo [%date% %time%] END batch b02 exit=%errorlevel% >> pilot_log.txt
echo [%date% %time%] ALL DONE >> pilot_log.txt
