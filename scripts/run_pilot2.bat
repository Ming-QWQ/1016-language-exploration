@echo off
cd /d "%~dp0"
echo [%date% %time%] START batch pilot2 b005 >> pilot2_log.txt
.venv\Scripts\python.exe -m langexp.batch --seeds 0-1 --workers 6 --agents A,B,E,E2 --vocabs easy --out runs_pilot2_b005 -- --beta 0.05 >> pilot2_log.txt 2>&1
echo [%date% %time%] END batch pilot2 b005 exit=%errorlevel% >> pilot2_log.txt
echo [%date% %time%] START batch pilot2 b02 >> pilot2_log.txt
.venv\Scripts\python.exe -m langexp.batch --seeds 0-1 --workers 6 --agents B,E,E2 --vocabs easy --out runs_pilot2_b02 -- --beta 0.2 >> pilot2_log.txt 2>&1
echo [%date% %time%] END batch pilot2 b02 exit=%errorlevel% >> pilot2_log.txt
echo [%date% %time%] ALL DONE >> pilot2_log.txt
