@echo off
cd /d "C:\Users\11709\1016runs\runs_tangram_rooms_lstm_main"
start "" /b cmd /c run_new_q1.bat
ping -n 6 127.0.0.1 >nul
start "" /b cmd /c run_new_q2.bat
ping -n 6 127.0.0.1 >nul
start "" /b cmd /c run_new_q7.bat
ping -n 6 127.0.0.1 >nul
start "" /b cmd /c run_new_q8.bat
ping -n 6 127.0.0.1 >nul
