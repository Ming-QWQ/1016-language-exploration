@echo off
if not exist "C:\Users\11709\1016runs\runs_final" mkdir "C:\Users\11709\1016runs\runs_final"
cd /d "C:\Users\11709\OneDrive\Desktop\1016proj"
"C:\Users\11709\OneDrive\Desktop\1016proj\.venv\Scripts\python.exe" -m langexp.tangram --agent BE --state-novelty official --center-events --no-pickup-event --lang keyfeas_out\tangram\tangram_rooms_lang.npz --layout rooms --room-size 7 --rows 2 --cols 2 --distractors 6 --max-steps 240 --total-steps 1000000 --eval-every 25000 --n-actions 4 --recurrent --int-norm-window 20 --wrong-penalty 0.1 --seed 0 --out C:\Users\11709\1016runs\runs_final > "C:\Users\11709\1016runs\runs_final\log_BE_s0.txt" 2>&1
