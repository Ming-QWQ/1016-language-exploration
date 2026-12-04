@echo off
cd /d "C:\Users\11709\OneDrive\Desktop\1016proj"
.venv\Scripts\python.exe -m langexp.tangram_queue --agents B D --conds 0:0.3 0:1 --n-actions 4 --seeds 0 1 2 --max-procs 12 --out C:\Users\11709\1016runs\runs_tangram_rooms_lstm_main --suffix _rmS5R2C2D6_ctr_lstm --extra "--recurrent --layout rooms --room-size 5 --rows 2 --cols 2 --max-steps 120 --total-steps 300000 --eval-every 25000 --eval-episodes 40 --ckpt-every 50000 --distractors 6 --center-events --lang keyfeas_out/tangram/tangram_rooms_lang.npz" >> C:\Users\11709\1016runs\runs_tangram_rooms_lstm_main\queue_new_q10.log 2>&1
