"""Where do the final complex-env policies fail?  Read-only, CPU, 1 thread per process.
Run from the 1016proj root:
  python analysis/policy_fail.py --runs <runs dir> [--episodes 300] [--out <dir>]
For every finished *_lstm_seed* run (model_final.pt) plus a random policy, roll out N fixed evaluation layouts
(eps 0.05, as in training eval) and classify each episode:
  success | wrong key | timeout:
     T1 never left the start room (target elsewhere)
     T2 left, but target never in view
     T3 target was in view, never picked (approach / recognition failure)
Also: rooms visited, unique cells, stuck at the end (<=3 cells in last 60 steps), turn / blocked-forward /
empty-pickup shares, distractor time and touches, wrong-key confusion (target vs picked + CLIP image cosine),
per-episode CSV and ASCII path maps of a few failures per run."""
import argparse, glob, json, os, sys, time, csv
import numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, os.getcwd())
from langexp.tangram import (TangramRoomsEnv, TangramRQNet, Instructions, AGENTS, visible_tangrams,
                             visible_distractors, room_of, COLOR_NAMES)

ap = argparse.ArgumentParser()
ap.add_argument('--runs', required=True)
ap.add_argument('--episodes', type=int, default=300)
ap.add_argument('--maps', type=int, default=3, help='ASCII path maps per failure type per run')
ap.add_argument('--out', default=None)
a = ap.parse_args()
out = a.out or os.path.join(a.runs, '_policy_fail')
os.makedirs(out, exist_ok=True)
t0 = time.time()


def ascii_map(env, path, start, tpos):
    g = [[' '] * env.width for _ in range(env.height)]
    for y in range(env.height):
        for x in range(env.width):
            c = env.grid.get(x, y)
            if c is None: continue
            if c.type == 'wall': g[y][x] = '#'
            elif c.type == 'door': g[y][x] = 'D'
            elif c.type == 'key': g[y][x] = str(COLOR_NAMES.index(c.color))
            elif c.type in ('ball', 'box'): g[y][x] = 'o' if c.type == 'ball' else 'b'
    cnt = {}
    for p in path: cnt[p] = cnt.get(p, 0) + 1
    for (x, y), k in cnt.items():
        if g[y][x] == ' ': g[y][x] = '.' if k == 1 else ('+' if k < 5 else '*')
    g[start[1]][start[0]] = 'S'
    g[tpos[1]][tpos[0]] = 'T'
    return '\n'.join(''.join(r) for r in g)


rows_all, summary, maps = [], [], []
runs = sorted(glob.glob(os.path.join(a.runs, '*_lstm_seed*')))
runs = [r for r in runs if os.path.exists(os.path.join(r, 'model_final.pt'))] + ['RANDOM']
for rd in runs:
    if rd == 'RANDOM':
        cfg = argparse.Namespace(**json.load(open(os.path.join(runs[0], 'config.json'))))
        name, q = 'RANDOM', None
    else:
        cfg = argparse.Namespace(**json.load(open(os.path.join(rd, 'config.json'))))
        name = os.path.basename(rd)
    ins = Instructions(cfg.keys, cfg.alpha, cfg.iso, cfg.seed, cfg.noise_mode, cfg.noise_frac)
    img = ins.images / np.linalg.norm(ins.images, axis=1, keepdims=True)
    if name != 'RANDOM':
        intr, state = AGENTS[cfg.agent]
        lt = None
        if state == 'clip': lt = np.load(cfg.lang, allow_pickle=True)['phrase_vecs']
        q = TangramRQNet(ins.project(ins.images), n_actions=cfg.n_actions, lang_table=lt, obj_color=True)
        q.load_state_dict(torch.load(os.path.join(rd, 'model_final.pt'), map_location='cpu')); q.eval()
    env = TangramRoomsEnv(len(ins.clean), cfg.room_size, cfg.rows, cfg.cols, cfg.min_keys, cfg.max_keys,
                          cfg.max_steps, cfg.distractors)
    erng = np.random.default_rng(55)
    nmap = {}
    for k in range(a.episodes):
        obs, _ = env.reset(seed=2_000_000 + k)
        iv = ins.sample(env.target, erng)
        start_room = room_of(env)
        tk = [p for p in env.grid.grid if p is not None and p.type == 'key' and COLOR_NAMES.index(p.color) == env.target][0]
        tx, ty = tk.cur_pos
        kk = env.room_size - 1
        troom = int(min(ty // kk, env.num_rows - 1) * env.num_cols + min(tx // kk, env.num_cols - 1))
        hc = q.zero_state(1) if q is not None else None
        o = (obs['image'], obs['direction'])
        rooms, path = {start_room}, [tuple(env.agent_pos)]
        seen_t, first_seen, dview, touch, turns, fblock, pempty = False, -1, 0, 0, 0, 0, 0
        n, done, picked, t_in_view_at_pick = 0, False, -1, False
        while not done:
            if q is not None:
                with torch.no_grad():
                    qv, hc = q.step(torch.as_tensor(o[0][None]), torch.tensor([o[1]]), torch.as_tensor(iv[None]), hc)
                act = int(erng.integers(cfg.n_actions)) if erng.random() < 0.05 else int(qv.argmax(1))
            else:
                act = int(erng.integers(cfg.n_actions))
            pos0 = tuple(env.agent_pos)
            vis_before = env.target in visible_tangrams(o[0])
            obs, r, te, tr, info = env.step(act)
            o, n, done = (obs['image'], obs['direction']), n + 1, te or tr
            turns += act in (0, 1)
            fblock += act == 2 and tuple(env.agent_pos) == pos0
            pempty += act == 3 and not te and 'touched' not in info
            rooms.add(room_of(env)); path.append(tuple(env.agent_pos))
            vt = visible_tangrams(o[0])
            if env.target in vt and not seen_t: seen_t, first_seen = True, n
            dview += bool(visible_distractors(o[0])); touch += 'touched' in info
            if info.get('wrong'):
                picked, t_in_view_at_pick = COLOR_NAMES.index(env.carrying.color), vis_before
        succ, wrong = r > 0, bool(info.get('wrong'))
        if succ: kind = 'success'
        elif wrong: kind = 'wrong'
        elif len(rooms) == 1 and troom != start_room: kind = 'T1_stay_start'
        elif not seen_t: kind = 'T2_never_saw_target'
        else: kind = 'T3_saw_not_picked'
        stuck = len(set(path[-60:])) <= 3 and not succ and not wrong
        row = dict(run=name, ep=k, kind=kind, length=n, rooms=len(rooms), left_start=int(len(rooms) > 1),
                   target_in_start=int(troom == start_room), saw_target=int(seen_t), first_seen=first_seen,
                   unique_cells=len(set(path)), stuck_end=int(stuck), turn_share=turns / n, blocked_fwd_share=fblock / n,
                   empty_pick_share=pempty / n, distractor_view_share=dview / n, touches=touch, n_keys=len(env.placed),
                   target=env.target, picked=picked, target_in_view_at_wrong_pick=int(t_in_view_at_pick),
                   picked_target_img_cos=float(img[picked] @ img[env.target]) if picked >= 0 else np.nan)
        rows_all.append(row)
        key = kind if kind != 'success' else None
        if key and nmap.get(key, 0) < a.maps:
            nmap[key] = nmap.get(key, 0) + 1
            maps.append(f'--- {name} ep {k} {kind} len {n} rooms {len(rooms)} stuck_end {int(stuck)} '
                        f'(S start, T target key, digits other keys, o/b distractors, . once, + 2-4x, * 5x+)\n'
                        + ascii_map(env, path, path[0], (tx, ty)))
    R = [r for r in rows_all if r['run'] == name]
    f = lambda key, sub=None: np.mean([r[key] for r in (sub if sub is not None else R)]) if (sub if sub is not None else R) else np.nan
    kinds = ['success', 'wrong', 'T1_stay_start', 'T2_never_saw_target', 'T3_saw_not_picked']
    s = dict(run=name, **{k: np.mean([r['kind'] == k for r in R]) for k in kinds})
    tin = [r for r in R if r['target_in_start']]; tout = [r for r in R if not r['target_in_start']]
    s.update(succ_target_in_start=np.mean([r['kind'] == 'success' for r in tin]) if tin else np.nan,
             succ_target_elsewhere=np.mean([r['kind'] == 'success' for r in tout]) if tout else np.nan,
             succ_2keys=np.mean([r['kind'] == 'success' for r in R if r['n_keys'] == 2]),
             succ_3keys=np.mean([r['kind'] == 'success' for r in R if r['n_keys'] == 3]),
             length=f('length'), rooms=f('rooms'), left_start=f('left_start'), unique_cells=f('unique_cells'),
             stuck_end_of_timeouts=np.mean([r['stuck_end'] for r in R if r['kind'].startswith('T')]) if any(r['kind'].startswith('T') for r in R) else np.nan,
             turn_share=f('turn_share'), blocked_fwd_share=f('blocked_fwd_share'), empty_pick_share=f('empty_pick_share'),
             distractor_view_share=f('distractor_view_share'), touches=f('touches'),
             saw_target=f('saw_target'),
             wrong_given_saw_target=np.mean([r['kind'] == 'wrong' for r in R if r['saw_target']]) if any(r['saw_target'] for r in R) else np.nan,
             wrong_with_target_in_view=np.mean([r['target_in_view_at_wrong_pick'] for r in R if r['kind'] == 'wrong']) if any(r['kind'] == 'wrong' for r in R) else np.nan,
             wrong_pick_img_cos=np.nanmean([r['picked_target_img_cos'] for r in R if r['kind'] == 'wrong']) if any(r['kind'] == 'wrong' for r in R) else np.nan)
    summary.append(s)
    print(f'{name}: ' + ' '.join(f'{k} {v:.2f}' if isinstance(v, float) else f'{k} {v}' for k, v in s.items() if k != 'run'),
          f'({time.time() - t0:.0f}s)', flush=True)
    # wrong-key confusion
    W = [r for r in R if r['kind'] == 'wrong']
    if W:
        cm = np.zeros((6, 6), int)
        for r in W: cm[r['target'], r['picked']] += 1
        print(f'  wrong-key confusion (rows target, cols picked; tangrams {list(ins.names)}):\n  ' +
              '\n  '.join(' '.join(f'{x:3d}' for x in row) for row in cm), flush=True)

with open(os.path.join(out, 'episodes.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, list(rows_all[0])); w.writeheader(); w.writerows(rows_all)
with open(os.path.join(out, 'summary.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, list(summary[0])); w.writeheader(); w.writerows(summary)
open(os.path.join(out, 'maps.txt'), 'w').write('\n\n'.join(maps))
# learning-curve digest from training logs
for rd in runs[:-1]:
    ev = [l.strip().split(',') for l in open(os.path.join(rd, 'eval.csv'))][1:]
    s = [float(x[1]) for x in ev]
    print(f'{os.path.basename(rd)} evals: ' + ' '.join(f'{int(x[0]) // 1000}k:{float(x[1]):.2f}' for x in ev[::2]),
          f'| last3 {np.mean(s[-3:]):.2f} max {max(s):.2f} auc {np.mean(s):.2f}')
    tr = list(csv.DictReader(open(os.path.join(rd, 'train_episodes.csv'))))
    for lo, hi in [(0, 100_000), (200_000, 300_000), (400_000, 500_001)]:
        T = [t for t in tr if lo <= int(t['global_step']) < hi]
        if T:
            print(f'   train {lo // 1000}-{hi // 1000}k: succ {np.mean([int(t["success"]) for t in T]):.2f} '
                  f'wrong {np.mean([int(t["wrong"]) for t in T]):.2f} len {np.mean([int(t["length"]) for t in T]):.0f} '
                  f'int_return {np.mean([float(t["int_return"]) for t in T]):.3f} n={len(T)}')
print(f'outputs in {out}; total {time.time() - t0:.0f}s')
