"""Why does B (language NovelD) not beat E2 (event-id NovelD)?  Read-only analysis, CPU, 1 thread.
Run from the 1016proj root:  python analysis_b_vs_e2.py --runs <runs dir> [--sim-steps 150000] [--episodes 200]
Parts: 1 CLIP similarity of event texts; 2 NovelD reward share by event type on a random-policy stream (B vs E2);
3 rollouts of finished models (rooms visited, distractor time, success by target room); 4 per-seed final table."""
import argparse, glob, json, os, sys, time
import numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, os.getcwd())
from langexp.tangram import (TangramRoomsEnv, TangramRQNet, TangramQNet, Instructions, AGENTS, visible_tangrams,
                             visible_distractors, room_of, N_TANGRAMS, COLOR_NAMES, EV_ROOM)
from langexp.intrinsic import NovelD

ap = argparse.ArgumentParser()
ap.add_argument('--lang', default='keyfeas_out/tangram/tangram_rooms_lang.npz')
ap.add_argument('--runs', default=None)
ap.add_argument('--sim-steps', type=int, default=150000)
ap.add_argument('--sim-d', type=int, nargs='+', default=[0, 6])
ap.add_argument('--episodes', type=int, default=200)
ap.add_argument('--skip', nargs='*', default=[])
a = ap.parse_args()
L = np.load(a.lang, allow_pickle=True)
ev, texts = L['event_vecs'].astype(np.float32), [str(t) for t in L['event_texts']]
CATS = ['saw_key', 'pickup', 'distractor', 'room']
cat = lambda e: CATS[0] if e < 6 else CATS[1] if e < 12 else CATS[2] if e < 24 else CATS[3]
t0 = time.time()

if '1' not in a.skip:
    print('== 1. CLIP cosine similarity of event texts (mean over pairs) ==')
    C = ev @ ev.T
    idx = {c: [i for i in range(len(ev)) if cat(i) == c] for c in CATS}
    for c1 in CATS:
        row = []
        for c2 in CATS:
            m = C[np.ix_(idx[c1], idx[c2])]
            row.append(m[np.triu_indices(len(m), 1)].mean() if c1 == c2 else m.mean())
        print(f'{c1:>10} ' + ' '.join(f'{c2}:{v:.3f}' for c2, v in zip(CATS, row)))
    same = np.mean([C[i, i + 6] for i in range(6)])
    print(f'saw X key vs picked up X key (same key): {same:.3f}')
    for i in (0, 6, 12, 18, 24):
        nn_ = np.argsort(-C[i])[1:4]
        print(f'  "{texts[i]}" nearest: ' + '; '.join(f'"{texts[j]}" {C[i, j]:.2f}' for j in nn_))

if '2' not in a.skip:
    print('\n== 2. NovelD on the same random-policy event stream: share of normalised bonus by event type ==')
    for D in a.sim_d:
        nd = {k: NovelD(d, 0.5, 1e-4, 16, clip=10.0, seed=1, norm='episode', max_steps=120)
              for k, d in (('B', ev.shape[1]), ('E2', len(ev)))}
        vec = {'B': ev, 'E2': np.eye(len(ev), dtype=np.float32)}
        env = TangramRoomsEnv(6, 5, 2, 2, 2, 3, 120, D); rng = np.random.default_rng(0)
        env.reset(seed=0); cur = room_of(env)
        acc = {k: {c: 0.0 for c in CATS} for k in nd}; n_ev = {c: 0 for c in CATS}
        win = a.sim_steps // 5
        for t in range(1, a.sim_steps + 1):
            cb = env.carrying
            o, r, te, tr, _ = env.step(int(rng.integers(4)))
            evs = list(visible_tangrams(o['image']))
            if cb is None and env.carrying is not None:
                evs.append(N_TANGRAMS + COLOR_NAMES.index(env.carrying.color))
            evs += visible_distractors(o['image'])
            rm = room_of(env)
            if rm != cur:
                evs.append(EV_ROOM + rm); cur = rm
            for k, n in nd.items():
                seen, prev = set(n.seen), n.prev_n
                nov = n.novelty(vec[k][evs]) if evs else []
                raw, norm = n.step(evs, vec[k][evs] if evs else None)
                if k == 'B':
                    for e in evs:
                        if e not in seen: n_ev[cat(e)] += 1
                if raw > 0:
                    parts = [(e, max(float(x) - 0.5 * prev, 0)) for e, x in zip(evs, nov) if e not in seen]
                    s = sum(p for _, p in parts) or 1
                    for e, p in parts: acc[k][cat(e)] += norm * p / s
            if te or tr:
                env.reset(); cur = room_of(env)
                for n in nd.values(): n.reset_episode()
            if t % win == 0:
                tot_ev = sum(n_ev.values()) or 1
                print(f'D{D} {t // 1000:>4}k  new-event share ' + ' '.join(f'{c}:{n_ev[c] / tot_ev:.2f}' for c in CATS))
                for k in nd:
                    tot = sum(acc[k].values()) or 1
                    print(f'          {k:>2} bonus share   ' + ' '.join(f'{c}:{acc[k][c] / tot:.2f}' for c in CATS))
                # novelty per event type at this point
                for k in nd:
                    nv = nd[k].novelty(vec[k])
                    print(f'          {k:>2} RND novelty    ' + ' '.join(
                        f'{c}:{np.mean([nv[i] for i in range(len(ev)) if cat(i) == c]):.3g}' for c in CATS))
                acc = {k: {c: 0.0 for c in CATS} for k in nd}; n_ev = {c: 0 for c in CATS}
        print(f'  ({time.time() - t0:.0f}s)', flush=True)

if a.runs and '3' not in a.skip:
    print('\n== 3. Rollouts of finished models (eps 0.05, fixed eval layouts) ==')
    print('run | succ wrong tout | len | rooms visited | left start room | succ target-in-start / elsewhere | '
          'steps w/ distractor in view | distractor touches | key-in-view steps')
    for rd in sorted(glob.glob(os.path.join(a.runs, '*_lstm_seed*'))):
        mf = os.path.join(rd, 'model_final.pt')
        if not os.path.exists(mf): continue
        cfg = argparse.Namespace(**json.load(open(os.path.join(rd, 'config.json'))))
        ins = Instructions(cfg.keys, cfg.alpha, cfg.iso, cfg.seed, cfg.noise_mode, cfg.noise_frac)
        intr, state = AGENTS[cfg.agent]
        lt = None
        if state == 'clip': lt = np.load(cfg.lang, allow_pickle=True)['phrase_vecs']
        elif state == 'random':
            r_ = np.random.default_rng(777).normal(size=np.load(cfg.lang, allow_pickle=True)['phrase_vecs'].shape)
            lt = (r_ / np.linalg.norm(r_, axis=1, keepdims=True)).astype(np.float32)
        q = TangramRQNet(ins.project(ins.images), n_actions=cfg.n_actions, lang_table=lt, obj_color=True)
        q.load_state_dict(torch.load(mf, map_location='cpu')); q.eval()
        env = TangramRoomsEnv(len(ins.clean), cfg.room_size, cfg.rows, cfg.cols, cfg.min_keys, cfg.max_keys,
                              cfg.max_steps, cfg.distractors)
        erng = np.random.default_rng(55)
        S = []
        for k in range(a.episodes):
            obs, _ = env.reset(seed=2_000_000 + k)
            iv = ins.sample(env.target, erng)
            start = room_of(env)
            troom = [room_of_pos for room_of_pos in [None]][0]
            tpos = [p for p in env.grid.grid if p is not None and p.type == 'key' and COLOR_NAMES.index(p.color) == env.target]
            tx, ty = tpos[0].cur_pos
            kk = env.room_size - 1
            troom = int(min(ty // kk, env.num_rows - 1) * env.num_cols + min(tx // kk, env.num_cols - 1))
            hc = q.zero_state(1); o = (obs['image'], obs['direction'])
            visited, dview, touch, kview, n, done = {start}, 0, 0, 0, 0, False
            while not done:
                with torch.no_grad():
                    qv, hc = q.step(torch.as_tensor(o[0][None]), torch.tensor([o[1]]), torch.as_tensor(iv[None]), hc)
                act = int(erng.integers(cfg.n_actions)) if erng.random() < 0.05 else int(qv.argmax(1))
                obs, r, te, tr, info = env.step(act)
                o, n, done = (obs['image'], obs['direction']), n + 1, te or tr
                visited.add(room_of(env))
                dview += bool(visible_distractors(obs['image'])); kview += bool(visible_tangrams(obs['image']))
                touch += 'touched' in info
            S.append((r > 0, info.get('wrong', False), n, len(visited), len(visited) > 1, troom == start, dview, touch, kview))
        S = np.array(S, float)
        ins_, out_ = S[S[:, 5] == 1, 0], S[S[:, 5] == 0, 0]
        print(f'{os.path.basename(rd)} | {S[:, 0].mean():.2f} {S[:, 1].mean():.2f} {1 - S[:, 0].mean() - S[:, 1].mean():.2f} | '
              f'{S[:, 2].mean():.0f} | {S[:, 3].mean():.2f} | {S[:, 4].mean():.2f} | {ins_.mean():.2f} (n={len(ins_)}) / '
              f'{out_.mean():.2f} | {S[:, 6].mean():.1f} | {S[:, 7].mean():.2f} | {S[:, 8].mean():.1f}', flush=True)

if a.runs:
    print('\n== 4. Per-seed eval (mean of last 3 evals; done runs and running runs) ==')
    for rd in sorted(glob.glob(os.path.join(a.runs, '*_lstm_seed*'))):
        f = os.path.join(rd, 'eval.csv')
        if not os.path.exists(f): continue
        rows = [l.strip().split(',') for l in open(f)][1:]
        if not rows: continue
        s = [float(x[1]) for x in rows]
        print(f'{os.path.basename(rd)} step {rows[-1][0]} last3 {np.mean(s[-3:]):.3f} max {max(s):.3f} '
              f'auc {np.mean(s):.3f} done {os.path.exists(os.path.join(rd, "done"))}')
print(f'total {time.time() - t0:.0f}s')
