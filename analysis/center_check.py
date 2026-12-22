import sys, numpy as np
z = np.load(sys.argv[1], allow_pickle=True)
T, I = z['clean_text_vecs'].astype(float), z['image_vecs'].astype(float)
n = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
def st(Tp, Ip):
    C = n(Tp) @ n(Ip).T
    acc = (C.argmax(1) == np.arange(6)).mean()
    marg = np.mean([C[i, i] - np.delete(C[i], i).max() for i in range(6)])
    return acc, marg, np.diag(C).mean(), C[~np.eye(6, dtype=bool)].mean()
Tc, Ic = T - T.mean(0), I - I.mean(0)
for name, (A, B) in {'raw': (T, I), 'centred': (Tc, Ic), 'centred+renorm': (n(Tc), n(Ic))}.items():
    print(f'{name:15s} 512: acc {st(A, B)[0]:.2f} margin {st(A, B)[1]:+.3f} diag {st(A, B)[2]:.3f} off {st(A, B)[3]:.3f}')
    for k in (32, 128):
        P = lambda s: np.random.default_rng(s).normal(size=(512, k)) / np.sqrt(k)
        a, m, _, _ = st(A @ P(2022), B @ P(2022))
        R = np.array([st(A @ P(s), B @ P(s)) for s in range(1000)])
        print(f'{name:15s} k={k:3d} training P: acc {a:.2f} margin {m:+.3f} | 1000 seeds: acc {R[:,0].mean():.2f} margin {R[:,1].mean():+.3f} P(acc>=.5) {(R[:,0]>=.5).mean():.2f}')
# leave-one-out: mean from the other 5 tangrams only (no peeking at the tested pair)
acc = 0
for i in range(6):
    o = [j for j in range(6) if j != i]
    mt, mi = T[o].mean(0), I[o].mean(0)
    C = n(T - mt) @ n(I - mi).T
    acc += C[i].argmax() == i
print(f'centred 512 leave-one-out-mean acc {acc / 6:.2f}')
