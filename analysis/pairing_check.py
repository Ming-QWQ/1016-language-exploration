"""Read-only: how well does the shared random projection keep the text<->image pairing?"""
import sys, numpy as np
z = np.load(sys.argv[1] if len(sys.argv) > 1 else 'keyfeas_out/tangram/tangram_keys.npz', allow_pickle=True)
T, I = z['clean_text_vecs'].astype(float), z['image_vecs'].astype(float)
n = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
C0 = n(T) @ n(I).T
def st(Tp, Ip):
    C = n(Tp) @ n(Ip).T
    acc = (C.argmax(1) == np.arange(6)).mean()
    marg = np.mean([C[i, i] - np.delete(C[i], i).max() for i in range(6)])
    return acc, marg, np.corrcoef(C.ravel(), C0.ravel())[0, 1]
a, m, _ = st(T, I)
print(f'512-d CLIP: acc {a:.2f} margin {m:+.3f}  diag cos {np.diag(C0).mean():.3f} off-diag {C0[~np.eye(6, dtype=bool)].mean():.3f}')
for k in (32, 64, 128, 256):
    P = lambda s: np.random.default_rng(s).normal(size=(512, k)) / np.sqrt(k)
    a, m, r = st(T @ P(2022), I @ P(2022))
    R = np.array([st(T @ P(s), I @ P(s)) for s in range(1000)])
    print(f'k={k:3d} training P: acc {a:.2f} margin {m:+.3f} corr {r:.2f} | 1000 seeds: acc {R[:,0].mean():.2f} '
          f'margin {R[:,1].mean():+.3f} corr {R[:,2].mean():.2f}')
