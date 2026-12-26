"""Hand-motion features for reading cube turns from the solver's hands (mirrors src/vision/handModel.ts)."""
import json, numpy as np

KEY = [0, 4, 5, 8, 9, 12, 17, 20]  # wrist, thumb tip, index knuckle+tip, middle knuckle+tip, pinky knuckle+tip


def hands(d):
    """Per frame: the solver's right hand (left of the cube in the picture) and left hand, as 21x3 arrays or None."""
    T, R, L = [], [], []
    cx = 0.5
    for fr in d["frames"]:
        inp = fr["input"]
        if inp["front"]:
            cx = inp["front"]["centers"][4]["x"]
        r = l = None
        for h in inp["hands"]:
            if len(h) < 21:
                continue
            a = np.array([[p["x"], p["y"], p.get("z", 0)] for p in h])
            if a[0, 0] < cx:
                r = a
            else:
                l = a
        T.append(fr["t"]); R.append(r); L.append(l)
    return np.array(T, float), R, L


def norm(a):
    sc = np.linalg.norm(a[9, :2] - a[0, :2]) or 1
    return (a - a[0]) / sc, a[0], sc


def at(seq, T, t):
    i = int(np.argmin(np.abs(T - t)))
    for k in range(4):
        for j in (i - k, i + k):
            if 0 <= j < len(seq) and seq[j] is not None:
                return seq[j]
    return None


def speed_series(T, R, L):
    s = np.zeros(len(T))
    for i in range(1, len(T)):
        v = 0
        for seq in (R, L):
            a, b = seq[i - 1], seq[i]
            if a is None or b is None:
                continue
            na, nb = norm(a)[0], norm(b)[0]
            v += np.mean(np.linalg.norm(nb[:, :2] - na[:, :2], axis=1))
        s[i] = v
    return s


def peaks(T, s, sep=300):
    """Local maxima of (lightly smoothed) finger speed, at least `sep` ms apart: candidate turns."""
    k = np.convolve(np.nan_to_num(s), [0.25, 0.5, 0.25], "same")
    out = []
    for i in range(1, len(k) - 1):
        if k[i] >= k[i - 1] and k[i] >= k[i + 1] and k[i] > 0:
            if out and T[i] - out[-1][0] < sep:
                if k[i] > out[-1][1]:
                    out[-1] = (T[i], k[i])
            else:
                out.append((T[i], k[i]))
    return out


def feats(T, R, L, t0, t1, n=5):
    out = []
    per = len(KEY) * 3 + 3
    for seq in (R, L):
        ref = at(seq, T, t0)
        if ref is None:
            out += [0] * ((n - 1) * per); continue
        rr, wr, sr = norm(ref)
        for t in np.linspace(t0, t1, n)[1:]:
            b = at(seq, T, t)
            if b is None:
                out += [0] * per; continue
            rb, wb, sb = norm(b)
            out += list((rb - rr)[KEY].reshape(-1)) + list((wb - wr)[:2] / sr) + [(sb - sr) / sr]
    return out


def examples(files, half=200):
    """Candidate turns (hand-speed peaks) in paced drills, labeled with the called move or 'none'."""
    X, Y, G = [], [], []
    for gi, f in enumerate(files):
        d = json.load(open(f))
        if not d.get("cues"):
            continue
        T, R, L = hands(d); P = peaks(T, speed_series(T, R, L))
        used = {}
        for c in d["cues"]:
            hit = [i for i, (t, v) in enumerate(P) if c["t"] + 80 <= t <= c["t"] + 900 and i not in used]
            if hit:
                used[hit[0]] = c["move"]
        for i, (t, v) in enumerate(P):
            if t < d["cues"][0]["t"] - 300 or t > d["cues"][-1]["t"] + 1200:
                continue
            X.append(feats(T, R, L, t - half, t + half)); Y.append(used.get(i, "none")); G.append(gi)
    return np.array(X), np.array(Y), np.array(G)
