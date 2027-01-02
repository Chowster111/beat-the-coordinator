"""Builds players.js: one football player (body from the CC0 MakeHuman base mesh, kit made here) and motion clips from CMU motion capture."""

import json, base64, numpy as np, fast_simplification as fs, sys
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R
import clips

MH = "data/graphics/mh/"
BV = "data/graphics/bvh/"
V = []
F = []
g = ""
for l in open(MH + "base.obj"):
    w = l.split()
    if not w:
        continue
    if w[0] == "v":
        V.append([float(x) for x in w[1:4]])
    elif w[0] == "g":
        g = w[1]
    elif w[0] == "f" and g == "body":
        q = [int(x.split("/")[0]) - 1 for x in w[1:]]
        F += [[q[0], q[i], q[i + 1]] for i in range(1, len(q) - 1)]
V = np.array(V)
F = np.array(F)


def tgt(n, k):
    for l in open(MH + n + ".target"):
        w = l.split()
        if len(w) == 4 and w[0][0] != "#":
            V[int(w[0])] += k * np.array(w[1:], float)


tgt("caucasian-male-young", 0.5)
tgt("african-male-young", 0.5)
tgt("universal-male-young-maxmuscle-averageweight", 0.9)
tgt("universal-male-young-maxmuscle-maxweight", 0.15)
r = json.load(open(MH + "default.mhskel"))
used = np.unique(F)
lo = V[used, 1].min()
S = 1.88 / (V[used, 1].max() - lo)
V = (V - [0, lo, 0]) * S
J = lambda b, e="head": V[r["joints"][r["bones"][b][e]]].mean(0)
B = [
    ("hips", None, "root", "Hips"),
    ("spine", "hips", "spine04", "LowerBack"),
    ("chest", "spine", "spine02", "Spine1"),
    ("neck", "chest", "neck01", "Neck1"),
    ("head", "neck", "head", "Head"),
]
for s, c in (("L", "Left"), ("R", "Right")):
    B += [
        ("clav" + s, "chest", "clavicle." + s, c + "Shoulder"),
        ("uarm" + s, "clav" + s, "upperarm01." + s, c + "Arm"),
        ("farm" + s, "uarm" + s, "lowerarm01." + s, c + "ForeArm"),
        ("hand" + s, "farm" + s, "wrist." + s, c + "Hand"),
        ("thigh" + s, "hips", "upperleg01." + s, c + "UpLeg"),
        ("shin" + s, "thigh" + s, "lowerleg01." + s, c + "Leg"),
        ("foot" + s, "shin" + s, "foot." + s, c + "Foot"),
    ]
N = [b[0] for b in B]
ix = {n: i for i, n in enumerate(N)}
H = np.array([J(b[2]) for b in B])
par = [ix[b[1]] if b[1] else -1 for b in B]
own = {b[2]: i for i, b in enumerate(B)}
own.update({"spine03": ix["spine"], "spine05": ix["spine"]})


def to(b):
    while b not in own:
        b = r["bones"][b]["parent"]
        if b is None:
            return 0
    return own[b]


W = np.zeros((len(V), len(B)))
for b, l in json.load(open(MH + "default_weights.mhw"))["weights"].items():
    for i, w in l:
        W[i, to(b)] += w
W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
# one compact mesh, weights carried over from the nearest original points
m = np.unique(F)
k = -np.ones(len(V), int)
k[m] = range(len(m))
v0 = V[m]
f0 = k[F]
w0 = W[m]
v, f = fs.simplify(v0.astype(np.float32), f0.astype(np.int32), target_count=9000)
v = v.astype(float)
d, i = cKDTree(v0).query(v, k=3)
u = 1 / (d + 1e-5)
w = (w0[i] * u[..., None]).sum(1) / u.sum(1)[:, None]


def nor(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    o = np.zeros_like(v)
    for a in range(3):
        np.add.at(o, f[:, a], n)
    return o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-12)


E = np.unique(np.sort(np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1), axis=0)


def smooth(p, n, mask=None, t=0.5):
    p = p.copy()
    for _ in range(n):
        s = np.zeros_like(p)
        c = np.zeros(len(p))
        np.add.at(s, E[:, 0], p[E[:, 1]])
        np.add.at(s, E[:, 1], p[E[:, 0]])
        np.add.at(c, E[:, 0], 1)
        np.add.at(c, E[:, 1], 1)
        q = p + t * (s / np.maximum(c, 1)[:, None] - p)
        p = np.where(mask[:, None], q, p) if mask is not None else q
    return p


n0 = nor(v, f)


def along(a, b):
    A, B_ = H[ix[a]], H[ix[b]]
    x = B_ - A
    return (v - A) @ x / (x @ x)


arm = np.zeros(len(v))
fore = np.zeros(len(v)) - 1
shin = np.zeros(len(v)) - 9
for s in "LR":
    wa = w[:, [ix[z + s] for z in ("uarm", "farm", "hand")]].sum(1)
    side = (v[:, 0] > 0) == (s == "L")
    t = along("uarm" + s, "farm" + s)
    arm = np.where(side, np.where(wa > 0.5, t, np.minimum(t, 0.1)), arm)
    t = along("farm" + s, "hand" + s)
    fore = np.where(side & (wa > 0.5), t, fore)
    wl = w[:, [ix[z + s] for z in ("thigh", "shin", "foot")]].sum(1)
    t = along("shin" + s, "foot" + s)
    shin = np.where(side & (wl > 0.4), t, shin)
shin = np.where(shin < -5, -(v[:, 1] - H[ix["shinL"], 1]), shin)
Y = v[:, 1]
nk = Y - H[ix["neck"], 1] - 0.012 + (v[:, 2] - H[ix["neck"], 2]) * 0.35
waist = H[ix["hips"], 1] + 0.045
armw = w[:, [ix[z + s] for s in "LR" for z in ("uarm", "farm", "hand")]].sum(1)
YB = np.where(armw > 0.5, 9, Y)  # waist cut ignores hands hanging low
legs = w[:, [ix[z + s] for s in "LR" for z in ("thigh", "shin", "foot")]].sum(1)


def clip(M, key, lo=None, hi=None):
    for val, sg in ((lo, 1), (hi, -1)):
        if val is None:
            continue
        p, at, f = M
        q = (at[key] - val) * sg
        new = []
        cache = {}
        P = list(p)
        A = {k: list(a) for k, a in at.items()}

        def mid(a, b):
            e = (min(a, b), max(a, b))
            if e not in cache:
                t = q[a] / (q[a] - q[b])
                P.append(p[a] + (p[b] - p[a]) * t)
                for k in A:
                    A[k].append(at[k][a] + (at[k][b] - at[k][a]) * t)
                cache[e] = len(P) - 1
            return cache[e]

        for t in f:
            s = q[t] >= 0
            c = s.sum()
            if c == 3:
                new.append(t)
            elif c:
                o = int(np.argmax(s if c == 1 else ~s))
                a, b, d = t[o], t[(o + 1) % 3], t[(o + 2) % 3]
                if c == 1:
                    new.append([a, mid(a, b), mid(a, d)])
                else:
                    x, y = mid(a, b), mid(a, d)
                    new += [[x, b, d], [x, d, y]]
        f = np.array(new)
        u = np.unique(f)
        k = -np.ones(len(P), int)
        k[u] = range(len(u))
        M = (np.array(P)[u], {a: np.array(z)[u] for a, z in A.items()}, k[f])
    return M


AT = dict(w=w, arm=arm, fore=fore, shin=shin, nk=nk, YB=YB, Y=Y)
T = lambda p: (p, AT, f)
bump = lambda c, rad: np.exp(-((v - c) ** 2).sum(1) / (2 * rad * rad))
# jersey: cloth over shoulder pads
j = smooth(v, 6, None, 0.5)
nj = nor(j, f)
pad = sum(
    bump(H[ix["uarm" + s]] + [(0.012 if s == "L" else -0.012), 0.045, 0], 0.075) for s in "LR"
) + 0.55 * sum(
    bump(H[ix["clav" + s]] + [(0.06 if s == "L" else -0.06), 0.05, dz], 0.07)
    for s in "LR"
    for dz in (-0.05, 0.06)
)
pad = np.minimum(pad, 1.15)
off = (
    0.016
    + 0.012 * np.exp(-(((Y - waist) / 0.05) ** 2)) * (armw < 0.5)
    + 0.045 * pad
    + 0.018 * np.exp(-(((Y - H[ix["chest"], 1] - 0.12) / 0.12) ** 2)) * (armw < 0.5)
    + 0.014 * np.clip(arm / 0.5, 0, 1) * (armw > 0.5)
)
wr = np.sin(v[:, 1] * 95 + np.sin(v[:, 0] * 31) * 1.7 + v[:, 2] * 23) * 0.0022 * (armw < 0.5)
j = j + nj * (off + wr)[:, None]
j[:, 1] += 0.02 * pad
j = clip(clip(clip(T(j), "nk", hi=0.0), "arm", hi=0.62), "YB", lo=waist - 0.02)
p = smooth(v, 6)
p = (
    p
    + nor(p, f)
    * np.where(armw < 0.5, np.clip((waist + 0.0 - Y) / 0.07, 0, 1), 1)[:, None]
    * (
        0.010
        + 0.007
        * (
            bump(H[ix["thighL"]] + [0.02, -0.2, 0.09], 0.07)
            + bump(H[ix["thighR"]] + [-0.02, -0.2, 0.09], 0.07)
        )
        + 0.009
        * (
            bump(H[ix["shinL"]] + [0, 0.01, 0.05], 0.05)
            + bump(H[ix["shinR"]] + [0, 0.01, 0.05], 0.05)
        )
    )[:, None]
)
p = clip(clip(T(p), "YB", hi=waist + 0.012), "shin", hi=0.12)
so = v + n0 * 0.004
so = clip(clip(T(so), "shin", lo=0.09), "shin", hi=0.93)
feet = w[:, [ix["footL"], ix["footR"]]].sum(1) > 0.25
sh = smooth(v, 14, feet, 0.6)
sh = sh + nor(sh, f) * 0.011
sh[:, 1] = np.where(sh[:, 1] < 0.028, sh[:, 1] * 0.3 + 0.004, sh[:, 1])
sh = clip(clip(T(sh), "shin", lo=0.9), "Y", hi=0.125)
sk1 = clip(clip(T(v), "arm", lo=0.5), "fore", hi=0.93)
sk2 = clip(T(v), "nk", lo=-0.03)
gl = clip(T(v + n0 * 0.0035), "fore", lo=0.9)
# head sits at its bone
hv = v[w[:, ix["head"]] > 0.6]
c = np.array([0, hv[:, 1].max() - 0.118, (hv[:, 2].max() + hv[:, 2].min()) / 2 - 0.004])
rad = np.array([0.122, 0.146, 0.146])


def sph(az, el, k=1):
    return c + rad * k * np.stack(
        [np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], -1
    )


def smst(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


az = np.linspace(-np.pi, np.pi, 57)
a_ = np.abs(az)
low = np.radians(24 - 86 * smst(0.80, 1.12, a_) + 16 * smst(1.7, 2.7, a_))
rows = 12
P = np.stack([sph(az, low + (np.pi / 2 - low) * t) for t in np.linspace(0, 1, rows)], 0)
jaw = np.exp(-(((a_ - 1.25) / 0.28) ** 2))
P[0] += np.stack([np.sign(az) * 0, 0 * az, 0.03 * jaw], -1)
P[1] += np.stack([0 * az, 0 * az, 0.018 * jaw], -1)
P[..., 1] = np.where(P[..., 1] > c[1] + 0.02, P[..., 1] * 1, P[..., 1])
q = len(az)
he = P.reshape(-1, 3)
hf = []
for a in range(rows - 1):
    for b in range(q - 1):
        o = a * q + b
        hf += [[o, o + 1, o + q], [o + 1, o + q + 1, o + q]]
hf = np.array(hf)
lip = P[0] * 1.0
inn = c + (lip - c) * 0.86
o = len(he)
he = np.r_[he, lip, inn]
hf = np.r_[
    hf,
    [[o + b, o + q + b, o + b + 1] for b in range(q - 1)],
    [[o + b + 1, o + q + b, o + q + b + 1] for b in range(q - 1)],
]


def tube(pts, rr=0.0052, s=6):
    pts = np.array(pts)
    t = np.gradient(pts, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    o = pts - c
    o -= (o * t).sum(1)[:, None] * t
    o /= np.linalg.norm(o, axis=1)[:, None]
    b = np.cross(t, o)
    a = np.linspace(0, 2 * np.pi, s, endpoint=False)
    vv = (
        pts[:, None]
        + rr * (np.cos(a)[None, :, None] * o[:, None] + np.sin(a)[None, :, None] * b[:, None])
    ).reshape(-1, 3)
    ff = []
    for i in range(len(pts) - 1):
        for k in range(s):
            x, y = i * s + k, i * s + (k + 1) % s
            ff += [[x, y, x + s], [y, y + s, x + s]]
    return vv, np.array(ff)


bars = []
for el, e2, am in ((-9, -2, 1.03), (-27, -24, 1.02), (-43, -44, 1.0), (-55, -52, 0.86)):
    a = np.linspace(-am, am, 17)
    k = 1.19 - 0.17 * (np.abs(a) / am) ** 4
    bars.append(
        tube(
            sph(a, np.radians(el + (e2 - el) * (np.abs(a) / am) ** 2), 1) * 0
            + np.array(
                [
                    c + (sph(x, np.radians(el + (e2 - el) * (abs(x) / am) ** 2)) - c) * kk
                    for x, kk in zip(a, k)
                ]
            )
        )
    )
for x in (-0.36, 0.36):
    bars.append(
        tube(
            [
                c + (sph(x * (1 + 0.0 * e), np.radians(e)) - c) * 1.185
                for e in np.linspace(-9, -55, 8)
            ]
        )
    )
for s in (-1, 1):
    bars.append(
        tube(
            [
                c + (sph(s * (1.02 - 0.16 * t), np.radians(-2 - 50 * t)) - c) * (1.03)
                for t in np.linspace(0, 1, 7)
            ]
        )
    )
mo = 0
mv = []
mf = []
for a, b in bars:
    mv.append(a)
    mf.append(b + mo)
    mo += len(a)
mv = np.concatenate(mv)
mf = np.concatenate(mf)
hw = lambda n: np.tile(np.eye(len(B))[ix["head"]], (n, 1))
# texture atlas: front and back of the jersey on top, pants outside/inside below, plain swatches along the bottom
out = dict(p=[], n=[], uv=[], w=[])
idx = []
groups = []
base = 0
X0, X1, Y0, Y1 = -0.5, 0.5, 0.86, 1.66


def add(p, wt, f, uvf, n=None):
    """uvf(points, face normals) -> uv per corner; corners that disagree get their own point"""
    global base
    n = nor(p, f) if n is None else n
    fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    side, uv = uvf(p, fn, p[f].mean(1))
    key = {}
    for t, s in zip(f, side):
        for a in t:
            if (a, s) not in key:
                key[a, s] = base + len(key)
                out["p"].append(p[a])
                out["n"].append(n[a])
                out["w"].append(wt[a])
                out["uv"].append(uv(s, p[a]))
            idx.append(key[a, s])
    base += len(key)


def uvj(p, fn, cen):
    return (fn[:, 2] < 0).astype(int), lambda s, q: (
        (((q[0] - X0) / (X1 - X0) if s == 0 else 1 - (q[0] - X0) / (X1 - X0)) * 0.5 + 0.5 * s),
        1 - (Y1 - q[1]) / (Y1 - Y0) * 0.5,
    )


PY0, PY1, PZ = 0.38, 1.12, 0.24


def uvp(p, fn, cen):
    inner = (fn[:, 0] * np.sign(cen[:, 0]) < -0.15).astype(int)
    return inner, lambda s, q: (
        np.clip((q[2] + PZ) / (2 * PZ), 0.01, 0.99) * 0.25 + 0.25 * s,
        0.5 - (PY1 - q[1]) / (PY1 - PY0) * 0.375,
    )


sw = lambda k: (lambda p, fn, cen: (np.zeros(len(fn), int), lambda s, q: ((k + 0.5) / 8, 0.0625)))
add(j[0], j[1]["w"], j[2], uvj)
add(p[0], p[1]["w"], p[2], uvp)
add(so[0], so[1]["w"], so[2], sw(0))
add(sh[0], sh[1]["w"], sh[2], sw(1))
add(sk1[0], sk1[1]["w"], sk1[2], sw(2))
add(sk2[0], sk2[1]["w"], sk2[2], sw(2))
add(gl[0], gl[1]["w"], gl[2], sw(3))
add(mv, hw(len(mv)), mf, sw(4))
n1 = len(idx)
hn = nor(he[:o], hf[: (rows - 1) * (q - 1) * 2])
hn = np.r_[hn, hn[:q], -hn[:q]]
for a in range(rows):
    m_ = hn[a * q] + hn[a * q + q - 1]
    m_ /= np.linalg.norm(m_)
    hn[a * q] = hn[a * q + q - 1] = m_
add(
    he,
    hw(len(he)),
    hf,
    lambda p, fn, cen: (
        np.zeros(len(fn), int),
        lambda s, q: ((q[0] + 0.16) / 0.32, (q[1] - c[1] + 0.16) / 0.32),
    ),
    hn,
)
p_ = np.array(out["p"])
n_ = np.array(out["n"])
u_ = np.array(out["uv"])
w_ = np.array(out["w"])
top = np.argsort(-w_, 1)[:, :4]
ww = np.take_along_axis(w_, top, 1)
ww /= ww.sum(1, keepdims=True)
# motion: point each of our bones where the performer's bone points
kid = {"spine": "chest", "chest": "neck", "neck": "head"}
kid.update(
    {
        a + s: b + s
        for s in "LR"
        for a, b in (
            ("clav", "uarm"),
            ("uarm", "farm"),
            ("farm", "hand"),
            ("thigh", "shin"),
            ("shin", "foot"),
        )
    }
)


def retarget(fn, a, b, loop=False, step=4, flat=False):
    I, JJ, WW, PP = clips.load(BV + fn + ".bvh")
    fr = np.arange(a, b + 1, step)
    nf = len(fr)
    G = [None] * len(B)
    src = np.zeros((len(JJ), 3))

    def rest(n):
        o = JJ[I[n]]["o"]
        return o

    ch = {
        "LeftUpLeg": "LeftLeg",
        "LeftLeg": "LeftFoot",
        "LeftFoot": "LeftToeBase",
        "LeftShoulder": "LeftArm",
        "LeftArm": "LeftForeArm",
        "LeftForeArm": "LeftHand",
        "LeftHand": "LeftHandIndex1",
    }
    ch.update({k.replace("Left", "Right"): x.replace("Left", "Right") for k, x in ch.items()})
    hp = PP[fr][:, 0]
    fwd = hp[-1] - hp[0] if not flat else None
    x = WW[I["Hips"]][fr].apply([0, 0, 1])
    yaw = np.arctan2(x[:, 0], x[:, 2])
    y0 = np.unwrap(yaw)
    y0 = np.arctan2(fwd[0], fwd[2]) if not flat else y0[int(nf * 0.55)]
    U = R.from_euler("y", -y0)
    for i, (nm, _, mb, s) in enumerate(B):
        w_s = U * WW[I[s]][fr]
        if s in ch and nm[:-1] != "hand":
            t = (H[ix[kid[nm]]] - H[i]) if nm in kid else J("toe1-1." + nm[-1], "tail") - H[i]
            d = rest(ch[s])
            if nm[:-1] == "foot":
                d = d.copy()
            q_ = R.align_vectors([d / np.linalg.norm(d)], [t / np.linalg.norm(t)])[0]
            G[i] = w_s * q_
        elif nm[:-1] == "hand":
            G[i] = G[par[i]]
        else:
            G[i] = w_s
    L = np.stack(
        [(G[i] if par[i] < 0 else G[par[i]].inv() * G[i]).as_quat() for i in range(len(B))], 1
    )
    leg = np.linalg.norm(PP[0][I["LeftLeg"]] - PP[0][I["LeftUpLeg"]]) + np.linalg.norm(
        PP[0][I["LeftFoot"]] - PP[0][I["LeftLeg"]]
    )
    k = (
        np.linalg.norm(H[ix["shinL"]] - H[ix["thighL"]])
        + np.linalg.norm(H[ix["footL"]] - H[ix["shinL"]])
    ) / leg
    # hip height so the lower foot touches the ground, following the performer's own rise and fall
    hy = PP[fr][:, 0, 1] * k

    def feet(i):
        X = [None] * len(B)
        X[0] = np.zeros(3)
        for z in range(1, len(B)):
            X[z] = X[par[z]] + G[par[z]][i].apply(H[z] - H[par[z]])
        return min(X[ix["footL"]][1], X[ix["footR"]][1])

    low = np.array([feet(i) for i in range(nf)])
    y = -low + H[ix["footL"], 1]
    y = np.minimum(hy - np.median(hy + low) + H[ix["footL"], 1], y + 0.12) if not flat else y
    if loop:
        z = np.arange(nf) / (nf - 1)
        for i in range(len(B)):
            e = R.from_quat(L[-1, i]).inv() * R.from_quat(L[0, i])
            L[:, i] = (
                R.from_quat(L[:, i]) * R.from_rotvec(e.as_rotvec()[None] * z[:, None])
            ).as_quat()
        y = y + (y[0] - y[-1]) * z
    for i in range(1, nf):
        L[i] *= np.where((L[i] * L[i - 1]).sum(1, keepdims=True) < 0, -1, 1)
    return dict(
        n=nf,
        dt=round(step / 120, 4),
        stride=round(float(np.linalg.norm(fwd[[0, 2]]) * k), 2) if not flat else 0,
        q=np.round(L * 32767).astype(np.int16),
        y=np.round(y, 3).tolist(),
    )


C = dict(
    run=retarget("09_01", 12, 100, True),
    throw=retarget("34_01", 64, 220, False, 4, True),
    catch=retarget("33_01", 168, 268, False, 4, True),
)
b6 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
arm_uv = [
    [
        float(H[ix["uarm" + s]][0]),
        float(H[ix["uarm" + s]][1]),
        float(H[ix["farm" + s]][0]),
        float(H[ix["farm" + s]][1]),
    ]
    for s in "LR"
]
o = dict(
    bones=N,
    parent=par,
    head=np.round(H, 4).tolist(),
    nv=len(p_),
    split=n1,
    ni=len(idx),
    pos=b6(np.round(p_ * 16000).astype(np.int16)),
    nor=b6(np.round(n_ * 127).astype(np.int8)),
    uv=b6(np.round(np.clip(u_, 0, 1) * 65535).astype(np.uint16)),
    si=b6(top.astype(np.uint8)),
    sw=b6(np.round(ww * 255).astype(np.uint8)),
    idx=b6(np.array(idx, np.uint16)),
    arm=arm_uv,
    clips={k: dict(x, q=b6(x["q"])) for k, x in C.items()},
)
open("players.js", "w").write("window.PLAYER=" + json.dumps(o, separators=(",", ":")) + ";\n")
print(
    "points",
    len(p_),
    "triangles",
    len(idx) // 3,
    "kb",
    len(json.dumps(o)) // 1000,
    {k: (x["n"], x["stride"], min(x["y"]), max(x["y"])) for k, x in C.items()},
    dict(zip(N, H.round(2).tolist())),
)
