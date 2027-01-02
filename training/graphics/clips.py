"""Motion capture (CMU, free to use) resampled and analysed. Prints what is in each clip so takes can be cut."""

import numpy as np, re
from scipy.spatial.transform import Rotation as R


def load(f):
    L = open(f).read().split("\n")
    J = []
    st = []
    i = 0
    while not L[i].startswith("MOTION"):
        w = L[i].split()
        if w and w[0] in ("ROOT", "JOINT"):
            J.append(dict(n=w[1], p=st[-1] if st else -1, c=0))
            st.append(len(J) - 1)
        elif w and w[0] == "End":
            J.append(dict(n=J[st[-1]]["n"] + "_end", p=st[-1], c=0))
            st.append(len(J) - 1)
        elif w and w[0] == "OFFSET":
            J[st[-1]]["o"] = np.array(w[1:4], float)
        elif w and w[0] == "CHANNELS":
            J[st[-1]]["c"] = int(w[1])
        elif w and w[0] == "}":
            st.pop()
        i += 1
    n = int(L[i + 1].split()[-1])
    M = np.array([l.split() for l in L[i + 3 : i + 3 + n]], float)
    k = 0
    W = [None] * len(J)
    P = [None] * len(J)
    for a, j in enumerate(J):
        if j["c"] == 6:
            pos = M[:, :3]
            rot = R.from_euler("ZYX", M[:, 3:6], degrees=True)
            k = 6
        elif j["c"] == 3:
            rot = R.from_euler("ZYX", M[:, k : k + 3], degrees=True)
            k += 3
        else:
            rot = R.identity(n)
        if j["p"] < 0:
            W[a] = rot
            P[a] = pos
        else:
            W[a] = W[j["p"]] * rot
            P[a] = P[j["p"]] + W[j["p"]].apply(np.tile(j["o"], (n, 1)))
    return {j["n"]: a for a, j in enumerate(J)}, J, W, np.stack(P, 1)


if __name__ == "__main__":
    for f in ("09_01", "09_02", "16_55", "16_35", "33_01", "34_01"):
        ix, J, W, P = load(f"data/graphics/bvh/{f}.bvh")
        P = P * 0.0564
        hip = P[:, 0]
        v = np.linalg.norm(np.gradient(hip[:, [0, 2]], axis=0), axis=1) * 120
        hs = np.linalg.norm(np.gradient(P[:, ix["RightHand"]], axis=0), axis=1) * 120
        hl = np.linalg.norm(np.gradient(P[:, ix["LeftHand"]], axis=0), axis=1) * 120
        d = P[:, ix["RightFoot"], :] - P[:, ix["LeftFoot"], :]
        h = np.c_[hip[:, 0], hip[:, 2]]
        fw = np.gradient(h, axis=0)
        s = (d[:, [0, 2]] * fw).sum(1)
        z = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
        print(f, len(P), "m/s", np.percentile(v, [10, 50, 90]).round(1), "strides at", z[:12])
        print(
            "   right hand speed peaks",
            [
                (
                    int(k),
                    round(float(hs[k]), 1),
                    round(float(P[k, ix["RightHand"], 1] - hip[k, 1]), 2),
                )
                for k in range(5, len(hs) - 5)
                if hs[k] == hs[max(0, k - 60) : k + 60].max() and hs[k] > 5
            ],
            "left",
            [
                (int(k), round(float(hl[k]), 1))
                for k in range(5, len(hl) - 5)
                if hl[k] == hl[max(0, k - 60) : k + 60].max() and hl[k] > 5
            ][:12],
        )
        dd = np.linalg.norm(P[:, ix["RightHand"]] - P[:, ix["LeftHand"]], axis=1)
        print(
            "   hands close",
            [
                int(k)
                for k in range(30, len(dd) - 30)
                if dd[k] == dd[k - 30 : k + 30].min() and dd[k] < 0.3
            ][:20],
        )
