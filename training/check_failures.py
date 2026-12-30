"""Do simulated plays fail as often as real ones? Pool from 2022 to 2025, checked on 2026."""

import sys

import numpy as np

sys.path.insert(0, "training")
from sim import Pool, data, pool  # noqa: E402

NAMES = ["catch", "incomplete", "interception", "sack", "scramble", "run", "fumble lost"]
CALLS = ["Inside run", "Outside run", "Screen", "Play-action pass", "Dropback pass"]
plays = pool(data()[0])
similar = Pool(plays[plays.season < 2026])
test = plays[plays.season == 2026]
print(len(test), "plays in 2026; sampled 6000")
test = test.sample(6000, random_state=2)
said = np.zeros((len(test), 7))
for i, r in enumerate(test.itertuples()):
    results = similar.near(r.ai, r.down, r.ydstogo, r.yardline_100)[:, 3]
    said[i] = np.bincount(results, minlength=7) / len(results)
real = np.eye(7)[test.r.values.astype(int)]
for call, name in enumerate(CALLS):
    m = (test.ai == call).values
    row = [
        f"{n} {100 * real[m, k].mean():.1f}/{100 * said[m, k].mean():.1f}"
        for k, n in enumerate(NAMES)
        if said[m, k].mean() > 0.001
    ]
    print(name, m.sum(), "real/simulated %:", ", ".join(row))
