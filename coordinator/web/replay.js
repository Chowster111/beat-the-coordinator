{
  const $ = (i) => document.getElementById(i),
    E = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => "&#" + c.charCodeAt() + ";");
  let G,
    i = 0,
    T = null,
    shown = false;
  const pass = (a) => a > 1 && a < 5,
    ord = ["", "1st", "2nd", "3rd", "4th"],
    sg = (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(2);
  const bar = (v) => {
    const w = Math.min(50, (Math.abs(v) / 1) * 50);
    return `<span class="z"><i style="width:${w}%;left:${v < 0 ? 50 - w : 50}%"></i></span>`;
  };
  const draw = () => {
    const p = G.plays[i],
      own = p.y > 50,
      spot = p.y == 50 ? "midfield" : (own ? p.o : p.d) + " " + (own ? 100 - p.y : p.y);
    $("sc").textContent =
      `${p.o} ${p.s[0]}, ${p.d} ${p.s[1]}. ${p.q > 4 ? "Overtime" : "Quarter " + p.q}, ${p.t}`;
    const past = G.plays.slice(0, i + (shown ? 1 : 0)),
      sc = past.filter((x) => x.a < 5);
    $("tally").textContent = past.length
      ? `Exact call right ${past.filter((x) => x.a == x.pr).length} of ${past.length}. Run or pass right ${sc.filter((x) => pass(x.a) == pass(x.pr)).length} of ${sc.length}`
      : "New York at Detroit, December 28, 2026, replayed snap by snap";
    $("sit").textContent = `${ord[p.dn]} and ${p.yd >= p.y ? "goal" : p.yd} at ${spot}`;
    $("ctx").textContent =
      `${p.o} has the ball, ${G.P[p.o].qb} at quarterback. Snap ${i + 1} of ${G.plays.length}.`;
    $("pc").textContent = G.calls[p.pr];
    $("pp").textContent =
      `${Math.round(p.p[p.pr])}% likely. ${p.dn < 4 ? Math.round(((p.p[2] + p.p[3] + p.p[4]) / Math.max(1, p.p[0] + p.p[1] + p.p[2] + p.p[3] + p.p[4])) * 100) + "% pass overall" : ""}`;
    $("oc").textContent = G.calls[p.op];
    $("op").textContent =
      `${sg(p.v[p.op])} expected points${p.op == p.pr ? ", same as the prediction" : ", against " + sg(p.v[p.pr]) + " for the predicted call"}`;
    $("sheet").innerHTML =
      '<div class="row"><span>Call</span><span>Chance they call it</span><span>Expected points added</span></div>' +
      G.calls
        .map((c, j) =>
          p.p[j] < 1 && !p.k[j]
            ? ""
            : `<div class="row ${j == p.pr ? "P" : ""} ${j == p.op ? "O" : ""}"><b>${c}</b><span class="m a"><i style="width:${p.p[j]}%"></i>${Math.round(p.p[j])}%</span><span class="m o">${p.k[j] ? bar(p.v[j]) + sg(p.v[j]) : '<span class="off">Too rare here to rate</span>'}</span></div>`,
        )
        .join("");
    $("warn").textContent = p.late
      ? "Under five minutes left: expected points ignore the clock and score, so the optimal call is less reliable here."
      : "";
    sim(p);
    $("res").innerHTML = shown
      ? `<b>They called: ${E(G.calls[p.a])}.</b> ${p.a == p.pr ? "The prediction was right." : pass(p.a) == pass(p.pr) && p.a < 5 && p.pr < 5 ? "Right on run or pass, wrong on the type." : "The prediction missed."} Worth ${sg(p.e)} points.<br><span class="s">${E(p.x)}</span>`
      : '<span class="s">Waiting for the snap. Press Next snap to see what they called.</span>';
    $("next").textContent = shown ? "Next situation" : "Next snap";
    $("pos").value = i;
    const t = G.P[p.o],
      cnt = (n) => past.filter((x) => x.o == p.o && x.w == n);
    $("ph").textContent = p.o + " players";
    const tb = (r, h, l, f) =>
      `<tr><th>Player</th><th>${h}</th><th>${l}</th><th>Points</th><th>Tonight</th></tr>` +
      r
        .map(
          (q) =>
            `<tr><td>${E(q[0])}</td><td>${q[1] == null ? "Out" : q[1] + "%"}</td><td>${q[3]}%</td><td>${sg(q[2])}</td><td>${cnt(q[0]).filter(f).length}</td></tr>`,
        )
        .join("");
    $("rec").innerHTML = tb(t.rec, "Target share", "Caught", (x) => pass(x.a));
    $("run").innerHTML = tb(t.run, "Carry share", "Success", (x) => x.a < 2);
    const N = {
        ol: "offensive line",
        rec: "receiver",
        rb: "running back",
        dl: "defensive line",
        lb: "linebacker",
        db: "defensive back",
        qb: "quarterback",
      },
      O = (q) => q.map((x) => `${x[0]} (${N[x[1]]})`).join(", ") || "none";
    $("out").textContent =
      `${p.o} offense: ${O(t.out.filter((x) => ["ol", "rec", "rb", "qb"].includes(x[1])))}. ${p.d} defense: ${O(G.P[p.d].out.filter((x) => ["dl", "lb", "db"].includes(x[1])))}.`;
  };
  let sk = "",
    sc = 0;
  const bad = (v) => {
    const n = ["incomplete", "sacked", "intercepted", "fumbled away"];
    return v && v.b
      ? "What goes wrong: " +
          v.b
            .map((x, i) => (x ? `${x}% ${n[i]}` : ""))
            .filter(Boolean)
            .join(", ") +
          "."
      : "";
  };
  const simst = (p) => {
    const v = p.sim[sc];
    document
      .querySelectorAll("#opts button")
      .forEach((b) => b.setAttribute("aria-pressed", b.dataset.c == sc));
    $("bad").textContent = bad(v);
    $("sims").innerHTML = [
      [v.m, "yards on average"],
      [v.f + "%", "reach a first down or score"],
      [v.t + "%", "score a touchdown"],
      [v.x + "%", "turn it over"],
    ]
      .map((x) => `<div><b>${x[0]}</b>${x[1]}</div>`)
      .join("");
  };
  let man = true;
  const GD = {},
    el = (t) => [...G.L[t].wr, ...G.L[t].te, ...G.L[t].rb],
    dfs = (t) => [...G.L[t].cb, ...G.L[t].s, ...G.L[t].lb],
    f3 = (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(2);
  const gfor = (p) =>
    GD[p.o] ||
    (GD[p.o] = Object.fromEntries(
      el(p.o).map((z, i) => [z[0], [...G.L[p.d].cb, ...G.L[p.d].lb][i]?.[0]]),
    ));
  const cover = (p) => {
    const g = gfor(p),
      D = dfs(p.d),
      r = el(p.o).map((z) => {
        const d = D.find((x) => x[0] == g[z[0]]),
          e = man ? (d ? d[4].e : 0) : z[4].e;
        return { z, d, e, t: z[4].b + e };
      }),
      b = r.slice().sort((a, c) => c.t - a.t)[0];
    $("best").textContent = "Best target: " + b.z[0] + (man && b.d ? " on " + b.d[0] : "");
    document
      .querySelectorAll("#cov button")
      .forEach((x) => x.setAttribute("aria-pressed", (x.dataset.m == "1") == man));
    $("gt").innerHTML =
      `<tr><th>Receiver</th><th>${man ? "Guarded by" : "Nearest defender"}</th><th>Yards allowed per target</th><th>Edge</th><th>Expected points per target</th></tr>` +
      r
        .map(
          (q, i) =>
            `<tr><td>${E(q.z[0])}</td><td><select id="g${i}" data-r="${E(q.z[0])}" aria-label="Defender on ${E(q.z[0])}">${D.map((x) => `<option${q.d == x ? " selected" : ""}>${E(x[0])}</option>`).join("")}</select></td><td>${q.d && q.d[4].a != null ? q.d[4].a + " (" + q.d[4].n + " targets)" : "Too few"}</td><td>${f3(q.e)}</td><td><b>${f3(q.t)}</b></td></tr>`,
        )
        .join("");
  };
  $("cov").onclick = (e) => {
    const b = e.target.closest("button");
    if (b) {
      man = b.dataset.m == "1";
      cover(G.plays[i]);
      form(G.plays[i]);
    }
  };
  $("gt").onchange = (e) => {
    const p = G.plays[i],
      g = gfor(p),
      r = e.target.dataset.r,
      v = e.target.value,
      o = Object.keys(g).find((k) => g[k] == v);
    if (o) g[o] = g[r];
    g[r] = v;
    cover(p);
    form(p);
  };
  const form = (p) => {
    Field.setup(G.L, p.o, p.d, { y: p.y, yd: p.yd, guard: gfor(p), man, home: "DET" });
    $("simt").textContent = "";
  };
  const sim = (p) => {
    const k = i + "";
    if (k == sk) return;
    sk = k;
    const c = Object.keys(p.sim);
    sc = p.sim[p.op] ? p.op : p.sim[p.pr] ? p.pr : c[0];
    $("opts").innerHTML = c.map((x) => `<button data-c="${x}">${G.calls[x]}</button>`).join("");
    simst(p);
    cover(p);
    form(p);
  };
  $("opts").onclick = (e) => {
    const b = e.target.closest("button");
    if (b) {
      sc = b.dataset.c;
      simst(G.plays[i]);
      form(G.plays[i]);
    }
  };
  $("cams").onclick = (e) => {
    const b = e.target.closest("button");
    if (b) {
      document
        .querySelectorAll("#cams button")
        .forEach((x) => x.setAttribute("aria-pressed", x == b));
      Field.view(b.dataset.v);
    }
  };
  $("go").onclick = () => {
    const p = G.plays[i],
      a = p.sim[sc].s,
      n = a.length / 4,
      k = Math.floor(Math.random() * n) * 4,
      h = {};
    G.P[p.o].rec.forEach((r) => (h[r[0].replace(/^[^.]*\./, "")] = r[1] || 0));
    form(p);
    Field.run(+sc, a.slice(k, k + 4), h, G.routes, (t) => ($("simt").textContent = t + "."));
  };
  const stop = () => {
    clearInterval(T);
    T = null;
    $("play").textContent = "Play";
  };
  const fwd = () => {
    if (!shown) shown = true;
    else if (i < G.plays.length - 1) {
      i++;
      shown = false;
    } else stop();
    draw();
  };
  $("next").onclick = () => {
    stop();
    fwd();
  };
  $("prev").onclick = () => {
    stop();
    if (shown) shown = false;
    else if (i) {
      i--;
      shown = true;
    }
    draw();
  };
  $("pos").oninput = (e) => {
    stop();
    i = +e.target.value;
    shown = false;
    draw();
  };
  $("play").onclick = () => {
    if (T) return stop();
    $("play").textContent = "Pause";
    fwd();
    T = setInterval(fwd, 2600);
  };
  Field.mount($("fld"));
  fetch("game.json")
    .then((r) => r.json())
    .then((d) => {
      G = d;
      $("pos").max = d.plays.length - 1;
      i = 8;
      shown = true;
      draw();
    })
    .catch(
      () => ($("sc").textContent = "The game data did not load. Reload the page to try again."),
    );
}
