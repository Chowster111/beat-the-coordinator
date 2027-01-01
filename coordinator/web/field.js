// Draws 22 players and acts out one sampled real result. Outcomes are data; the movement is an illustration.
window.Field = (() => {
  let cv,
    cx,
    P = [],
    ball = {},
    S = null,
    raf = 0,
    O = { y: 50, yd: 10 };
  const W = 53.3,
    still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const last = (n) =>
      n
        .replace(/ (Jr\.?|Sr\.?|II|III|IV)$/, "")
        .split(" ")
        .slice(1)
        .join(" "),
    lerp = (a, b, t) => a + (b - a) * t,
    cl = (v, a, b) => Math.max(a, Math.min(b, v));
  const at = (path, t) => {
    if (t <= path[0][0]) return path[0].slice(1);
    for (let i = 1; i < path.length; i++)
      if (t <= path[i][0]) {
        const a = path[i - 1],
          b = path[i],
          k = (t - a[0]) / (b[0] - a[0] || 1);
        return [lerp(a[1], b[1], k), lerp(a[2], b[2], k)];
      }
    return path[path.length - 1].slice(1);
  };
  const setup = (L, off, def, o) => {
    O = o;
    P = [];
    const A = L[off],
      B = L[def],
      c = 26.6,
      add = (z, side, x, y, k) =>
        z && P.push({ n: z[0], j: z[1], s: side, x, y, k, d: z[4], path: [[0, x, y]] });
    // Order linemen by listed spot, then use snap share for guards and tackles
    const ol = A.ol.slice(),
      cen = ol.findIndex((z) => z[2] == "C");
    const C = cen < 0 ? ol.pop() : ol.splice(cen, 1)[0];
    [ol[0], ol[2], C, ol[3], ol[1]].forEach((z, i) => add(z, 1, -1, c - 3.4 + i * 1.7, "ol"));
    const gl = o.y < 4;
    add(A.qb[0], 1, gl ? -1.8 : -5, c, "qb");
    add(A.rb[0], 1, gl ? -6 : -5.4, c + 2.4, "rb");
    add(A.te[0], 1, -1, c + 5.4, "te");
    [
      [A.wr[0], -0.6, 8],
      [A.wr[1], -0.6, 45.3],
      [A.wr[2], -1.6, 14.5],
    ].forEach((q) => add(q[0], 1, q[1], q[2], "wr"));
    B.dl.forEach((z, i) => add(z, 0, 1, c - 4.6 + i * 3.1, "dl"));
    B.lb.forEach((z, i) => add(z, 0, Math.min(5, o.y + 4), c - 2.6 + i * 5.6, "lb"));
    [
      [B.cb[0], 6.5, 8],
      [B.cb[1], 6.5, 45],
      [B.cb[2], 5, 14],
    ].forEach((q) => add(q[0], 0, Math.min(q[1], o.y + 5), q[2], "cb"));
    B.s.forEach((z, i) => add(z, 0, Math.min(13, o.y + 7), 18 + i * 17, "s"));
    const gd = o.guard || {},
      spots = P.filter((p) => !p.s && /cb|lb|s$/.test(p.k)).map((p) => ({ x: p.x, y: p.y })),
      dd = P.filter((p) => !p.s && /cb|lb|s$/.test(p.k)),
      used = new Set();
    P.forEach((p) => {
      const d = dd.find((z) => z.n == gd[p.n]);
      if (p.s && d && !used.has(d)) {
        used.add(d);
        d.m = p;
        d.x = Math.min(p.k == "wr" ? (o.man ? 4.5 : 6.5) : 4.6, o.y + 5);
        d.y = p.k == "rb" ? p.y + 3 : p.y + (p.y > 26 ? -0.4 : 0.4);
      }
    });
    const free = spots
      .filter((q) => ![...used].some((d) => Math.hypot(d.x - q.x, d.y - q.y) < 2.5))
      .sort((a, b) => b.x - a.x);
    dd.filter((d) => !used.has(d))
      .sort((a, b) => (b.k == "s") - (a.k == "s"))
      .forEach((d, i) => {
        const q = free[i];
        if (q) {
          d.x = q.x;
          d.y = q.y;
        }
      });
    P.forEach((p) => (p.path = [[0, p.x, p.y]]));
    ball = { path: [[0, -0.4, c]] };
    S = null;
    names2 = [off, def];
    dirty = true;
    camP = null;
    draw(0);
  };
  // Predicted routes, drawn until the snap. rows: {player: {path: [[downfield, across]...], hot}}
  let plan = {};
  const draws = () => {
    if (!G3) return;
    if (G3.plan) {
      G3.remove(G3.plan);
      free(G3.plan);
      G3.plan = null;
    }
    const g = new THREE.Group();
    P.forEach((p) => {
      const r = p.s && plan[p.n];
      if (!r) return;
      const m = new THREE.MeshBasicMaterial({ color: r.hot ? "#ffe23d" : "#ffffff" }),
        q = r.path.map((v) => new THREE.Vector3(XX(v[1]), 0.12, Z(v[0]))),
        thick = r.hot ? 0.24 : 0.15;
      for (let i = 1; i < q.length; i++) {
        g.add(
          new THREE.Mesh(
            new THREE.TubeGeometry(new THREE.LineCurve3(q[i - 1], q[i]), 1, thick, 8),
            m,
          ),
        );
        const joint = new THREE.Mesh(new THREE.SphereGeometry(thick, 10, 8), m);
        joint.position.copy(q[i - 1]);
        g.add(joint);
      }
      const e = q[q.length - 1],
        dir = e.clone().sub(q[q.length - 2]).normalize(),
        tip = new THREE.Mesh(new THREE.ConeGeometry(thick * 3.2, thick * 7, 12), m);
      tip.position.copy(e).addScaledVector(dir, thick * 3);
      tip.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
      g.add(tip);
    });
    G3.add(g);
    G3.plan = g;
  };
  const plan2 = (t, X, Y) =>
    t <= 0 &&
    P.forEach((p) => {
      const r = p.s && plan[p.n];
      if (!r) return;
      cx.strokeStyle = r.hot ? "#ffe23d" : "#fff";
      cx.lineWidth = r.hot ? 5 : 3;
      cx.beginPath();
      r.path.forEach((v, i) => cx[i ? "lineTo" : "moveTo"](X(v[0]), Y(v[1])));
      cx.stroke();
    });
  const R = {
    0: ["SCREEN", "SHALLOW CROSS/DRAG", "QUICK OUT", "SLANT", "SWING", "HITCH/CURL", "TEXAS/ANGLE"],
    1: ["HITCH/CURL", "IN/DIG", "DEEP OUT", "SLANT", "QUICK OUT", "TEXAS/ANGLE"],
    2: ["GO", "POST", "CORNER", "DEEP OUT", "WHEEL"],
  };
  const pickW = (w) => {
    let r = Math.random() * w.reduce((a, b) => a + b, 0);
    for (let i = 0; i < w.length; i++) if ((r -= w[i]) <= 0) return i;
    return w.length - 1;
  };
  const route = (p, names, depth) => {
    const c = R[depth],
      w = c.map((r) => (p.d ? p.d.r[names.indexOf(r)] : 1) + 0.01);
    return c[pickW(w)];
  };
  const lane = (r, x0, y0, tx, ty) => {
    const m = (x0 + tx) / 2;
    return /GO|WHEEL/.test(r)
      ? [[m, lerp(y0, ty, 0.3)]]
      : /HITCH/.test(r)
        ? [[tx + 3, ty]]
        : /IN|OUT|DRAG|CROSS/.test(r)
          ? [[tx, y0]]
          : /POST|CORNER/.test(r)
            ? [[Math.max(tx - 8, 2), y0]]
            : /SLANT|ANGLE/.test(r)
              ? [[Math.min(2, tx), y0]]
              : [[m, lerp(y0, ty, 0.6)]];
  };
  // one play: call index, [gain, air, side, result], target shares by last name, route names
  const run = (call, s, share, names, done) => {
    cancelAnimationFrame(raf);
    P.forEach((p) => (p.path = [[0, p.x, p.y]]));
    let [g, air, side, r] = s;
    const isRun = r == 5 || (r == 6 && call < 2),
      c = 26.6,
      q = P.find((p) => p.k == "qb"),
      rb = P.find((p) => p.k == "rb"),
      D = P.filter((p) => !p.s),
      el = P.filter((p) => p.s && /wr|te|rb/.test(p.k));
    let txt = "",
      end = 0,
      who = null;
    const pa = call == 3,
      tq = isRun ? 0.6 : call == 2 ? 1.5 : pa ? 2.7 : 2.3;
    P.filter((p) => p.k == "ol").forEach((p, i) =>
      p.path.push(
        [0.6, p.x + (isRun ? 0.9 : -1), p.y],
        [3.4, p.x + (isRun ? 2.4 : -2.4), p.y + (isRun ? side * 2 : 0)],
      ),
    );
    if (isRun) {
      const wide = call == 1 ? (side || 1) * 9 : side * 2.2;
      q.path.push([0.6, -5.2, c + 0.8], [2.5, -7, c - side * 3]);
      const tx = g,
        ty = cl(c + wide + (Math.random() * 4 - 2), 3, 50),
        T = 1.5 + Math.max(g + 4, 2) / 6.8;
      rb.path = [
        [0, rb.x, rb.y],
        [0.6, -5, c + 1.2],
        [1.5, 0, c + wide * 0.7],
        [T, tx, ty],
      ];
      ball.path = [
        [0, -0.4, c],
        [0.2, q.x, c],
        [0.6, -5, c + 1.2],
        [1.5, 0, c + wide * 0.7],
        [T, tx, ty],
      ];
      end = T;
      who = rb;
      txt = `${last(rb.n)} runs for ${g} yard${Math.abs(g) == 1 ? "" : "s"}${r == 6 ? " and fumbles it away" : ""}`;
      el.filter((p) => p != rb).forEach((p) => p.path.push([2.5, p.x + 6, p.y]));
    } else {
      const drop = call == 2 ? -6.5 : -7.4;
      q.path.push([pa ? 0.8 : 1.2, pa ? -6 : drop, c], [tq, drop, c]);
      if (pa) rb.path.push([0.8, -4.6, c + 0.6], [2, 1, c + 3]);
      if (r == 3 || r == 4) {
        if (r == 3) {
          end = 3.1;
          q.path.push([end, Math.min(g, -1), c + (Math.random() * 6 - 3)]);
          txt = `${last(q.n)} is sacked for ${Math.abs(g)} yards`;
        } else {
          end = 2.6 + Math.max(3, g + 7) / 6.8;
          q.path.push([2.8, -3, c + 6 * (side || 1)], [end, g, c + 12 * (side || 1)]);
          txt = `${last(q.n)} scrambles for ${g} yard${Math.abs(g) == 1 ? "" : "s"}`;
        }
        ball.path = [[0, -0.4, c], [0.3, q.x, c], ...q.path.slice(1)];
        who = q;
        el.forEach((p) => {
          const d = 6 + Math.random() * 10;
          p.path.push(
            [1.2, d * 0.6, p.y],
            [2.8, Math.min(d, O.y + 7), cl(p.y + (Math.random() * 12 - 6), 3, 50)],
          );
        });
      } else {
        const dep = air < 5 ? 0 : air < 15 ? 1 : 2,
          ty = cl(
            side < 0
              ? 6 + Math.random() * 9
              : side > 0
                ? 38 + Math.random() * 9
                : 21 + Math.random() * 11,
            3,
            50,
          ),
          w = el.map(
            (p) =>
              ((share[last(p.n)] || 1) + 1) *
              (dep == 2 && p.k == "rb" ? 0.1 : 1) *
              (call == 2 && p.k == "rb" ? 3 : 1) *
              Math.exp(-Math.abs(p.y - ty) / 22),
          ),
          t = el[pickW(w)],
          rt = call == 2 ? "SCREEN" : route(t, names, dep),
          fl = 0.35 + Math.hypot(air + 7, ty - c) / 24,
          tc = tq + fl,
          yards = r == 0 || r == 6 ? g : air;
        el.forEach((p) => {
          if (p == t) return;
          const d = 3 + Math.random() * 14,
            y2 = cl(p.y + (Math.random() * 16 - 8), 3, 50),
            n = route(p, names, d < 5 ? 0 : d < 13 ? 1 : 2),
            x = Math.min(d, O.y + 7);
          if (p == rb && pa) return;
          p.path.push(...lane(n, p.x, p.y, x, y2).map((v) => [1.3, v[0], v[1]]), [tc, x, y2]);
        });
        t.path = [
          [0, t.x, t.y],
          ...lane(rt, t.x, t.y, air, ty).map((v) => [tq * 0.62, v[0], v[1]]),
          [tc, air, ty],
        ];
        ball.path = [
          [0, -0.4, c],
          [0.3, q.x, c],
          [tq, drop, c],
          [tc, air, ty],
        ];
        ball.fly = [tq, tc];
        end = tc;
        who = t;
        const nm = rt.toLowerCase().replace(/\/.*/, "").replace("in", "dig").replace("digg", "ing");
        if (r == 0 || r == 6) {
          end = tc + Math.max(0.25, Math.abs(yards - air) / 6.6);
          const y3 = cl(ty + (Math.random() * 8 - 4), 2, 51);
          t.path.push([end, yards, y3]);
          ball.path.push([end, yards, y3]);
          txt = `${last(q.n)} hits ${last(t.n)} on a ${nm} route for ${g} yard${Math.abs(g) == 1 ? "" : "s"}${r == 6 ? ", then it is fumbled away" : ""}`;
        } else if (r == 2) txt = `${last(q.n)} is intercepted throwing to ${last(t.n)}`;
        else txt = `${last(q.n)} misses ${last(t.n)} on a ${nm} route`;
      }
    }
    if ((r == 0 || (r > 3 && r < 6)) && g >= O.y) txt += ", touchdown";
    else if ((r == 0 || (r > 3 && r < 6)) && g >= O.yd) txt += ", first down";
    // defense: rushers close on the quarterback, cover men trail, everyone rallies to the ball
    const ep = at(ball.path, end),
      cover = D.filter((p) => /cb|s|lb/.test(p.k));
    D.filter((p) => p.k == "dl").forEach((p, i) =>
      p.path.push(
        [1, 0.2, p.y],
        [
          isRun ? 1.6 : Math.min(3.1, end),
          isRun ? 1 : -4.4 + (r == 3 ? 0 : Math.random()),
          lerp(p.y, c, 0.45),
        ],
      ),
    );
    cover.forEach((p) => {
      const m = O.man ? p.m : null,
        tm = Math.max(1.4, end - 1);
      if (m && !isRun) {
        const f = at(m.path, 1.2),
          h = at(m.path, tm);
        p.path.push([1.2, f[0] + 3.5, f[1] + 0.8], [tm, h[0] + 1.6, h[1] + 1.1]);
      } else
        p.path.push([
          1.2,
          p.x + (isRun ? -1.5 : p.k == "s" ? 3 : p.k == "cb" ? 4 : 2.5),
          lerp(p.y, ep[1], 0.12),
        ]);
    });
    const near = cover
      .map((p) => {
        const v = at(p.path, end - 0.8);
        return [Math.hypot(v[0] - ep[0], v[1] - ep[1]), p];
      })
      .sort((a, b) => a[0] - b[0]);
    near.forEach((v, i) => {
      const h = at(v[1].path, end),
        k = i < 2 ? 1 : i < 4 ? 0.55 : 0.25;
      v[1].path.push([
        end + (i < 2 ? 0 : 0.3),
        lerp(h[0], ep[0] + (i ? 1.3 : 0.8), k),
        lerp(h[1], ep[1] + (i % 2 ? 1.2 : -1.2), k),
      ]);
    });
    let loose = r == 6;
    if (r == 2) {
      const d = near[0][1];
      d.path = d.path.filter((v) => v[0] < end - 0.3);
      d.path.push(
        [end, ep[0], ep[1]],
        [end + 0.9, ep[0] - 5, cl(ep[1] + (ep[1] > 26 ? -2 : 2), 2, 51)],
      );
      ball.path = ball.path.concat(d.path.slice(-1));
      who = d;
      txt =
        txt.replace("is intercepted throwing to", "throws for") + `, intercepted by ${last(d.n)}`;
    }
    S = {
      who,
      loose,
      end: end + 0.9,
      fall: r == 6 || (/yards?$|down$/.test(txt) && !/misses|touchdown|intercepted/.test(txt)),
      dead: r == 1,
    };
    if (still) {
      draw(S.end);
      done(txt);
      return;
    }
    const t0 = performance.now();
    const f = (n) => {
      const t = (n - t0) / 1000;
      draw(Math.min(t, S.end));
      if (t < S.end) raf = requestAnimationFrame(f);
      else done(txt);
    };
    raf = requestAnimationFrame(f);
  };
  const flat = (t) => {
    const w = cv.clientWidth,
      h = Math.round(Math.min(w * 0.62, Math.max(300, w * 0.5))),
      r = devicePixelRatio || 1;
    if (cv.width != w * r || cv.height != h * r) {
      cv.width = w * r;
      cv.height = h * r;
      cv.style.height = h + "px";
    }
    cx.setTransform(r, 0, 0, r, 0, 0);
    const b = at(ball.path, t),
      span = w < 560 ? 34 : 46,
      cam = Math.max(-10, b[0] - span * 0.55),
      X = (x) => ((x - cam) / span) * w,
      Y = (y) => (y / W) * h,
      u = w / span;
    for (let d = -20; d < 80; d += 5) {
      cx.fillStyle = Math.floor((O.y - d) / 5) % 2 ? "#2d7a47" : "#34874f";
      cx.fillRect(X(d), 0, u * 5 + 1, h);
    }
    cx.font = `600 ${Math.max(13, u * 1.4)}px "Archivo Narrow",sans-serif`;
    cx.textAlign = "center";
    for (let a = 0; a <= 100; a += 5) {
      const x = X(O.y - a);
      if (x < -9 || x > w + 9) continue;
      cx.strokeStyle = "#ffffff" + (a % 10 ? "55" : "aa");
      cx.lineWidth = a ? 1 : 4;
      cx.beginPath();
      cx.moveTo(x, 0);
      cx.lineTo(x, h);
      cx.stroke();
      if (a % 10 == 0 && a && a < 100) {
        cx.fillStyle = "#ffffffb0";
        cx.fillText(a > 50 ? 100 - a : a, x, h - 8);
      }
    }
    if (X(O.y) < w) {
      cx.fillStyle = "#111a";
      cx.fillRect(X(O.y), 0, u * 10, h);
    }
    plan2(t, X, Y);
    cx.lineWidth = 3;
    cx.strokeStyle = "#fff";
    cx.beginPath();
    cx.moveTo(X(0), 0);
    cx.lineTo(X(0), h);
    cx.stroke();
    if (O.yd < O.y) {
      cx.strokeStyle = "#ffe23d";
      cx.beginPath();
      cx.moveTo(X(O.yd), 0);
      cx.lineTo(X(O.yd), h);
      cx.stroke();
    }
    const R = cl(u * 0.82, 7.5, 13);
    P.forEach((p) => {
      const [a, c] = at(p.path, t),
        x = X(a),
        y = Y(c);
      cx.beginPath();
      cx.arc(x, y, R, 0, 7);
      cx.fillStyle = S && p == S.who ? "#53d3f5" : p.s ? "#fff" : "#111";
      cx.fill();
      cx.lineWidth = 1.5;
      cx.strokeStyle = p.s ? "#111" : "#fff";
      cx.stroke();
      cx.fillStyle = p.s ? "#111" : "#fff";
      cx.font = `700 ${R * 1.12}px "Archivo Narrow",sans-serif`;
      cx.fillText(p.j, x, y + R * 0.4);
      if (/wr|te|rb|qb|cb/.test(p.k) && (w > 560 || p.s)) {
        cx.font = '600 13px "Archivo Narrow",sans-serif';
        cx.lineWidth = 3;
        cx.strokeStyle = "#1d5430";
        const o = p.k == "cb" ? -R - 5 : R + 13;
        cx.strokeText(last(p.n), x, y + o);
        cx.fillStyle = "#fff";
        cx.fillText(last(p.n), x, y + o);
      }
    });
    let up = 0;
    if (ball.fly && S && t > ball.fly[0] && t < ball.fly[1])
      up = Math.sin(((t - ball.fly[0]) / (ball.fly[1] - ball.fly[0])) * 3.14) * u * 2.4;
    cx.save();
    cx.translate(X(b[0]) + (up ? 0 : R * 0.7), Y(b[1]) - up);
    cx.rotate(-0.4);
    cx.beginPath();
    cx.ellipse(0, 0, R * 0.62, R * 0.38, 0, 0, 7);
    cx.fillStyle = "#8a4a1e";
    cx.fill();
    cx.strokeStyle = "#fff";
    cx.lineWidth = 1.2;
    cx.stroke();
    cx.restore();
  };

  const TC = {
    ARI: ["#97233f", "#ffb612"],
    ATL: ["#a71930", "#111"],
    BAL: ["#3a2a86", "#c9a227"],
    BUF: ["#00338d", "#c60c30"],
    CAR: ["#0085ca", "#111"],
    CHI: ["#13233f", "#e25822"],
    CIN: ["#f05a22", "#111"],
    CLE: ["#5a2d0c", "#ff5a1f"],
    DAL: ["#12336b", "#a5acaf"],
    DEN: ["#f9531f", "#0a2343"],
    DET: ["#0076b6", "#b0b7bc"],
    GB: ["#23463b", "#ffb612"],
    HOU: ["#0b2235", "#c8102e"],
    IND: ["#0a3a7a", "#fff"],
    JAX: ["#00727e", "#d7a22a"],
    KC: ["#e31837", "#ffb81c"],
    LA: ["#1b3f9c", "#ffd100"],
    LAC: ["#0080c6", "#ffc20e"],
    LV: ["#1a1a1a", "#a5acaf"],
    MIA: ["#008e97", "#fc4c02"],
    MIN: ["#4f2683", "#ffc62f"],
    NE: ["#0a2a56", "#c60c30"],
    NO: ["#222", "#d3bc8d"],
    NYG: ["#1b3a8c", "#c9243f"],
    NYJ: ["#17573f", "#fff"],
    PHI: ["#0b4c54", "#a5acaf"],
    PIT: ["#1a1a1a", "#ffb612"],
    SEA: ["#14294b", "#69be28"],
    SF: ["#aa1f1f", "#b3995d"],
    TB: ["#c8102e", "#3a3a3a"],
    TEN: ["#4b92db", "#0c2340"],
    WAS: ["#5a1414", "#ffb612"],
  };
  let STEP = false,
    R3,
    sc,
    cam,
    G3,
    ST,
    men = [],
    bm,
    key,
    view = "back",
    camP = null,
    camT = null,
    names2 = ["", ""],
    lt = 0,
    GEO,
    CL,
    POSE,
    BUMP,
    YB = 1.31;
  const HP = {
    ARI: ["#f4f4f2", "#f4f4f2"],
    ATL: ["#151515", "#f4f4f2"],
    BAL: ["#17131f", "#f4f4f2"],
    BUF: ["#f4f4f2", "#f4f4f2"],
    CAR: ["#a9b0b5", "#a9b0b5"],
    CHI: ["#13233f", "#f4f4f2"],
    CIN: ["#f05a22", "#f4f4f2"],
    CLE: ["#ff5a1f", "#f4f4f2"],
    DAL: ["#a3acb5", "#a3acb5"],
    DEN: ["#0a2343", "#f4f4f2"],
    DET: ["#aab2b8", "#aab2b8"],
    GB: ["#ffb612", "#ffb612"],
    HOU: ["#0b2235", "#f4f4f2"],
    IND: ["#f4f4f2", "#f4f4f2"],
    JAX: ["#101820", "#f4f4f2"],
    KC: ["#e31837", "#f4f4f2"],
    LA: ["#1b3f9c", "#ffd100"],
    LAC: ["#f4f4f2", "#ffc20e"],
    LV: ["#a5acaf", "#a5acaf"],
    MIA: ["#f4f4f2", "#f4f4f2"],
    MIN: ["#4f2683", "#f4f4f2"],
    NE: ["#b0b7bc", "#b0b7bc"],
    NO: ["#c9b27c", "#c9b27c"],
    NYG: ["#1b3a8c", "#e8e9ea"],
    NYJ: ["#125740", "#f4f4f2"],
    PHI: ["#004c54", "#f4f4f2"],
    PIT: ["#141414", "#ffb612"],
    SEA: ["#0a2343", "#0a2343"],
    SF: ["#b3995d", "#b3995d"],
    TB: ["#5b554e", "#5b554e"],
    TEN: ["#0c2340", "#f4f4f2"],
    WAS: ["#5a1414", "#ffb612"],
  };
  const CITY = {
    ARI: "ARIZONA",
    ATL: "ATLANTA",
    BAL: "BALTIMORE",
    BUF: "BUFFALO",
    CAR: "CAROLINA",
    CHI: "CHICAGO",
    CIN: "CINCINNATI",
    CLE: "CLEVELAND",
    DAL: "DALLAS",
    DEN: "DENVER",
    DET: "DETROIT",
    GB: "GREEN BAY",
    HOU: "HOUSTON",
    IND: "INDIANAPOLIS",
    JAX: "JACKSONVILLE",
    KC: "KANSAS CITY",
    LA: "LOS ANGELES",
    LAC: "LOS ANGELES",
    LV: "LAS VEGAS",
    MIA: "MIAMI",
    MIN: "MINNESOTA",
    NE: "NEW ENGLAND",
    NO: "NEW ORLEANS",
    NYG: "NEW YORK",
    NYJ: "NEW YORK",
    PHI: "PHILADELPHIA",
    PIT: "PITTSBURGH",
    SEA: "SEATTLE",
    SF: "SAN FRANCISCO",
    TB: "TAMPA BAY",
    TEN: "TENNESSEE",
    WAS: "WASHINGTON",
  };
  const col = (t) => TC[t] || ["#444", "#ddd"],
    Z = (x) => -x,
    XX = (y) => y - 26.65,
    FN = '"Archivo Narrow","Arial Narrow",sans-serif',
    small = () => cv.clientWidth < 560;
  let sd = 7;
  const rnd = () => (sd = (sd * 16807) % 2147483647) / 2147483647;
  const M = (c, o) =>
    new THREE.MeshStandardMaterial(Object.assign({ color: c, roughness: 0.8 }, o));
  const tex = (w, h, f, srgb = true) => {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    f(c.getContext("2d", { willReadFrequently: !srgb }), w, h);
    const t = new THREE.CanvasTexture(c);
    if (srgb) t.colorSpace = THREE.SRGBColorSpace;
    t.anisotropy = 8;
    return t;
  };
  // ---- player: one shared mesh, 19 bones, clips from motion capture plus a few set poses
  const b64 = (s, T) => {
    const b = atob(s),
      u = new Uint8Array(b.length);
    for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i);
    return new T(u.buffer);
  };
  const Q = (x = 0, y = 0, z = 0) =>
    new THREE.Quaternion().setFromEuler(new THREE.Euler(x * 0.01745, y * 0.01745, z * 0.01745));
  const initP = () => {
    const D = window.PLAYER,
      n = D.bones.length,
      g = new THREE.BufferGeometry(),
      ps = b64(D.pos, Int16Array),
      f = new Float32Array(ps.length);
    for (let i = 0; i < f.length; i++) f[i] = ps[i] / 16000;
    g.setAttribute("position", new THREE.BufferAttribute(f, 3));
    g.setAttribute("normal", new THREE.BufferAttribute(b64(D.nor, Int8Array), 3, true));
    g.setAttribute("uv", new THREE.BufferAttribute(b64(D.uv, Uint16Array), 2, true));
    g.setAttribute("skinIndex", new THREE.BufferAttribute(b64(D.si, Uint8Array), 4));
    g.setAttribute("skinWeight", new THREE.BufferAttribute(b64(D.sw, Uint8Array), 4, true));
    g.setIndex(new THREE.BufferAttribute(b64(D.idx, Uint16Array), 1));
    g.addGroup(0, D.split, 0);
    g.addGroup(D.split, D.ni - D.split, 1);
    GEO = g;
    CL = {};
    for (const k in D.clips) {
      const c = D.clips[k],
        q = b64(c.q, Int16Array),
        r = new Float32Array(q.length);
      for (let i = 0; i < q.length; i++) r[i] = q[i] / 32767;
      CL[k] = { ...c, q: r };
    }
    const I = Object.fromEntries(D.bones.map((b, i) => [b, i])),
      mk = (o) => {
        const q = new Float32Array(n * 4);
        for (let i = 0; i < n; i++) q[i * 4 + 3] = 1;
        const dr = o.dirs || {};
        for (const k in o) {
          if (k == "dirs") continue;
          const e = Q(...o[k]);
          [e.x, e.y, e.z, e.w].forEach((v, j) => (q[I[k] * 4 + j] = v));
        }
        // stand it on the ground
        const gq = [],
          gp = [];
        let lo = 9;
        for (let i = 0; i < n; i++) {
          const l = new THREE.Quaternion(q[i * 4], q[i * 4 + 1], q[i * 4 + 2], q[i * 4 + 3]),
            p = D.parent[i],
            h = new THREE.Vector3(...D.head[i]);
          const w = dr[D.bones[i]];
          if (w) {
            const kid = D.parent.indexOf(i),
              r =
                kid < 0
                  ? new THREE.Vector3(...D.head[i]).sub(new THREE.Vector3(...D.head[p]))
                  : new THREE.Vector3(...D.head[kid]).sub(h);
            l.copy(gq[p])
              .invert()
              .multiply(
                new THREE.Quaternion().setFromUnitVectors(
                  r.normalize(),
                  new THREE.Vector3(...w).normalize(),
                ),
              );
            [l.x, l.y, l.z, l.w].forEach((v, j) => (q[i * 4 + j] = v));
          }
          if (p < 0) {
            gq[i] = l;
            gp[i] = new THREE.Vector3();
          } else {
            gq[i] = gq[p].clone().multiply(l);
            gp[i] = h
              .sub(new THREE.Vector3(...D.head[p]))
              .applyQuaternion(gq[p])
              .add(gp[p]);
          }
          if (/foot/.test(D.bones[i])) lo = Math.min(lo, gp[i].y);
        }
        return { q, y: -lo + 0.085 };
      };
    const two = (o, m) => {
      for (const k in m)
        for (const s of "LR") {
          const [a, b, c] = m[k];
          o[k + s] = [a || 0, (s == "L" ? 1 : -1) * (b || 0), (s == "L" ? 1 : -1) * (c || 0)];
        }
      return o;
    };
    POSE = {
      ready: mk(
        two(
          { hips: [14], spine: [12], chest: [10], head: [-26] },
          { thigh: [-46, 8, 5], shin: [58], foot: [-24], uarm: [-6, 0, -22], farm: [-22, 0, 0] },
        ),
      ),
      tall: mk(
        Object.assign(
          two(
            { hips: [7], spine: [8], chest: [6], head: [-14] },
            { uarm: [8, 0, -34], farm: [-12] },
          ),
          {
            thighL: [-34, 0, 2],
            shinL: [34],
            footL: [-8],
            thighR: [10, 0, -2],
            shinR: [26],
            footR: [-22],
          },
        ),
      ),
      three: mk(
        Object.assign(
          two(
            { hips: [46], spine: [14], chest: [8], neck: [-22], head: [-36] },
            { thigh: [-104, 10, 8], shin: [92], foot: [-30] },
          ),
          { uarmR: [-62, 0, 34], farmR: [34, 0, 8], uarmL: [6, 0, -10], farmL: [-46] },
        ),
      ),
      center: mk(
        Object.assign(
          two(
            { hips: [48], spine: [16], chest: [8], neck: [-22], head: [-34] },
            { thigh: [-100, 14, 8], shin: [86], foot: [-28] },
          ),
          { uarmR: [-54, 0, 40], farmR: [30], uarmL: [-10, 0, -14], farmL: [-40] },
        ),
      ),
      block: mk(
        Object.assign(
          two(
            { hips: [16], spine: [10], chest: [6], head: [-22] },
            { uarm: [-66, -26, -18], farm: [-8, 0, 0], hand: [-30] },
          ),
          {
            thighL: [-52, 6, 6],
            shinL: [56],
            footL: [-20],
            thighR: [-18, -8, -8],
            shinR: [52],
            footR: [-34],
          },
        ),
      ),
      dive: mk(
        two(
          { hips: [72], spine: [4], chest: [-6], head: [-40] },
          { uarm: [-104, 0, -14], farm: [14], thigh: [-6, 0, 4], shin: [24], foot: [40] },
        ),
      ),
      prone: mk(
        Object.assign(
          two(
            { hips: [88], chest: [-6], head: [-18] },
            { uarm: [-78, 0, 10], farm: [-6], foot: [50] },
          ),
          { thighL: [-22, 0, 10], shinL: [40], thighR: [2, 0, -6], shinR: [14] },
        ),
      ),
      gun: mk(
        Object.assign(
          two(
            { hips: [8], spine: [8], chest: [6], head: [-16] },
            { thigh: [-26, 4, 5], shin: [36], foot: [-18] },
          ),
          {
            dirs: {
              uarmL: [0.3, -0.85, 0.35],
              farmL: [-0.35, 0.05, 0.93],
              handL: [-0.4, 0.1, 0.9],
              uarmR: [-0.3, -0.85, 0.35],
              farmR: [0.35, 0.05, 0.93],
              handR: [0.4, 0.1, 0.9],
            },
          },
        ),
      ),
      carry: mk({
        dirs: { uarmR: [-0.2, -0.92, -0.3], farmR: [0.5, -0.1, 0.86], handR: [0.6, 0.15, 0.78] },
      }),
    };
    POSE.I = I;
    POSE.n = n;
    POSE.up = D.bones.map((b) => /clav|uarm|farm|hand|chest|neck|head/.test(b));
    POSE.rt = D.bones.map((b) => /(clav|uarm|farm|hand)R/.test(b));
    BUMP = tex(
      512,
      512,
      (c, w, h) => {
        c.fillStyle = "#808080";
        c.fillRect(0, 0, w, h);
        c.beginPath();
        c.rect(0, 0, w, h * 0.87);
        c.clip();
        for (let i = 0; i < 260; i++) {
          const x = rnd() * w,
            y = rnd() * h * 0.86,
            l = 14 + rnd() * 46,
            a = (rnd() - 0.5) * 1.1 + (y > h / 2 ? 0 : 0.2);
          c.strokeStyle = rnd() < 0.5 ? "rgba(40,40,40,.16)" : "rgba(225,225,225,.16)";
          c.lineWidth = 2 + rnd() * 5;
          c.beginPath();
          c.moveTo(x, y);
          c.quadraticCurveTo(
            x + Math.sin(a) * l * 0.5 + 6,
            y + l * 0.5,
            x + Math.sin(a) * l,
            y + l,
          );
          c.stroke();
        }
      },
      false,
    );
  };
  const kit = (p, t) => {
    const S = small() ? 512 : 1024,
      [A, B] = col(t),
      [, pant] = HP[t] || ["#ddd", "#eee"],
      home = p.s,
      J = home ? A : "#f4f4f1",
      N = home ? "#fff" : A,
      edge = home ? (B == "#fff" || B == "#111" ? "#0006" : B) : B;
    return tex(S, S, (c) => {
      c.scale(S / 1024, S / 1024);
      c.fillStyle = J;
      c.fillRect(0, 0, 1024, 512);
      const X = (x, b) => (b ? 512 + (1 - (x + 0.5)) * 512 : (x + 0.5) * 512),
        Y = (y) => (1.66 - y) * 640;
      c.textAlign = "center";
      c.textBaseline = "middle";
      c.lineJoin = "round";
      for (const b of [0, 1]) {
        for (const a of PLAYER.arm) {
          const x0 = X(a[0], b),
            y0 = Y(a[1]),
            x1 = X(a[2], b),
            y1 = Y(a[3]),
            an = Math.atan2(y1 - y0, x1 - x0);
          c.save();
          c.translate(x0, y0);
          c.rotate(an);
          const L = Math.hypot(x1 - x0, y1 - y0);
          [
            [0.44, 0.05, home ? B : A],
            [0.5, 0.03, home ? "#fff" : B],
            [0.55, 0.05, home ? B : A],
          ].forEach(([u, w, k]) => {
            c.fillStyle = k;
            c.fillRect(L * u, -60, L * w, 120);
          });
          c.restore();
        }
        const nx = X(0, b),
          ny = Y(b ? 1.27 : 1.29);
        c.font = `700 ${b ? 178 : 150}px ${FN}`;
        c.lineWidth = 14;
        c.strokeStyle = edge;
        c.strokeText(p.j, nx, ny);
        c.fillStyle = N;
        c.fillText(p.j, nx, ny);
        if (b) {
          let f = 40;
          const s = last(p.n).toUpperCase();
          c.font = `700 ${f}px ${FN}`;
          while (c.measureText(s).width > 190) c.font = `700 ${--f}px ${FN}`;
          c.fillText(s, nx, Y(1.445));
        }
      }
      const g = c.createLinearGradient(0, 150, 0, 512);
      g.addColorStop(0, "#0000");
      g.addColorStop(1, "#0003");
      c.fillStyle = g;
      c.fillRect(0, 0, 1024, 512);
      const pc = home ? pant : pant == "#f4f4f2" || pant == "#e8e9ea" ? A : pant;
      c.fillStyle = pc;
      c.fillRect(0, 512, 512, 384);
      [
        [-26, 52, home ? A : "#fff"],
        [-9, 18, B == "#fff" || B == "#111" ? "#fff" : B],
      ].forEach(([o, w, k]) => {
        c.fillStyle = k;
        c.fillRect(131 + o, 512, w, 384);
      });
      c.fillStyle = "#1a1a1a";
      c.fillRect(0, 512, 512, 20);
      const sk = ["#8d5a3b", "#5f3a26", "#c68e6a", "#7a4a30"][p.j % 4];
      [
        home ? A : "#f4f4f1",
        "#f0f0ee",
        sk,
        p.j % 3 ? "#f2f2f2" : A,
        home ? (HP[t] || ["#999"])[0] : "#d9dadc",
      ].forEach((k, i) => {
        c.fillStyle = k;
        c.fillRect(i * 128, 896, 128, 128);
      });
    });
  };
  const man = (p, t) => {
    const D = PLAYER,
      g = new THREE.Group(),
      bones = D.bones.map(() => new THREE.Bone());
    D.parent.forEach((q, i) => {
      const h = D.head[i];
      if (q < 0) bones[i].position.set(...h);
      else {
        const k = D.head[q];
        bones[i].position.set(h[0] - k[0], h[1] - k[1], h[2] - k[2]);
        bones[q].add(bones[i]);
      }
    });
    const hc = (HP[t] || ["#999"])[0],
      ht = tex(64, 64, (c) => {
        c.fillStyle = hc;
        c.fillRect(0, 0, 64, 64);
        c.fillStyle = col(t)[0] == hc ? (col(t)[1] == "#111" ? "#fff" : col(t)[1]) : col(t)[0];
        c.fillRect(28, 0, 8, 64);
      });
    const kt = kit(p, t),
      m = new THREE.SkinnedMesh(GEO, [
        M("#fff", { map: kt, roughness: 0.72, bumpMap: BUMP, bumpScale: 1.6 }),
        M("#fff", {
          map: ht,
          roughness: 0.22,
          metalness: 0.15,
          side: THREE.DoubleSide,
          envMapIntensity: 1.5,
        }),
      ]);
    m.add(bones[0]);
    m.updateMatrixWorld(true);
    m.bind(new THREE.Skeleton(bones));
    m.castShadow = m.receiveShadow = true;
    m.frustumCulled = false;
    const big = /ol|dl/.test(p.k) ? 1.17 : p.k == "lb" ? 1.07 : 1,
      k = YB;
    m.scale.set(k * big, k * (p.k == "ol" || p.k == "dl" ? 1.03 : 1), k * big);
    m.rotation.y = Math.PI;
    g.add(m);
    const sh = new THREE.Mesh(
      new THREE.CircleGeometry(0.75 * big, 20),
      man.sm ||
        (man.sm = new THREE.MeshBasicMaterial({
          map: tex(64, 64, (c) => {
            const r = c.createRadialGradient(32, 32, 2, 32, 32, 32);
            r.addColorStop(0, "#000a");
            r.addColorStop(1, "#0000");
            c.fillStyle = r;
            c.fillRect(0, 0, 64, 64);
          }),
          transparent: true,
          depthWrite: false,
        })),
    );
    sh.rotation.x = -1.5708;
    sh.position.y = 0.03;
    g.add(sh);
    if (/wr|te|rb|qb|cb/.test(p.k)) {
      const s = sprite(last(p.n), p.s ? col(t)[0] : "#16181c");
      s.position.y = p.k == "qb" ? 3.75 : 3.05;
      g.add(s);
      g.tag = s;
    }
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.95, 1.18, 40),
      new THREE.MeshBasicMaterial({
        color: "#53d3f5",
        transparent: true,
        opacity: 0.9,
        depthWrite: false,
      }),
    );
    ring.rotation.x = -1.5708;
    ring.position.y = 0.05;
    ring.visible = false;
    g.add(ring);
    return Object.assign(g, {
      m,
      bones,
      ring,
      kt,
      ht,
      h: p.s ? 0 : Math.PI,
      d: (p.j % 10) / 10,
      cur: new Float32Array(POSE.n * 4),
      y: 1,
      tg: new Float32Array(POSE.n * 4),
    });
  };
  const sprite = (txt, bg) => {
    const t = tex(256, 64, (c) => {
        c.font = `700 38px ${FN}`;
        c.textAlign = "center";
        c.textBaseline = "middle";
        const w = Math.min(250, c.measureText(txt).width + 26);
        c.fillStyle = bg;
        c.globalAlpha = 0.88;
        c.beginPath();
        c.roundRect(128 - w / 2, 8, w, 48, 8);
        c.fill();
        c.globalAlpha = 1;
        c.fillStyle = "#fff";
        c.fillText(txt, 128, 34);
      }),
      s = new THREE.Sprite(
        new THREE.SpriteMaterial({
          map: t,
          depthTest: false,
          transparent: true,
          sizeAttenuation: false,
          toneMapped: false,
        }),
      );
    s.scale.set(0.15, 0.0375, 1);
    s.renderOrder = 5;
    return s;
  };
  // blend helpers on flat quaternion arrays
  const mix = (o, a, b, k, mask) => {
    for (let i = 0; i < POSE.n; i++) {
      const j = i * 4,
        w = mask && !mask[i] ? 0 : k;
      let s =
          a[j] * b[j] + a[j + 1] * b[j + 1] + a[j + 2] * b[j + 2] + a[j + 3] * b[j + 3] < 0
            ? -1
            : 1,
        l = 0;
      for (let c = 0; c < 4; c++) {
        o[j + c] = a[j + c] * (1 - w) + b[j + c] * w * s;
        l += o[j + c] ** 2;
      }
      l = 1 / Math.sqrt(l || 1);
      for (let c = 0; c < 4; c++) o[j + c] *= l;
    }
    return o;
  };
  const T1 = () => new Float32Array(76);
  let ta = T1(),
    tb = T1();
  const clip = (o, c, f, loop) => {
    const n = c.n - 1;
    f = loop ? (((f % 1) + 1) % 1) * n : cl(f, 0, n - 0.001);
    const i = Math.floor(f),
      k = f - i,
      A = c.q.subarray(i * 76, i * 76 + 76),
      B = c.q.subarray((i + 1) * 76, (i + 1) * 76 + 76);
    mix(o, A, B, k);
    return lerp(c.y[i], c.y[i + 1], k);
  };
  const pose = (p, g, t, sp, back, dt) => {
    const o = g.tg,
      I = POSE.I,
      line = /ol|dl/.test(p.k),
      who = S && p == S.who,
      P0 = (n) => {
        o.set(POSE[n].q);
        return POSE[n].y;
      };
    let y;
    if (t <= 0) {
      y = P0(
        line
          ? p.k == "ol" && Math.abs(p.y - 26.6) < 0.5
            ? "center"
            : "three"
          : p.k == "qb"
            ? "gun"
            : p.k == "wr"
              ? "tall"
              : "ready",
      );
    } else {
      const w = cl(sp / 3, 0, 1);
      g.d += ((back ? -1 : 1) * sp * dt) / (CL.run.stride * YB * (0.9 + sp * 0.035));
      y = P0(line ? "block" : p.k == "qb" ? "gun" : "ready");
      const yr = clip(ta, CL.run, g.d, true),
        e = Q(cl(sp - 3, 0, 5) * 2.4); // lean into a sprint
      {
        const h = new THREE.Quaternion(ta[4], ta[5], ta[6], ta[7]).multiply(e);
        ta[4] = h.x;
        ta[5] = h.y;
        ta[6] = h.z;
        ta[7] = h.w;
      }
      if (line) {
        mix(o, o, ta, w * 0.75);
        mix(o, o, POSE.block.q, 1, POSE.up);
      } else mix(o, o, ta, w);
      y = lerp(y, yr, line ? w * 0.75 : w);
      if (p.k == "qb" && ball.fly) {
        const r = ((t - ball.fly[0]) / 0.0333) * 1.05 + 24;
        if (r < 40) {
          const yy = clip(tb, CL.throw, Math.max(0, r));
          const k = cl((t - 0.25) / 0.3, 0, 1);
          mix(o, o, tb, k, POSE.up);
          if (r > 8) {
            mix(o, o, tb, k * (1 - w * 0.6));
            y = lerp(y, yy, k * (1 - w * 0.6));
          }
        }
      }
      if (who && ball.fly) {
        const r = (t - ball.fly[1]) / 0.0333 + 19,
          k =
            cl((t - ball.fly[1] + 0.55) / 0.25, 0, 1) *
            (1 - cl((t - ball.fly[1] - 0.2) / 0.25, 0, 1) * (S.dead ? 0 : 1));
        if (k > 0) {
          clip(tb, CL.catch, Math.min(r, 24));
          mix(o, o, tb, k * 0.95, POSE.up);
        }
      }
      if (
        (who && (!ball.fly || t > ball.fly[1] + 0.2) && !S.dead && (p.k != "rb" || t > 0.65)) ||
        (p.k == "qb" && !ball.fly && t > 0.35 && t < 0.6)
      )
        mix(o, o, POSE.carry.q, 1, POSE.rt);
      const dn = S && S.fall && t > S.end - 0.75 ? cl((t - S.end + 0.75) / 0.38, 0, 1) : 0;
      if (dn && (who || S.tk.includes(p))) {
        const q = who ? POSE.prone : POSE.dive,
          k = dn * dn * (3 - 2 * dn);
        mix(o, o, q.q, k);
        y = lerp(y, who ? 0.2 : 0.36, k);
      }
    }
    const k = t <= 0 || !g.ok ? 1 : cl(dt * 15, 0, 1);
    g.ok = true;
    if (k == 1) g.cur.set(o);
    else mix(g.cur, g.cur, o, k);
    g.y = lerp(g.y, y, k);
    g.bones.forEach((b, i) => b.quaternion.fromArray(g.cur, i * 4));
    g.bones[0].position.y = g.y;
  };
  // ---- field and stadium
  const turf = (off, def) => {
    const U = small() ? 16 : 28;
    return tex(Math.round(53.3 * U), 120 * U, (c, w, h) => {
      const u = U;
      for (let i = 0; i < 24; i++) {
        c.fillStyle = i % 2 ? "#2c6b33" : "#245c2b";
        c.fillRect(0, i * 5 * u, w, 5 * u);
      }
      [
        [0, def],
        [110, off],
      ].forEach(([y, n]) => {
        c.fillStyle = col(n)[0];
        c.fillRect(0, y * u, w, 10 * u);
        c.save();
        c.translate(w / 2, (y + 5) * u);
        if (y) c.rotate(Math.PI);
        c.fillStyle = "#fff";
        c.textAlign = "center";
        c.textBaseline = "middle";
        let f = 7.4 * u;
        const s = [...(CITY[n] || n)].join("\u200a");
        c.font = `700 ${f}px ${FN}`;
        const q = Math.min(1, (44 * u) / c.measureText(s).width);
        c.scale(q * 1.0, 1);
        c.fillText(s, 0, 0.4 * u);
        c.restore();
      });
      c.fillStyle = "#f3f5f0";
      const L = (x, y, a, b) => c.fillRect(x * u, y * u, a * u, b * u);
      for (let a = 0; a <= 100; a += 5) L(0, 10 + a - 0.07, 53.3, a % 100 ? 0.14 : 0.28);
      for (let a = 1; a < 100; a++)
        if (a % 5) [0.4, 23.2, 29.45, 52.25].forEach((x) => L(x, 10 + a - 0.06, 0.65, 0.12));
      c.textAlign = "center";
      c.textBaseline = "middle";
      for (let a = 10; a < 100; a += 10) {
        const n = String(a > 50 ? 100 - a : a),
          y = (10 + a) * u;
        [
          [10, 1.5708, 1],
          [43.3, -1.5708, -1],
        ].forEach(([x, r, s]) => {
          c.save();
          c.translate(x * u, y);
          c.rotate(r);
          c.font = `700 ${2.7 * u}px ${FN}`;
          c.fillText(n[0], -1.05 * u, 0);
          c.fillText(n[1], 1.05 * u, 0);
          if (a != 50) {
            const d = (a < 50 ? -1 : 1) * s;
            c.beginPath();
            c.moveTo(d * 2.7 * u, -0.75 * u);
            c.lineTo(d * 2.7 * u, -0.15 * u);
            c.lineTo(d * 3.5 * u, -0.45 * u);
            c.fill();
          }
          c.restore();
        });
      }
      c.globalAlpha = 0.1;
      for (let i = 0; i < (w * h) / 150; i++) {
        c.fillStyle = rnd() < 0.5 ? "#0c3517" : "#7fc07a";
        c.fillRect(rnd() * w, rnd() * h, 1.5, 2 + rnd() * 3);
      }
      c.globalAlpha = 1;
    });
  };
  const rr = (hx, hz, r, n) => {
    const o = [];
    [
      [1, 1],
      [-1, 1],
      [-1, -1],
      [1, -1],
    ].forEach(([a, b], q) => {
      for (let i = 0; i <= n; i++) {
        const t = (q + i / n) * 1.5708;
        o.push([
          a * (hx - r) + Math.cos(t) * r,
          b * (hz - r) + Math.sin(t) * r,
          Math.cos(t),
          Math.sin(t),
        ]);
      }
    });
    o.push(o[0]);
    return o;
  };
  const sweep = (path, a, b, rep, vr) => {
    const p = [],
      uv = [],
      ix = [];
    let L = 0;
    path.forEach((q, i) => {
      if (i) L += Math.hypot(q[0] - path[i - 1][0], q[1] - path[i - 1][1]);
      for (const [e, v] of [
        [a, 0],
        [b, vr || 1],
      ]) {
        p.push(q[0] + q[2] * e[0], e[1], q[1] + q[3] * e[0]);
        uv.push(L / rep, v);
      }
      if (i) {
        const k = i * 2;
        ix.push(k - 2, k - 1, k, k, k - 1, k + 1);
      }
    });
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(p, 3));
    g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    g.setIndex(ix);
    g.computeVertexNormals();
    return g;
  };
  const bowl = (home) => {
    const g = new THREE.Group(),
      H = col(home),
      path = rr(39, 72, 20, 10),
      add = (geo, m) => {
        const o = new THREE.Mesh(geo, m);
        g.add(o);
        return o;
      };
    const crowd = (k) => {
      const t = tex(1024, 512, (c, w, h) => {
        c.fillStyle = "#0d1016";
        c.fillRect(0, 0, w, h);
        const P = [H[0], H[0], H[0], H[1], "#e9e6df", "#22262e", "#8d949c", "#3a4250", "#b9433b"],
          s = ["#c99a78", "#8d5a3b", "#5f3a26", "#e0b592"];
        for (let y = 0; y < 16; y++) {
          c.fillStyle = "#1b2028";
          c.fillRect(0, y * 32 + 27, w, 5);
          for (let x = 0; x < 46; x++) {
            if (rnd() < 0.06) continue;
            const X = x * 22.26 + rnd() * 6,
              Y = y * 32 + rnd() * 4;
            c.globalAlpha = 0.6 + rnd() * 0.4;
            c.fillStyle = P[Math.floor(rnd() * P.length)];
            c.beginPath();
            c.roundRect(X, Y + 10, 16, 20, 5);
            c.fill();
            if (rnd() < 0.16) c.fillRect(X - 1, Y - 3, 4, 16);
            c.fillStyle = s[Math.floor(rnd() * 4)];
            c.beginPath();
            c.arc(X + 8, Y + 6, 5, 0, 7);
            c.fill();
          }
        }
        c.globalAlpha = 1;
      });
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      return new THREE.MeshBasicMaterial({
        map: t,
        color: new THREE.Color(k, k, k * 1.05),
        side: THREE.DoubleSide,
      });
    };
    add(sweep(path, [0, 0], [0, 1.3], 10), M(H[0], { side: THREE.DoubleSide, roughness: 0.6 }));
    const c1 = crowd(0.62),
      c2 = crowd(0.42);
    add(sweep(path, [0.4, 1.3], [24, 13], 26, 1.35), c1);
    add(sweep(path, [24, 13], [24, 17.6], 10), M("#1c222b", { side: THREE.DoubleSide }));
    const led = tex(2048, 64, (c, w, h) => {
      c.fillStyle = "#05070b";
      c.fillRect(0, 0, w, h);
      c.font = `700 46px ${FN}`;
      c.textBaseline = "middle";
      let x = 20;
      for (let i = 0; x < w - 200; i++) {
        c.fillStyle = i % 2 ? "#fff" : H[1] == "#111" ? "#fff" : H[1];
        const s = i % 2 ? "MAKE SOME NOISE" : CITY[home] || home;
        c.fillText(s, x, 34);
        x += c.measureText(s).width + 90;
      }
    });
    led.wrapS = THREE.RepeatWrapping;
    add(
      sweep(path, [23.6, 14], [23.6, 16.4], 62),
      new THREE.MeshBasicMaterial({ map: led, side: THREE.DoubleSide, color: "#bbb" }),
    );
    add(sweep(path, [21, 17.6], [46, 38], 26, 1.5), c2);
    add(sweep(path, [46, 38], [46, 47], 10), M("#11161e", { side: THREE.DoubleSide }));
    add(
      sweep(path, [30, 46], [48, 48], 10),
      M("#1d242e", { side: THREE.DoubleSide, roughness: 1 }),
    );
    add(
      sweep(path, [30, 45.2], [30, 46.8], 10),
      new THREE.MeshBasicMaterial({ color: "#cfe0f2", side: THREE.DoubleSide }),
    );
    const gl = tex(128, 128, (c) => {
        const r = c.createRadialGradient(64, 64, 2, 64, 64, 64);
        r.addColorStop(0, "#fff");
        r.addColorStop(0.18, "#e6f1ffcc");
        r.addColorStop(0.5, "#a9c8ff2a");
        r.addColorStop(1, "#0000");
        c.fillStyle = r;
        c.fillRect(0, 0, 128, 128);
      }),
      gm = new THREE.SpriteMaterial({
        map: gl,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        transparent: true,
        fog: false,
        opacity: 0.8,
      });
    for (let i = 0; i < path.length - 1; i += 1) {
      const q = path[i];
      if (i % 3) continue;
      const s = new THREE.Sprite(gm);
      s.scale.set(17, 17, 1);
      s.position.set(q[0] + q[2] * 30, 44.6, q[1] + q[3] * 30);
      g.add(s);
    }
    for (const x of [-1, 1])
      for (let z = -45; z <= 45; z += 18) {
        const s = new THREE.Sprite(gm);
        s.scale.set(17, 17, 1);
        s.position.set(x * 69, 44.6, z);
        g.add(s);
      }
    // people on the sidelines
    const join = (l) => {
        const p = [],
          n = [],
          x = [];
        l.forEach(([q, a, b, c]) => {
          q.translate(a, b, c);
          const o = p.length / 3;
          p.push(...q.attributes.position.array);
          n.push(...q.attributes.normal.array);
          x.push(...[...q.index.array].map((v) => v + o));
        });
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.Float32BufferAttribute(p, 3));
        g.setAttribute("normal", new THREE.Float32BufferAttribute(n, 3));
        g.setIndex(x);
        return g;
      },
      CC = (r, l) => new THREE.CapsuleGeometry(r, l, 2, 7),
      body = join([
        [CC(0.25, 0.42), 0, 1.42, 0],
        [CC(0.085, 0.5), -0.33, 1.36, 0.04],
        [CC(0.085, 0.5), 0.33, 1.36, 0.04],
      ]),
      legs = join([
        [CC(0.125, 0.72), -0.14, 0.5, 0],
        [CC(0.125, 0.72), 0.14, 0.5, 0.05],
      ]),
      hd = new THREE.SphereGeometry(0.17, 10, 8),
      n = 84,
      b = new THREE.InstancedMesh(body, M("#fff", { roughness: 0.9 }), n),
      e = new THREE.InstancedMesh(hd, M("#fff"), n),
      lg = new THREE.InstancedMesh(legs, M("#1c2027", { roughness: 0.95 }), n),
      m = new THREE.Matrix4(),
      k = new THREE.Color();
    for (let i = 0; i < n; i++) {
      const s = i % 2 ? 1 : -1,
        z = (Math.floor(i / 2) / 42 - 0.5) * 58 + rnd() * 1.2,
        x = s * (31.2 + rnd() * 2.6);
      m.makeRotationY(-s * 1.57 + rnd() - 0.5);
      m.setPosition(x, 0, z);
      b.setMatrixAt(i, m);
      lg.setMatrixAt(i, m);
      m.setPosition(x, 2.02, z);
      e.setMatrixAt(i, m);
      b.setColorAt(
        i,
        k.set(
          rnd() < 0.55
            ? s > 0
              ? H[0]
              : "#eceae4"
            : ["#23272f", "#6d747d", "#101318"][Math.floor(rnd() * 3)],
        ),
      );
      e.setColorAt(
        i,
        k.set(rnd() < 0.4 ? "#dcdcdc" : ["#c99a78", "#8d5a3b", "#5f3a26"][Math.floor(rnd() * 3)]),
      );
    }
    b.castShadow = true;
    g.add(b, e, lg);
    return g;
  };
  const free = (o) =>
    o.traverse((x) => {
      if (x.geometry && x.geometry != GEO) x.geometry.dispose();
      [].concat(x.material || []).forEach((m) => {
        if (m == man.sm) return;
        ["map"].forEach((k) => m[k] && m[k].dispose());
        m.dispose();
      });
      x.skeleton && x.skeleton.dispose();
    });
  let homeT = "",
    fk = "";
  const build = () => {
    if (G3) {
      sc.remove(G3);
      free(G3);
    }
    G3 = new THREE.Group();
    sc.add(G3);
    sd = 7;
    const c = Z(O.y - 50),
      h = O.home || names2[1];
    if (h != homeT) {
      if (ST) {
        sc.remove(ST);
        free(ST);
      }
      ST = bowl(h);
      sc.add(ST);
      homeT = h;
    }
    ST.position.z = c;
    const k = names2.join() + small();
    if (k != fk) {
      if (build.f) {
        sc.remove(build.f);
        build.f.material.map.dispose();
        build.f.material.dispose();
      }
      const m = M("#fff", {
        map: turf(...names2),
        bumpMap: build.g,
        bumpScale: 2.2,
        roughness: 0.95,
      });
      build.f = new THREE.Mesh(new THREE.PlaneGeometry(53.3, 120), m);
      build.f.rotation.x = -1.5708;
      build.f.receiveShadow = true;
      sc.add(build.f);
      fk = k;
    }
    build.f.position.set(0, 0, c);
    build.a.position.z = c;
    const ln = (x, k, w, y) => {
      const o = new THREE.Mesh(
        new THREE.PlaneGeometry(53.3, w),
        new THREE.MeshBasicMaterial({
          color: k,
          transparent: true,
          opacity: 0.8,
          depthWrite: false,
        }),
      );
      o.rotation.x = -1.5708;
      o.position.set(0, y, Z(x));
      G3.add(o);
    };
    ln(0, "#2a78ff", 0.26, 0.02);
    if (O.yd < O.y) ln(O.yd, "#ffd800", 0.26, 0.02);
    const ym = M("#ffd21f", { roughness: 0.35, metalness: 0.1 });
    [
      [O.y + 10, 1],
      [O.y - 110, -1],
    ].forEach(([x, d]) => {
      const z = Z(x),
        q = (r, l, a, b, rz, dz = 0) => {
          const o = new THREE.Mesh(new THREE.CylinderGeometry(r, r, l, 12), ym);
          o.position.set(a, b, z + dz);
          o.rotation.z = rz || 0;
          o.castShadow = true;
          G3.add(o);
          return o;
        };
      q(0.17, 2.9, 0, 1.45, 0, -2 * d);
      const e = q(0.17, 2.3, 0, 3.05, 0, -1 * d);
      e.rotation.x = 1.5708 + d * 0.32;
      q(0.13, 6.2, 0, 3.4, 1.5708);
      q(0.1, 11.6, -3.05, 9.2);
      q(0.1, 11.6, 3.05, 9.2);
      const pad = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.42, 2.1, 14), M(col(h)[0]));
      pad.position.set(0, 1.05, z - 2 * d);
      G3.add(pad);
      [-26.65, 26.65].forEach((a) =>
        [x - 10 * d, x].forEach((v) => {
          const o = new THREE.Mesh(
            new THREE.BoxGeometry(0.18, 0.5, 0.18),
            new THREE.MeshBasicMaterial({ color: "#ff7a1a" }),
          );
          o.position.set(a, 0.25, Z(v));
          G3.add(o);
        }),
      );
    });
    men = P.map((p) => {
      const g = man(p, names2[p.s ? 0 : 1]);
      G3.add(g);
      return g;
    });
    const prof = [];
    for (let i = 0; i <= 14; i++) {
      const a = -1 + i / 7;
      prof.push(new THREE.Vector2(0.5 * Math.pow(1 - a * a, 0.72) * 0.36 + 0.002, a * 0.3));
    }
    bm = new THREE.Group();
    const lg = new THREE.Mesh(
      new THREE.LatheGeometry(prof, 16),
      M("#7b3f1c", {
        roughness: 0.55,
        map: tex(64, 64, (c) => {
          c.fillStyle = "#fff";
          c.fillRect(0, 0, 64, 64);
          c.fillStyle = "#3a1c0b";
          for (let i = 0; i < 90; i++) c.fillRect(rnd() * 64, rnd() * 64, 1, 1);
        }),
      }),
    );
    lg.castShadow = true;
    const lc = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.2, 0.03), M("#fff"));
    lc.position.x = 0.175;
    bm.add(lg, lc);
    bm.scale.setScalar(1.15);
    G3.add(bm);
  };
  const init3 = () => {
    if (!window.THREE || !window.PLAYER) return;
    try {
      R3 = new THREE.WebGLRenderer({
        canvas: cv,
        antialias: true,
        powerPreference: "high-performance",
      });
    } catch (e) {
      R3 = null;
      return;
    }
    R3.shadowMap.enabled = true;
    R3.shadowMap.type = THREE.PCFSoftShadowMap;
    R3.toneMapping = THREE.ACESFilmicToneMapping;
    R3.toneMappingExposure = 0.92;
    initP();
    sc = new THREE.Scene();
    sc.background = new THREE.Color("#070b14");
    sc.fog = new THREE.Fog("#0d1523", 70, 240);
    cam = new THREE.PerspectiveCamera(46, 2, 0.1, 500);
    // reflections: a dark bowl with bright light banks
    {
      const e = new THREE.Scene(),
        b = new THREE.Mesh(
          new THREE.SphereGeometry(50, 24, 12),
          new THREE.MeshBasicMaterial({
            side: THREE.BackSide,
            map: tex(8, 128, (c, w, h) => {
              const g = c.createLinearGradient(0, 0, 0, h);
              g.addColorStop(0, "#101a2c");
              g.addColorStop(0.45, "#3c4658");
              g.addColorStop(0.52, "#2c4a34");
              g.addColorStop(1, "#2f6b3c");
              c.fillStyle = g;
              c.fillRect(0, 0, w, h);
            }),
          }),
        );
      e.add(b);
      for (let i = 0; i < 10; i++) {
        const a = (i / 10) * 6.283,
          o = new THREE.Mesh(
            new THREE.PlaneGeometry(13, 4),
            new THREE.MeshBasicMaterial({
              color: new THREE.Color(9, 9.4, 10),
              side: THREE.DoubleSide,
            }),
          );
        o.position.set(Math.cos(a) * 38, 25, Math.sin(a) * 38);
        o.lookAt(0, 0, 0);
        e.add(o);
      }
      const pm = new THREE.PMREMGenerator(R3);
      sc.environment = pm.fromScene(e, 0.02).texture;
      pm.dispose();
    }
    sc.add(new THREE.HemisphereLight("#dfe9ff", "#2b4a34", 0.5));
    key = new THREE.DirectionalLight("#fff3df", 2.6);
    key.castShadow = true;
    const s = key.shadow;
    s.mapSize.setScalar(small() ? 1024 : 2048);
    Object.assign(s.camera, { left: -31, right: 31, top: 34, bottom: -34, near: 5, far: 120 });
    s.bias = -0.0006;
    s.normalBias = 0.03;
    s.radius = 3;
    sc.add(key, key.target);
    [
      [-40, 30, -40, 0.75],
      [45, 28, 20, 0.5],
    ].forEach(([x, y, z, i]) => {
      const l = new THREE.DirectionalLight("#dbe8ff", i);
      l.position.set(x, y, z);
      sc.add(l);
    });
    build.g = tex(
      256,
      256,
      (c, w, h) => {
        c.fillStyle = "#777";
        c.fillRect(0, 0, w, h);
        for (let i = 0; i < 5200; i++) {
          const v = 60 + rnd() * 150;
          c.strokeStyle = `rgba(${v},${v},${v},.5)`;
          const x = rnd() * w,
            y = rnd() * h;
          c.beginPath();
          c.moveTo(x, y);
          c.lineTo(x + rnd() * 4 - 2, y - 3 - rnd() * 6);
          c.stroke();
        }
      },
      false,
    );
    build.g.wrapS = build.g.wrapT = THREE.RepeatWrapping;
    build.g.repeat.set(22, 50);
    build.a = new THREE.Group();
    const ap = new THREE.Mesh(new THREE.PlaneGeometry(90, 160), M("#1f5a2e", { roughness: 1 }));
    ap.rotation.x = -1.5708;
    ap.position.y = -0.05;
    ap.receiveShadow = true;
    const bd = new THREE.Mesh(new THREE.PlaneGeometry(57.3, 124), M("#e9ece6", { roughness: 0.9 }));
    bd.rotation.x = -1.5708;
    bd.position.y = -0.02;
    bd.receiveShadow = true;
    build.a.add(ap, bd);
    sc.add(build.a);
    document.fonts?.load(`700 40px ${FN}`).then(() => {
      fk = "";
      dirty = true;
      P.length && !S && draw(0);
    });
  };
  const V3 = (...a) => new THREE.Vector3(...a);
  const draw3 = (t) => {
    const w = cv.clientWidth,
      h = Math.round(cl(w * 0.56, 320, 620));
    if (cv.lw != w || cv.lh != h) {
      R3.setPixelRatio(Math.min(w < 560 ? 1.75 : 2, devicePixelRatio || 1));
      R3.setSize(w, h, false);
      cv.style.height = h + "px";
      cam.aspect = w / h;
      cv.lw = w;
      cv.lh = h;
    }
    const dt = cl(t - lt, 0, 0.1);
    lt = t;
    const b = at(ball.path, t);
    if (S && !S.tk) {
      const e = at(S.who.path, S.end);
      S.tk = P.filter((p) => (!p.s && !/dl/.test(p.k)) || (!p.s && S.who.k == "qb"))
        .map((p) => [Math.hypot(...at(p.path, S.end).map((v, i) => v - e[i])), p])
        .sort((a, c) => a[0] - c[0])
        .slice(0, 2)
        .filter((x) => x[0] < 3.2)
        .map((x) => x[1]);
    }
    P.forEach((p, i) => {
      const g = men[i],
        a = at(p.path, t),
        q = at(p.path, t + 0.06),
        dx = q[1] - a[1],
        dz = -(q[0] - a[0]),
        sp = t <= 0 ? 0 : Math.hypot(dx, dz) / 0.06;
      g.position.set(XX(a[1]), 0, Z(a[0]));
      const line = /ol|dl/.test(p.k),
        qb = p.k == "qb" && (!S || p != S.who);
      let tg = p.s ? 0 : Math.PI;
      if (qb && ball.fly && S && t > 0.5) {
        const e = at(ball.path, ball.fly[1]);
        tg = Math.atan2(-(XX(e[1]) - g.position.x), -(Z(e[0]) - g.position.z));
      } else if (sp > 0.8 && !line && !qb && !(t < 0.55 && !p.s)) tg = Math.atan2(-dx, -dz);
      let d = tg - g.h;
      d = Math.atan2(Math.sin(d), Math.cos(d));
      g.h += t <= 0 ? d : d * cl(dt * 11, 0, 1);
      g.rotation.y = g.h;
      const back = -Math.sin(g.h) * dx - Math.cos(g.h) * dz < 0;
      pose(p, g, t, sp, back, dt || 0.016);
      g.ring.visible = !!(S && p == S.who && t > (ball.fly ? ball.fly[0] : 0.6));
      if (g.tag) g.tag.visible = view != "low" || !!(S && t > 0 && p == S.who);
      if (g.tag) {
        const s = small() ? 0.2 : 0.15;
        g.tag.scale.set(s, s / 4, 1);
        g.tag.visible = g.tag.visible && (!small() || p.s);
      }
      if (draw3.plain) {
        g.ring.visible = false;
        if (g.tag) g.tag.visible = false;
      }
      g.updateMatrixWorld(true);
    });
    const hand = (p, tuck) => {
        const g = men[P.indexOf(p)],
          a = V3(),
          c = V3();
        g.bones[POSE.I.handR].getWorldPosition(a);
        g.bones[POSE.I.farmR].getWorldPosition(c);
        return tuck ? a.lerp(c, 0.3).add(V3(0, 0.1, 0)) : a.lerp(c, -0.32);
      },
      qp = P.find((p) => p.k == "qb"),
      ce = V3(XX(26.6) + 0.12, 0.22, Z(-0.35));
    let bp,
      rx = 1.5708,
      rz = 0;
    if (t <= 0) bp = ce;
    else if (t < 0.28) bp = ce.lerp(hand(qp), t / 0.28);
    else if (ball.fly && S && t >= ball.fly[0] && t < ball.fly[1]) {
      const k = (t - ball.fly[0]) / (ball.fly[1] - ball.fly[0]);
      if (!ball.h0) ball.h0 = hand(qp);
      const e = S.dead ? V3(XX(b[1]), 1.7, Z(b[0])) : null,
        E1 = at(ball.path, ball.fly[1]),
        to = V3(XX(E1[1]), 2.1, Z(E1[0])),
        d = ball.h0.distanceTo(to);
      bp = ball.h0.clone().lerp(to, k);
      bp.y += Math.sin(k * 3.1416) * d * 0.11;
      bm.lookAt(to.x, to.y + (0.5 - k) * d * 0.5, to.z);
      bm.rotateX(1.5708);
      bm.rotateY(t * 50);
      rx = null;
    } else if (ball.fly && S && S.dead && t >= ball.fly[1]) {
      const u = t - ball.fly[1];
      bp = V3(XX(b[1]) + u * 1.5, Math.max(0.17, 2 - u * u * 9), Z(b[0]) - u * 2);
      rx = u * 9;
    } else if (S && S.loose && t > S.end - 0.6) {
      if (!ball.l0) ball.l0 = bm.position.clone();
      const u = t - S.end + 0.6;
      bp = V3(
        ball.l0.x + u * 2.2,
        Math.max(
          0.17,
          ball.l0.y + u * 1.5 - u * u * 9 + (u > 0.62 ? Math.abs(Math.sin(u * 9)) * 0.25 : 0),
        ),
        ball.l0.z - u * 1.2,
      );
      rx = u * 11;
      rz = u * 4;
    } else {
      const hold =
        t > 0.28 && S
          ? P.filter((p) => p.s && p.k != "ol")
              .map((p) => {
                const a = at(p.path, t);
                return [Math.hypot(a[0] - b[0], a[1] - b[1]), p];
              })
              .sort((a, c) => a[0] - c[0])[0][1]
          : qp;
      const who = ball.fly && t >= ball.fly[1] ? S.who : hold;
      bp = hand(who, who.k != "qb" || !ball.fly);
      rx = 1.2;
      rz = men[P.indexOf(who)].h;
    }
    bm.position.copy(bp);
    if (rx != null) bm.rotation.set(rx, rz, 0);
    const x3 = XX(b[1]),
      z3 = Z(b[0]),
      nar = w < 560,
      fz = t <= 0 ? -5 : z3;
    key.position.set(x3 * 0.3 - 24, 46, fz + 20);
    key.target.position.set(x3 * 0.3, 0, fz - 3);
    const V = {
        back: [
          [x3 * 0.25, nar ? 14 : 10.5, z3 + (nar ? 30 : 25)],
          [x3 * 0.45, 0.6, z3 - (nar ? 9 : 8)],
          nar ? 57 : 46,
        ],
        side: [[-34, 9.5, z3 + 1], [0, 0.6, z3 - 3], 40],
        top: [[0, nar ? 50 : 42, z3 + 4], [0, 0, z3 - 6], 46],
        low: [
          [x3 * 0.92 + (t > 0 ? 1.2 : 2.2), 3.1, z3 + (t > 0 ? 8.5 : 12)],
          [x3 * 0.95, 1.5, z3 - 9],
          52,
        ],
        tv: [[-46, 20, -4], [0, 0.5, -4 + (z3 + 4) * 0.5], 30],
      }[view],
      tp = V3(...V[0]),
      tt = V3(...V[1]);
    if (cam.fov != V[2] || cam.la != cam.aspect) {
      cam.fov = V[2];
      cam.la = cam.aspect;
      cam.updateProjectionMatrix();
    }
    if (!camP || t == 0 || still) {
      camP = tp;
      camT = tt;
    } else {
      const k = cl(dt * 5, 0.02, 1);
      camP.lerp(tp, k);
      camT.lerp(tt, k);
    }
    cam.position.copy(camP);
    cam.lookAt(camT);
    if (!STEP) R3.render(sc, cam);
  };
  const draw = (t) => {
    if (R3) {
      if (t == 0 && dirty) {
        build();
        draws();
        dirty = false;
      }
      if (G3.plan) G3.plan.visible = t <= 0 && !S;
      draw3(t);
      return;
    }
    flat(t);
  };
  let dirty = true,
    lastT = 0;
  return {
    mount(c) {
      cv = c;
      init3();
      if (!R3) cx = c.getContext("2d");
      new ResizeObserver(() => P.length && draw(S ? S.end : 0)).observe(c);
    },
    view(v) {
      view = v;
      camP = null;
      P.length && draw(S ? S.end : 0);
    },
    setup(...a) {
      cancelAnimationFrame(raf);
      plan = {};
      setup(...a);
    },
    plan(rows) {
      plan = rows;
      if (G3) draws();
      P.length && !S && draw(0);
    },
    run(...a) {
      plan = {};
      ball = { path: ball.path };
      S = null;
      run(...a);
    },
    show(t) {
      draw(t);
    },
    step(t) {
      STEP = true;
      draw(t);
      STEP = false;
    },
    plain(v) {
      draw3.plain = v;
    },
    where() {
      const w = cv.clientWidth,
        h = cv.clientHeight,
        f = (v) => {
          const q = v.clone().project(cam);
          return [((q.x + 1) / 2) * w, ((1 - q.y) / 2) * h];
        };
      const players = P.map((p, i) => {
        const g = men[i].position;
        return {
          n: p.n,
          j: p.j,
          o: p.s,
          k: p.k,
          feet: f(g.clone()),
          head: f(g.clone().setY(2.6)),
          yards: [-g.z, g.x],
        };
      });
      return { players, ball: f(bm.position), thrown: ball.fly || null, to: S && S.who && S.who.n };
    },
  };
})();
