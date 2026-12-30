{
  const $ = (i) => document.getElementById(i),
    E = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => "&#" + c.charCodeAt() + ";"),
    post = (u, d) =>
      fetch(u, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(d),
      }).then(tick);
  let G = null,
    raw = "",
    fk = "",
    ok = "",
    sc = null,
    busyUntil = 0;
  const pass = (a) => a > 1 && a < 5,
    ord = ["", "1st", "2nd", "3rd", "4th"],
    sg = (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(2);
  const CU = [
    ["Shotgun", { shotgun: 1, under: 0 }],
    ["Under center", { shotgun: 0, under: 1 }],
    ["No huddle", { no_huddle: 1 }],
    ["Motion", { mot: 1 }],
    ["Empty backfield", { bf: 0 }],
    ["6 in the box", { box: 6 }],
    ["7 in the box", { box: 7 }],
    ["8 in the box", { box: 8 }],
  ];
  const on = (c) => Object.entries(c).every(([k, v]) => G.cue[k] === v);
  const bar = (v) => {
    const w = Math.min(50, Math.abs(v) * 50);
    return `<span class="z"><i style="width:${w}%;left:${v < 0 ? 50 - w : 50}%"></i></span>`;
  };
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
  const simst = () => {
    const v = G.sim[sc];
    document
      .querySelectorAll("#opts button")
      .forEach((b) => b.setAttribute("aria-pressed", b.dataset.c == sc));
    $("bad").textContent = bad(v);
    $("sims").innerHTML = v
      ? [
          [v.m, "yards on average"],
          [v.f + "%", "reach a first down or score"],
          [v.t + "%", "score a touchdown"],
          [v.x + "%", "turn it over"],
        ]
          .map((x) => `<div><b>${x[0]}</b>${x[1]}</div>`)
          .join("")
      : "";
  };
  const form = () => {
    const n = G.now,
      g = Object.fromEntries(Object.entries(G.guard).map(([r, d]) => [r, d[0]]));
    Field.setup(G.L, n.o, n.d, { y: n.y, yd: n.yd, guard: g, man: G.cov != "zone", home: G.home });
  };
  const draw = () => {
    const n = G.now;
    $("sc").textContent = n
      ? `${n.o} ${n.s[0]}, ${n.d} ${n.s[1]}. ${n.q > 4 ? "Overtime" : "Quarter " + n.q}, ${n.t}`
      : `${G.away} at ${G.home}`;
    $("st").textContent = G.err || (G.at ? `${G.replay ? "Replay" : "Live"}, updated ${G.at}` : "");
    $("cues").innerHTML = CU.map(
      ([l, c], i) => `<button data-i="${i}" aria-pressed="${on(c)}">${l}</button>`,
    ).join("");
    $("heard").innerHTML =
      G.heard
        .slice()
        .reverse()
        .map(
          (h) => `<li><b>${h[1].length ? E(h[1].join(", ")) : "Nothing to use"}</b>${E(h[0])}</li>`,
        )
        .join("") || "<li>Nothing heard yet.</li>";
    $("hurt").hidden = !G.maybe.length;
    $("hurt").innerHTML = G.maybe
      .map(
        ([t, p]) =>
          `<div>${E(p)} (${t}) may be hurt.<button data-t="${t}" data-p="${E(p)}" data-o="1">Mark out</button><button data-t="${t}" data-p="${E(p)}">Still in</button></div>`,
      )
      .join("");
    $("cost").textContent = (G.cost ? `About $${G.cost.toFixed(2)} so far. ` : "") + G.eye;
    if (stream) $("cap").textContent = note || G.ear || "Sharing";
    const S = G.log
      .filter((x) => pass(x.pr) || x.pr < 2)
      .filter((x) => !/Field goal|Punt/.test(x.kind));
    $("tally").textContent = G.log.length
      ? `Run or pass right on ${S.filter((x) => x.xp > 0.5 == (x.kind == "Pass")).length} of ${S.length}. The feed doesn't say which passes were play-action or screens.`
      : "No plays yet.";
    $("log").innerHTML =
      "<tr><th>What happened</th><th>Predicted</th><th>Optimal</th><th>Points</th></tr>" +
      G.log
        .slice(-12)
        .reverse()
        .map(
          (x) =>
            `<tr><td>${x.o}, ${ord[x.dn]} and ${x.yd}. ${E(x.x)}</td><td>${G.calls[x.pr]}</td><td>${G.calls[x.op]}</td><td>${sg(x.e)}</td></tr>`,
        )
        .join("");
    $("sit").textContent = n
      ? `${ord[n.dn]} and ${n.yd >= n.y ? "goal" : n.yd} at ${n.y == 50 ? "midfield" : (n.y > 50 ? n.o : n.d) + " " + (n.y > 50 ? 100 - n.y : n.y)}`
      : "Between drives";
    $("ctx").textContent = n
      ? `${n.o} has the ball${G.P[n.o].qb ? ", " + G.P[n.o].qb + " at quarterback" : ""}.`
      : "The next call appears when the feed has a new situation.";
    if (!n) {
      $("pc").textContent = $("oc").textContent = "Waiting";
      $("pp").textContent = $("op").textContent = "";
      $("go").disabled = true;
      return;
    }
    $("go").disabled = false;
    $("pc").textContent = G.calls[n.pr];
    $("pp").textContent =
      `${Math.round(n.p[n.pr])}% likely. ${n.dn < 4 ? Math.round(n.xp * 100) + "% pass overall" : ""}`;
    $("oc").textContent = G.calls[n.op];
    $("op").textContent =
      `${sg(n.v[n.op])} expected points${n.op == n.pr ? ", same as the prediction" : ", against " + sg(n.v[n.pr]) + " for the predicted call"}`;
    $("warn").textContent = n.late
      ? "Under five minutes left: expected points ignore the clock and score, so the optimal call is less reliable here."
      : "";
    $("sheet").innerHTML =
      '<div class="row"><span>Call</span><span>Chance they call it</span><span>Expected points added</span></div>' +
      G.calls
        .map((c, j) =>
          n.p[j] < 1 && !n.k[j]
            ? ""
            : `<div class="row ${j == n.pr ? "P" : ""} ${j == n.op ? "O" : ""}"><b>${c}</b><span class="m a"><i style="width:${n.p[j]}%"></i>${Math.round(n.p[j])}%</span><span class="m o">${n.k[j] ? bar(n.v[j]) + sg(n.v[j]) : '<span class="off">Too rare here to rate</span>'}</span></div>`,
        )
        .join("");
    const o = [n.dn, n.yd, n.y, n.o, n.k].join();
    if (o != ok) {
      ok = o;
      const c = Object.keys(G.sim);
      sc = G.sim[n.op] ? n.op : c[0];
      $("opts").innerHTML = c.map((x) => `<button data-c="${x}">${G.calls[x]}</button>`).join("");
      $("simt").textContent = "";
      busyUntil = 0;
    }
    simst();
    const f = JSON.stringify([o, G.guard, G.cov, G.L[n.o], G.L[n.d]]);
    if (f != fk && Date.now() > busyUntil) {
      fk = f;
      form();
    }
    const man = G.cov != "zone",
      O = G.L[n.o],
      D = [...G.L[n.d].cb, ...G.L[n.d].s, ...G.L[n.d].lb],
      r = [...O.wr, ...O.te, ...O.rb].map((z) => {
        const g = G.guard[z[0]] || ["", ""],
          d = D.find((x) => x[0] == g[0]),
          e = man ? (d ? d[4].e : 0) : z[4].e;
        return { z, d, e, t: z[4].b + e, w: g[1] };
      }),
      b = r.slice().sort((a, c) => c.t - a.t)[0];
    $("best").textContent =
      (G.cov ? "" : "Coverage not known, assuming man. ") +
      (b ? "Best target: " + b.z[0] + (man && b.d ? " on " + b.d[0] : "") : "");
    document
      .querySelectorAll("#cov button")
      .forEach((x) => x.setAttribute("aria-pressed", x.dataset.m == G.cov));
    if (document.activeElement?.tagName != "SELECT")
      $("gt").innerHTML =
        `<tr><th>Receiver</th><th>${man ? "Guarded by" : "Nearest defender"}</th><th>Known from</th><th>Yards allowed per target</th><th>Edge</th><th>Expected points per target</th></tr>` +
        r
          .map(
            (q) =>
              `<tr><td>${E(q.z[0])}</td><td><select data-r="${E(q.z[0])}" aria-label="Defender on ${E(q.z[0])}">${q.d ? "" : "<option>Nobody</option>"}${D.map((x) => `<option${q.d == x ? " selected" : ""}>${E(x[0])}</option>`).join("")}</select></td><td>${q.w == "assumed" ? "Assumed" : q.w == "sound" ? "Commentary" : q.w == "video" ? "Picture" : "You"}</td><td>${q.d && q.d[4].a != null ? q.d[4].a + " (" + q.d[4].n + " targets)" : "Too few"}</td><td>${sg(q.e)}</td><td><b>${sg(q.t)}</b></td></tr>`,
          )
          .join("");
    const t = G.P[n.o],
      cnt = (q) => G.log.filter((x) => x.o == n.o && x.w == q);
    $("ph").textContent = n.o + " players";
    const tb = (r, h, l, f) =>
      `<tr><th>Player</th><th>${h}</th><th>${l}</th><th>Points</th><th>Tonight</th></tr>` +
      r
        .map(
          (q) =>
            `<tr><td>${E(q[0])}</td><td>${q[1] == null ? "Out" : q[1] + "%"}</td><td>${q[3]}%</td><td>${sg(q[2])}</td><td>${cnt(q[0]).filter(f).length}</td></tr>`,
        )
        .join("");
    $("rec").innerHTML = tb(t.rec, "Target share", "Caught", (x) => x.kind == "Pass");
    $("run").innerHTML = tb(t.run, "Carry share", "Success", (x) => /run/.test(x.kind));
    const N = {
        ol: "offensive line",
        rec: "receiver",
        rb: "running back",
        dl: "defensive line",
        lb: "linebacker",
        db: "defensive back",
        qb: "quarterback",
      },
      U = (q) => q.map((x) => `${x[0]} (${N[x[1]]})`).join(", ") || "none";
    $("out").textContent =
      `${n.o} offense: ${U(t.out.filter((x) => ["ol", "rec", "rb", "qb"].includes(x[1])))}. ${n.d} defense: ${U(G.P[n.d].out.filter((x) => ["dl", "lb", "db"].includes(x[1])))}.`;
  };
  const tick = () =>
    fetch("state")
      .then((r) => r.text())
      .then((t) => {
        if (t != raw) {
          raw = t;
          const s = JSON.parse(t);
          if (s.waiting) {
            $("st").textContent = "Waiting for the first formation to be read.";
            return;
          }
          G = s;
          draw();
        } else if (G && G.now && busyUntil && Date.now() > busyUntil) {
          busyUntil = 0;
          draw();
        }
      })
      .catch(() => ($("st").textContent = "The app has stopped. Start it again to continue."));
  $("cues").onclick = (e) => {
    const b = e.target.closest("button");
    if (b) {
      const c = CU[b.dataset.i][1],
        o = on(c);
      post("cue", o ? Object.fromEntries(Object.keys(c).map((k) => [k, null])) : c);
    }
  };
  $("hurt").onclick = (e) => {
    const b = e.target.closest("button");
    if (b) post("player", { team: b.dataset.t, name: b.dataset.p, out: !!b.dataset.o });
  };
  $("cov").onclick = (e) => {
    const b = e.target.closest("button");
    if (b) post("cov", { v: G.cov == b.dataset.m ? null : b.dataset.m });
  };
  $("gt").onchange = (e) => {
    const s = e.target;
    s.blur();
    post("guard", { r: s.dataset.r, d: s.value });
  };
  $("tf").onsubmit = (e) => {
    e.preventDefault();
    const t = $("tx").value.trim();
    if (t) post("say", { text: t });
    $("tx").value = "";
  };
  $("delay").onchange = (e) => post("delay", { s: +e.target.value || 0 });
  $("opts").onclick = (e) => {
    const b = e.target.closest("button");
    if (b) {
      sc = b.dataset.c;
      simst();
      form();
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
    if (!G.sim[sc]) return;
    const a = G.sim[sc].s,
      k = Math.floor((Math.random() * a.length) / 4) * 4,
      h = {};
    G.P[G.now.o].rec.forEach((r) => (h[r[0].replace(/^[^.]*\./, "")] = r[1] || 0));
    form();
    busyUntil = Date.now() + 9000;
    Field.run(+sc, a.slice(k, k + 4), h, G.routes, (t) => ($("simt").textContent = t + "."));
  };
  // Sound goes to this computer only. A frame goes out only when the box is ticked.
  let stream = null,
    ctx = null,
    T = null,
    note = "";
  const cv = document.createElement("canvas"),
    big = document.createElement("canvas");
  cv.width = 96;
  cv.height = 54;
  const c2 = cv.getContext("2d", { willReadFrequently: true });
  const halt = () => {
    stream?.getTracks().forEach((t) => t.stop());
    ctx?.close();
    clearInterval(T);
    stream = ctx = null;
    $("vid").hidden = $("stop").hidden = true;
    $("cap").textContent = "Stopped.";
  };
  $("stop").onclick = halt;
  const start = async (get) => {
    if (stream) halt();
    note = "";
    try {
      stream = await get();
    } catch (e) {
      $("cap").textContent =
        e.name == "NotAllowedError"
          ? "Sharing was cancelled."
          : "This browser could not share that. Chrome works best.";
      return;
    }
    const v = $("vid");
    v.srcObject = stream;
    v.hidden = $("stop").hidden = false;
    v.play();
    stream.getVideoTracks()[0]?.addEventListener("ended", halt);
    if (stream.getAudioTracks().length) {
      ctx = new AudioContext({ sampleRate: 16000 });
      const u = URL.createObjectURL(
        new Blob(
          [
            "registerProcessor('tap',class extends AudioWorkletProcessor{constructor(){super();this.b=new Int16Array(8000);this.n=0}process(i){const c=i[0];if(c.length)for(let k=0;k<c[0].length;k++){let s=0;for(const h of c)s+=h[k];this.b[this.n++]=Math.max(-1,Math.min(1,s/c.length))*32767;if(this.n==8000){this.port.postMessage(this.b.slice());this.n=0}}return true}})",
          ],
          { type: "text/javascript" },
        ),
      );
      await ctx.audioWorklet.addModule(u);
      const w = new AudioWorkletNode(ctx, "tap");
      w.port.onmessage = (e) =>
        fetch("audio", {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream" },
          body: e.data.buffer,
        }).catch(() => {});
      ctx.createMediaStreamSource(stream.clone()).connect(w);
    } else note = "No sound is being shared. Share a browser tab and turn on its audio.";
    let prev = null,
      calm = 0,
      moved = true,
      lastAt = 0,
      black = 0;
    T = setInterval(() => {
      if (!v.videoWidth) return;
      c2.drawImage(v, 0, 0, 96, 54);
      const d = c2.getImageData(0, 0, 96, 54).data;
      let g = 0,
        m = 0,
        l = 0;
      for (let i = 0; i < d.length; i += 4) {
        const [r, q, b] = [d[i], d[i + 1], d[i + 2]];
        l += r + q + b;
        if (q > r * 1.05 && q > b * 1.15 && q > 40) g++;
        if (prev) m += Math.abs(q - prev[i + 1]);
      }
      const N = d.length / 4;
      m /= N;
      l /= N * 3;
      black = l < 4 ? black + 1 : 0;
      if (black == 6)
        note =
          "The picture is black because the streaming app blocks sharing. Point a camera at the screen instead.";
      else if (!black && /^The picture/.test(note)) note = "";
      if (prev) {
        if (m > 5) {
          calm = 0;
          moved = true;
        } else calm++;
      }
      prev = d;
      if ($("eyes").checked && moved && calm >= 2 && g / N > 0.3 && Date.now() - lastAt > 12000) {
        moved = false;
        lastAt = Date.now();
        const s = Math.min(1, 1600 / v.videoWidth);
        big.width = v.videoWidth * s;
        big.height = v.videoHeight * s;
        big.getContext("2d").drawImage(v, 0, 0, big.width, big.height);
        big.toBlob(
          (b) =>
            fetch("frame", {
              method: "POST",
              headers: { "Content-Type": "application/octet-stream" },
              body: b,
            }).catch(() => {}),
          "image/jpeg",
          0.85,
        );
      }
    }, 600);
  };
  const au = { echoCancellation: false, noiseSuppression: false, autoGainControl: false };
  $("share").onclick = () =>
    start(() => navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 10 }, audio: au }));
  $("camb").onclick = () =>
    start(() =>
      navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: au,
      }),
    );
  Field.mount($("fld"));
  tick();
  setInterval(tick, 1000);
}
