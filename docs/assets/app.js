/* Chokepoint Monitor dashboard. Reads data/dashboard.json and data/lanes.json, written by
   `chokepoints dashboard` from the gold tables. No number on the page is hard-coded. */
(function () {
  "use strict";

  const WORLD = "https://cdn.jsdelivr.net/npm/world-atlas@2.0.2/countries-110m.json";
  const COLOR = {
    critical: "#dc3c3d", severe: "#f18a59", degraded: "#fbb315", surge: "#338ced",
    normal: "#7d8590", insufficient_data: "#3a414a",
  };
  const LANE_NORMAL = "#8c99a8";
  const CODE = { n: "normal", d: "degraded", s: "severe", c: "critical", u: "surge", x: "insufficient_data" };
  const LABEL = {
    critical: "Critical", severe: "Severe", degraded: "Degraded", surge: "Surge",
    normal: "Normal", insufficient_data: "No data",
  };
  const RANK = { critical: 0, severe: 1, degraded: 2, surge: 3, normal: 4, insufficient_data: 5 };
  const ALERT = new Set(["critical", "severe", "degraded", "surge"]);
  const EPISODE_LABEL = {
    ever_given: "Ever Given", panama_drought: "Panama drought", red_sea: "Red Sea", hormuz: "Hormuz",
  };
  const EDGE = {
    substitute: { label: "Gained (substitute)", fill: "#338ced" },
    "co-disrupted": { label: "Lost (co-disrupted)", fill: "#eb6263" },
    source: { label: "Source of the event", fill: "#eb6263" },
    none: { label: "No significant change", fill: "#4a525c" },
    confounded: { label: "Another episode at the same time", fill: "url(#hatch)" },
    untested: { label: "Not testable (too few clean placebo windows)", fill: "url(#dots)" },
  };

  const parse = d3.utcParse("%Y-%m-%d");
  const fmtDate = d3.utcFormat("%-d %b %Y");
  const fmtMonth = d3.utcFormat("%b %Y");
  const fmtInt = d3.format(",.0f");
  const pct = (r) => (r == null || !isFinite(r) ? "–" : `${fmtInt(r * 100)}%`);
  const pct1 = (r) => (r == null || !isFinite(r) ? "–" : `${d3.format(".1f")(r * 100)}%`);
  const signed = (r) => (r == null || !isFinite(r) ? "–" : `${r >= 1 ? "+" : ""}${fmtInt((r - 1) * 100)}%`);
  const short = (n) => n.replace("Strait of ", "").replace(/ (Strait|Canal|Channel|Passage)$/, "");
  const daysBetween = (a, b) => Math.round((parse(b) - parse(a)) / 864e5);

  // status icon: coloured disc with a white mark, so colour never carries the meaning alone
  function icon(status, size = 14) {
    const c = COLOR[status] || COLOR.normal;
    const marks = {
      critical: '<path d="M7 3.2v4.6" stroke="#fff" stroke-width="1.8" stroke-linecap="round"/><circle cx="7" cy="10.3" r="1" fill="#fff"/>',
      severe: '<path d="M4.2 5.2 7 8.2l2.8-3M4.2 7.6 7 10.6l2.8-3" stroke="#0b0b0b" stroke-width="1.4" fill="none" stroke-linecap="round" stroke-linejoin="round"/>',
      degraded: '<path d="M4.2 6 7 9l2.8-3" stroke="#0b0b0b" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>',
      surge: '<path d="M4.2 8.4 7 5.4l2.8 3" stroke="#fff" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>',
      normal: '<path d="M4.4 7.2 6.2 9l3.4-3.6" stroke="#fff" stroke-width="1.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/>',
      insufficient_data: '<path d="M4.5 7h5" stroke="#fff" stroke-width="1.5" stroke-linecap="round"/>',
    };
    return `<svg class="icon" width="${size}" height="${size}" viewBox="0 0 14 14" aria-hidden="true"><circle cx="7" cy="7" r="7" fill="${c}"/>${marks[status] || ""}</svg>`;
  }
  const chip = (s) => `<span class="chip">${icon(s, 12)}${LABEL[s] || s}</span>`;

  // tooltip
  const tip = document.getElementById("tip");
  function showTip(html, event) {
    tip.innerHTML = html;
    tip.hidden = false;
    const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
    let x = event.clientX + pad, y = event.clientY + pad;
    if (x + w > window.innerWidth - 8) x = event.clientX - w - pad;
    if (y + h > window.innerHeight - 8) y = event.clientY - h - pad;
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  }
  const hideTip = () => { tip.hidden = true; };
  const row = (k, v) => `<div class="r"><span>${k}</span><b>${v}</b></div>`;

  Promise.all([
    d3.json("data/dashboard.json"),
    d3.json("data/lanes.json").catch(() => []),
    d3.json(WORLD).catch(() => null),
  ]).then(([data, lanes, world]) => init(data, lanes, world))
    .catch((err) => { document.getElementById("lede").textContent = `Could not load the data: ${err}`; });

  function init(D, lanes, world) {
    const byName = new Map(D.chokepoints.map((c) => [c.name, c]));
    const weeks = D.weeks.map(parse);
    const last = weeks.length - 1;
    const statusAt = (name, w) => CODE[(D.series[name] || { status: "" }).status[w]] || "insufficient_data";
    const valueAt = (name, key, w) => (D.series[name] ? D.series[name][key][w] : null);
    const ratioAt = (name, w) => {
      const o = valueAt(name, "obs", w), e = valueAt(name, "exp", w);
      return o != null && e ? o / e : null;
    };

    header(D);
    kpis(D, byName);
    const map = buildMap(D, lanes, world, byName, statusAt, valueAt, ratioAt, weeks);
    timeline(D, weeks, map.update);
    map.update(last);
    corridorChart(D);
    networkChart(D);
    stories(D);
    explorer(D, weeks, statusAt, byName);
    model(D);
    document.getElementById("foot-source").innerHTML =
      `Data: ${D.meta.source.replace(/(https:\/\/\S+)/, '<a href="$1">$1</a>')}, snapshot of ${fmtDate(parse(D.meta.snapshot_date))}. ` +
      `${D.meta.metric}. Sea lanes: searoute shortest paths, for illustration.`;
  }

  // ---------------------------------------------------------------- header and KPI tiles
  function header(D) {
    const m = D.meta;
    document.getElementById("lede").innerHTML =
      `${D.kpis.monitored} maritime chokepoints, scored daily against their own seasonal normal. ` +
      `Data through <b>${fmtDate(parse(m.last_date))}</b> (IMF PortWatch publishes with a ${m.publication_lag_days}-day lag); ` +
      `model ${D.model.model} v${D.model.version}, health ${D.model.health}.`;
  }

  function kpis(D, byName) {
    const k = D.kpis;
    const since = (name) => {
      const s = (byName.get(name) || {}).spell;
      return s ? `in alert since ${fmtDate(parse(s.since))}` : "";
    };
    const tiles = [
      { label: "Bab el-Mandeb", status: (byName.get("Bab el-Mandeb Strait") || {}).status,
        value: pct(k.bab_el_mandeb), unit: "of normal", note: since("Bab el-Mandeb Strait") },
      { label: "Strait of Hormuz", status: (byName.get("Strait of Hormuz") || {}).status,
        value: pct(k.hormuz), unit: "of normal", note: since("Strait of Hormuz") },
      { label: "Rerouted around the Cape", status: "surge", value: pct(k.rerouted_share), unit: "of the loss",
        note: `90% interval ${pct(k.rerouted_p05)}–${pct(k.rerouted_p95)}` },
      { label: "Extra tonne-miles", status: null, value: k.tonne_miles_bn == null ? "–" : fmtInt(k.tonne_miles_bn),
        unit: "bn / year", note: D.tonne_miles ? `avg detour ${fmtInt(D.tonne_miles.mean_extra_nm)} nm per rerouted lane` : "" },
      { label: "Chokepoints in alert", status: null, value: fmtInt(k.below_normal), unit: "below normal",
        note: `${k.above_normal} above normal · ${k.monitored} monitored` },
    ];
    d3.select("#kpis").selectAll("div").data(tiles).join("div").attr("class", "kpi")
      .html((t) => `<div class="label">${t.status ? icon(t.status) : ""}${t.label}</div>` +
        `<div class="value">${t.value}<small>${t.unit}</small></div><div class="note">${t.note}</div>` +
        `<div class="bar" style="width:100%;background:${t.status ? COLOR[t.status] : "#2a313a"}"></div>`);
  }

  // ---------------------------------------------------------------- map
  function buildMap(D, lanes, world, byName, statusAt, valueAt, ratioAt, weeks) {
    const W = 960;
    const projection = d3.geoNaturalEarth1().rotate([-15, 0]).fitWidth(W, { type: "Sphere" });
    const top = projection([0, 78])[1], bottom = projection([0, -58])[1];
    const svg = d3.select("#map").attr("viewBox", `0 ${top} ${W} ${bottom - top}`);
    const path = d3.geoPath(projection);
    const defs = svg.append("defs");
    defs.append("clipPath").attr("id", "sphere-clip").append("path").attr("d", path({ type: "Sphere" }));
    const g = svg.append("g").attr("clip-path", "url(#sphere-clip)");
    g.append("path").attr("class", "graticule").attr("d", path(d3.geoGraticule10()));
    if (world) {
      g.append("path").attr("class", "land")
        .attr("d", path(topojson.feature(world, world.objects.countries)));
    }

    // lanes: ghost (the route), glow and animated flow; width = transit at the gate strait
    const gateMax = d3.max(lanes, (l) => (byName.get(l.gate) || {}).normal_kt || 0) || 1;
    const width = d3.scaleSqrt().domain([0, gateMax * 1.6]).range([0.6, 10]).clamp(true);
    const laneG = g.append("g");
    const laneSel = laneG.selectAll("g").data(lanes).join("g");
    laneSel.append("path").attr("class", "lane-ghost")
      .attr("d", (l) => path({ type: "LineString", coordinates: l.coordinates }));
    laneSel.append("path").attr("class", "lane-glow")
      .attr("d", (l) => path({ type: "LineString", coordinates: l.coordinates }));
    laneSel.append("path").attr("class", "lane")
      .attr("d", (l) => path({ type: "LineString", coordinates: l.coordinates }));
    laneSel.on("mousemove", (ev, l) => {
      const w = +document.getElementById("slider").value;
      showTip(`<div class="t">${l.label}</div>${row("Gate", l.gate)}` +
        `${row("Transit that week", `${fmtInt(valueAt(l.gate, "obs", w))} kt/day`)}` +
        `${row("Against normal", pct(ratioAt(l.gate, w)))}${row("Route length", `${fmtInt(l.nm)} nm`)}`, ev);
    }).on("mouseleave", hideTip);

    // chokepoints
    const pts = D.chokepoints.filter((c) => c.lon != null).map((c) => {
      const [x, y] = projection([c.lon, c.lat]);
      return { ...c, x, y };
    });
    const radius = d3.scaleSqrt().domain([0, d3.max(pts, (p) => p.normal_kt || 0)]).range([3, 12]);
    const cpG = g.append("g");
    const halo = cpG.selectAll("circle.halo").data(pts).join("circle").attr("class", "halo")
      .attr("cx", (p) => p.x).attr("cy", (p) => p.y).attr("r", (p) => radius(p.normal_kt || 0))
      .style("transform-origin", (p) => `${p.x}px ${p.y}px`).style("transform-box", "view-box");
    const dots = cpG.selectAll("circle.cp").data(pts).join("circle").attr("class", "cp")
      .attr("cx", (p) => p.x).attr("cy", (p) => p.y).attr("r", (p) => radius(p.normal_kt || 0));
    const labelG = g.append("g");

    dots.on("mousemove", (ev, p) => {
      const w = +document.getElementById("slider").value;
      const s = statusAt(p.name, w);
      const isNow = w === weeks.length - 1;
      let html = `<div class="t">${p.name}</div><div style="margin:2px 0 6px">${chip(s)}</div>` +
        row("Against normal", pct(ratioAt(p.name, w))) +
        row("Observed", `${fmtInt(valueAt(p.name, "obs", w))} kt/day`) +
        row("Normal", `${fmtInt(valueAt(p.name, "exp", w))} kt/day`);
      if (isNow && p.spell) html += row("In alert since", fmtDate(parse(p.spell.since)));
      if (p.alerts_per_year != null) html += row("Alerts per year*", p.alerts_per_year.toFixed(2));
      html += `<div class="r" style="margin-top:4px"><span>*outside known episodes · click for history</span></div>`;
      showTip(html, ev);
    }).on("mouseleave", hideTip).on("click", (ev, p) => selectExplorer(p.name));

    function placeLabels(items) {
      const placed = [];
      const boxes = pts.map((p) => {
        const r = radius(p.normal_kt || 0);
        return { x0: p.x - r, y0: p.y - r, x1: p.x + r, y1: p.y + r };
      });
      const overlaps = (b) => boxes.concat(placed).some((o) => !(b.x1 < o.x0 || b.x0 > o.x1 || b.y1 < o.y0 || b.y0 > o.y1));
      const out = [];
      for (const it of items) {
        const text = `${short(it.name)} ${it.pct}`;
        const w = text.length * 6.4, h = 13, r = radius(it.normal_kt || 0) + 4;
        const options = [
          { x: it.x + r, y: it.y + 4, anchor: "start", b: { x0: it.x + r, y0: it.y - 7, x1: it.x + r + w, y1: it.y + 6 } },
          { x: it.x - r, y: it.y + 4, anchor: "end", b: { x0: it.x - r - w, y0: it.y - 7, x1: it.x - r, y1: it.y + 6 } },
          { x: it.x, y: it.y - r - 3, anchor: "middle", b: { x0: it.x - w / 2, y0: it.y - r - h - 2, x1: it.x + w / 2, y1: it.y - r - 2 } },
          { x: it.x, y: it.y + r + 11, anchor: "middle", b: { x0: it.x - w / 2, y0: it.y + r, x1: it.x + w / 2, y1: it.y + r + h } },
        ];
        const ok = options.find((o) => !overlaps(o.b));
        if (ok) { placed.push(ok.b); out.push({ ...it, ...ok }); }
      }
      return out;
    }

    function update(w) {
      document.getElementById("week-date").textContent = fmtDate(weeks[w]);
      const st = new Map(pts.map((p) => [p.name, statusAt(p.name, w)]));
      dots.attr("fill", (p) => COLOR[st.get(p.name)]);
      halo.attr("stroke", (p) => COLOR[st.get(p.name)])
        .classed("on", (p) => st.get(p.name) === "critical")
        .attr("stroke-opacity", (p) => (st.get(p.name) === "critical" ? 0.9 : 0));
      laneSel.each(function (l) {
        const s = statusAt(l.gate, w), v = valueAt(l.gate, "obs", w) || 0;
        const c = s === "normal" || s === "insufficient_data" ? LANE_NORMAL : COLOR[s];
        d3.select(this).select(".lane").attr("stroke", c).attr("stroke-width", width(v));
        d3.select(this).select(".lane-glow").attr("stroke", c).attr("stroke-width", width(v) * 3);
      });
      const alerts = pts.filter((p) => ALERT.has(st.get(p.name)))
        .map((p) => ({ ...p, status: st.get(p.name), ratio: ratioAt(p.name, w), pct: pct(ratioAt(p.name, w)) }))
        .sort((a, b) => RANK[a.status] - RANK[b.status] || (b.normal_kt || 0) - (a.normal_kt || 0));
      const labels = placeLabels(alerts);
      const t = labelG.selectAll("text").data(labels, (d) => d.name).join("text").attr("class", "lbl")
        .attr("x", (d) => d.x).attr("y", (d) => d.y).attr("text-anchor", (d) => d.anchor);
      t.selectAll("tspan").remove();
      t.append("tspan").text((d) => `${short(d.name)} `);
      t.append("tspan").attr("class", "pct").attr("fill", (d) => COLOR[d.status]).text((d) => d.pct);
      weekList(alerts);
    }

    function weekList(alerts) {
      const down = alerts.filter((a) => a.status !== "surge").length;
      document.getElementById("week-count").textContent =
        `${down} below normal · ${alerts.length - down} above`;
      const ol = d3.select("#week-alerts");
      if (!alerts.length) {
        ol.html('<li class="empty">Every chokepoint within its normal band.</li>');
        return;
      }
      ol.selectAll("li").data(alerts, (d) => d.name).join("li")
        .attr("title", (d) => `${LABEL[d.status]}: open the full history`)
        .html((d) => `${icon(d.status)}<span>${d.name}</span><span class="pct" style="color:${COLOR[d.status]}">${d.pct}</span>`)
        .on("click", (ev, d) => selectExplorer(d.name));
    }

    const legend = d3.select("#legend");
    legend.html(["critical", "severe", "degraded", "surge", "normal"].map((s) =>
      `<span class="item">${icon(s, 12)}${LABEL[s]}${s === "surge" ? " (above normal)" : ""}</span>`).join("") +
      `<span class="item"><span class="ln" style="border-top-color:${LANE_NORMAL}"></span>Sea lane, width = transit at its gate strait</span>` +
      `<span class="item">Dot size = normal volume</span>`);
    return { update };
  }

  // ---------------------------------------------------------------- timeline
  function timeline(D, weeks, update) {
    const slider = document.getElementById("slider");
    const play = document.getElementById("play");
    slider.max = weeks.length - 1;
    slider.value = weeks.length - 1;
    slider.addEventListener("input", () => { stop(); update(+slider.value); });

    const idx = (day) => {
      const t = parse(day);
      const i = weeks.findIndex((w) => w >= t);
      return i < 0 ? weeks.length - 1 : i;
    };
    const seen = new Set();
    const events = D.episodes.filter((e) => !seen.has(e.name) && seen.add(e.name)).map((e) => {
      const long = !e.end || daysBetween(e.start, e.end) > 21;
      const jump = d3.utcFormat("%Y-%m-%d")(d3.utcDay.offset(parse(e.start), long ? 42 : 6));
      return { label: EPISODE_LABEL[e.name] || e.name, at: idx(e.start), jump: idx(jump) };
    });
    d3.select("#ticks").selectAll("button").data(events).join("button").attr("class", "evtick")
      .style("left", (e) => `${(e.at / (weeks.length - 1)) * 100}%`)
      .style("top", (e, i) => (i % 2 ? "0px" : "13px"))
      .text((e) => e.label)
      .on("click", (ev, e) => { stop(); slider.value = e.jump; update(e.jump); });

    let timer = null;
    function stop() { if (timer) { timer.stop(); timer = null; } play.textContent = "▶"; play.setAttribute("aria-label", "Play the timeline"); }
    play.addEventListener("click", () => {
      if (timer) { stop(); return; }
      let w = +slider.value >= weeks.length - 1 ? 0 : +slider.value;
      play.textContent = "❚❚";
      play.setAttribute("aria-label", "Pause the timeline");
      let lastT = 0;
      timer = d3.timer((t) => {
        if (t - lastT < 65) return;
        lastT = t;
        slider.value = w;
        update(w);
        if (++w > weeks.length - 1) stop();
      });
    });
  }

  // ---------------------------------------------------------------- generic time chart
  function timeChart(el, opts) {
    const node = document.querySelector(el);
    node.innerHTML = "";
    const W = node.clientWidth || 600, H = node.clientHeight || 300;
    const m = { top: 14, right: 16, bottom: opts.strip ? 38 : 26, left: 48 };
    const svg = d3.select(node).append("svg").attr("viewBox", `0 0 ${W} ${H}`);
    const x = d3.scaleUtc().domain(d3.extent(opts.dates)).range([m.left, W - m.right]);
    const yMax = opts.yMax || d3.max(opts.series.flatMap((s) => s.values.filter((v) => v != null))) * 1.08 || 1;
    const y = d3.scaleLinear().domain([0, yMax]).nice().range([H - m.bottom, m.top]);
    svg.append("g").attr("class", "gridline").attr("transform", `translate(${m.left},0)`)
      .call(d3.axisLeft(y).ticks(5).tickSize(-(W - m.left - m.right)).tickFormat(""));
    svg.append("g").attr("class", "axis").attr("transform", `translate(${m.left},0)`)
      .call(d3.axisLeft(y).ticks(5).tickFormat(opts.yFormat || d3.format("~s")));
    svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.bottom})`)
      .call(d3.axisBottom(x).ticks(Math.max(3, Math.floor(W / 110))).tickFormat(fmtMonth));
    svg.append("line").attr("class", "baseline-axis").attr("x1", m.left).attr("x2", W - m.right)
      .attr("y1", y(0)).attr("y2", y(0));
    if (opts.yLabel) {
      svg.append("text").attr("class", "axis").attr("x", m.left).attr("y", m.top - 4)
        .attr("fill", "#9c9c9c").attr("font-size", 11).text(opts.yLabel);
    }
    const ok = (v) => v != null && isFinite(v);
    const clipId = `clip-${el.replace(/[^a-z0-9]/gi, "")}`;
    svg.append("clipPath").attr("id", clipId).append("rect").attr("x", m.left).attr("y", m.top)
      .attr("width", W - m.left - m.right).attr("height", H - m.top - m.bottom);
    const plot = svg.append("g").attr("clip-path", `url(#${clipId})`);
    if (opts.band) {
      plot.append("path").attr("class", "bandarea").attr("d", d3.area()
        .defined((d, i) => ok(opts.band.lo[i]) && ok(opts.band.hi[i]))
        .x((d, i) => x(opts.dates[i])).y0((d, i) => y(Math.min(opts.band.lo[i], yMax)))
        .y1((d, i) => y(Math.min(opts.band.hi[i], yMax)))(opts.dates));
    }
    (opts.refs || []).forEach((r) => {
      svg.append("line").attr("x1", m.left).attr("x2", W - m.right).attr("y1", y(r.y)).attr("y2", y(r.y))
        .attr("stroke", "#474747").attr("stroke-dasharray", "2 3");
      svg.append("text").attr("x", W - m.right).attr("y", y(r.y) - 4).attr("text-anchor", "end")
        .attr("fill", "#9c9c9c").attr("font-size", 11).text(r.label);
    });
    opts.series.forEach((s) => {
      plot.append("path").attr("class", s.cls).attr("d", d3.line().defined(ok)
        .x((d, i) => x(opts.dates[i])).y((d) => y(Math.min(d, yMax)))(s.values));
    });
    const mxs = (opts.markers || []).map((mk) => x(mk.date));
    (opts.markers || []).forEach((mk, i) => {
      const xm = mxs[i];
      if (xm < m.left || xm > W - m.right) return;
      const gm = svg.append("g").attr("class", `marker ${mk.cls || ""}`);
      gm.append("line").attr("x1", xm).attr("x2", xm).attr("y1", m.top).attr("y2", H - m.bottom);
      const crowded = mxs.some((o, j) => j !== i && o > xm && o - xm < 160);
      const right = xm < W * 0.7 && !crowded;
      gm.append("text").attr("x", right ? xm + 5 : xm - 5).attr("y", m.top + 10 + i * 15)
        .attr("text-anchor", right ? "start" : "end").text(mk.label);
    });
    if (opts.strip) {
      const bw = Math.max(1, (W - m.left - m.right) / opts.dates.length);
      svg.append("g").selectAll("rect").data(opts.strip).join("rect")
        .attr("x", (d, i) => x(opts.dates[i]) - bw / 2).attr("y", H - 12).attr("width", bw + 0.5).attr("height", 8)
        .attr("fill", (s) => (s === "normal" ? "#262c33" : COLOR[s] || "#262c33"));
      svg.append("text").attr("x", m.left - 6).attr("y", H - 5).attr("text-anchor", "end")
        .attr("fill", "#9c9c9c").attr("font-size", 10).text("status");
    }
    // hover: crosshair + tooltip
    const cross = svg.append("line").attr("class", "crosshair").attr("y1", m.top).attr("y2", H - m.bottom).style("display", "none");
    const focus = svg.append("circle").attr("class", "dotfocus").attr("r", 4).style("display", "none");
    const main = opts.series[opts.series.length - 1];
    svg.append("rect").attr("x", m.left).attr("y", m.top).attr("width", W - m.left - m.right)
      .attr("height", H - m.top - m.bottom).attr("fill", "transparent")
      .on("mousemove", (ev) => {
        const [mx] = d3.pointer(ev);
        const i = Math.max(0, Math.min(opts.dates.length - 1, d3.bisectCenter(opts.dates.map(Number), +x.invert(mx))));
        const v = main.values[i];
        cross.style("display", null).attr("x1", x(opts.dates[i])).attr("x2", x(opts.dates[i]));
        if (ok(v)) focus.style("display", null).attr("cx", x(opts.dates[i])).attr("cy", y(Math.min(v, yMax)));
        showTip(opts.tip(i), ev);
      })
      .on("mouseleave", () => { cross.style("display", "none"); focus.style("display", "none"); hideTip(); });
  }

  // ---------------------------------------------------------------- corridor balance
  function corridorChart(D) {
    const c = D.corridor;
    if (!c || !c.dates) return;
    const start = D.episodes.find((e) => e.name === "red_sea");
    const keep = c.dates.map((d, i) => (start && d >= start.start ? i : -1)).filter((i) => i >= 0);
    const pick = (a) => keep.map((i) => a[i]);
    const dates = pick(c.dates).map(parse);
    const share = pick(c.share), lo = pick(c.p05), hi = pick(c.p95), lost = pick(c.lost_kt), rer = pick(c.rerouted_kt);
    const node = document.getElementById("corridor");
    const net = document.getElementById("network");
    const legendH = document.getElementById("network-legend").offsetHeight;
    const stacked = window.matchMedia("(max-width: 980px)").matches;
    node.style.height = `${stacked ? 300 : Math.max(300, net.clientHeight + legendH)}px`;
    timeChart("#corridor", {
      dates, yMax: Math.min(1.6, Math.max(1.05, d3.max(hi) || 1)), yFormat: d3.format(".0%"),
      band: { lo, hi }, series: [{ cls: "obs", values: share }],
      refs: [{ y: 1, label: "all of the loss" }],
      yMin: 0,
      tip: (i) => `<div class="t">Week ending ${fmtDate(dates[i])}</div>` +
        row("Rerouted share", pct(share[i])) + row("90% interval", `${pct(lo[i])}–${pct(hi[i])}`) +
        row("Lost at Bab el-Mandeb", `${fmtInt(lost[i])} kt/day`) + row("Extra at the Cape", `${fmtInt(rer[i])} kt/day`),
    });
  }

  // ---------------------------------------------------------------- network response
  function networkChart(D) {
    const events = Object.keys(D.network);
    if (!events.length) return;
    const names = { red_sea: "Red Sea", hormuz: "Hormuz" };
    d3.select("#net-switch").selectAll("button").data(events).join("button").attr("role", "tab")
      .text((e) => names[e] || e).on("click", (ev, e) => draw(e));
    draw(events[0]);

    function draw(event) {
      d3.select("#net-switch").selectAll("button").attr("aria-selected", (e) => String(e === event));
      const n = D.network[event];
      const nodes = n.nodes.filter((d) => d.ratio != null);
      const tested = nodes.filter((d) => ["substitute", "co-disrupted", "none"].includes(d.edge)).length;
      document.getElementById("net-sub").textContent =
        `Each strait against its own normal frozen at ${fmtDate(parse(n.anchor))}, growth-adjusted, over the first ` +
        `${Math.round(n.window_days / 7)} weeks. An edge needs a placebo p < 0.05 and at least a 5% change; with ` +
        `${tested} straits tested, about ${(tested * 0.05).toFixed(1)} edges are expected by chance.`;
      const node = document.getElementById("network");
      node.innerHTML = "";
      const rowH = 15, m = { top: 6, right: 54, bottom: 24, left: 150 };
      const W = node.clientWidth || 560, H = nodes.length * rowH + m.top + m.bottom;
      node.style.height = `${H}px`;
      const cap = 1.5;
      const x = d3.scaleLinear().domain([-1, cap]).range([m.left, W - m.right]);
      const y = d3.scaleBand().domain(nodes.map((d) => d.name)).range([m.top, H - m.bottom]).padding(0.18);
      const svg = d3.select(node).append("svg").attr("viewBox", `0 0 ${W} ${H}`);
      const defs = svg.append("defs");
      defs.append("pattern").attr("id", "hatch").attr("width", 5).attr("height", 5)
        .attr("patternUnits", "userSpaceOnUse").attr("patternTransform", "rotate(45)")
        .append("rect").attr("width", 2).attr("height", 5).attr("fill", "#6b737d");
      const dp = defs.append("pattern").attr("id", "dots").attr("width", 4).attr("height", 4).attr("patternUnits", "userSpaceOnUse");
      dp.append("circle").attr("cx", 2).attr("cy", 2).attr("r", 1).attr("fill", "#8f969f");
      svg.append("g").attr("class", "gridline").attr("transform", `translate(0,${H - m.bottom})`)
        .call(d3.axisBottom(x).ticks(5).tickSize(-(H - m.top - m.bottom)).tickFormat(""));
      svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.bottom})`)
        .call(d3.axisBottom(x).ticks(5).tickFormat((v) => `${v > 0 ? "+" : ""}${Math.round(v * 100)}%`));
      svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", m.top).attr("y2", H - m.bottom).attr("stroke", "#9c9c9c");
      const g = svg.append("g").selectAll("g").data(nodes).join("g").attr("class", "netbar");
      g.append("rect")
        .attr("x", (d) => x(Math.min(0, Math.max(-1, d.ratio - 1))))
        .attr("width", (d) => Math.max(1, Math.abs(x(Math.min(cap, Math.max(-1, d.ratio - 1))) - x(0))))
        .attr("y", (d) => y(d.name)).attr("height", y.bandwidth()).attr("rx", 2)
        .attr("fill", (d) => (EDGE[d.edge] || EDGE.none).fill);
      g.append("text").attr("class", "netlabel").attr("x", m.left - 8).attr("y", (d) => y(d.name) + y.bandwidth() / 2)
        .attr("dy", "0.35em").attr("text-anchor", "end")
        .text((d) => `${short(d.name)}${d.edge === "source" ? " (source)" : ""}`);
      g.append("text").attr("class", "netval")
        .attr("x", (d) => (d.ratio - 1 > cap ? W - m.right + 4 : d.ratio >= 1 ? x(d.ratio - 1) + 4 : x(0) + 4))
        .attr("y", (d) => y(d.name) + y.bandwidth() / 2).attr("dy", "0.35em")
        .text((d) => (["substitute", "co-disrupted", "source"].includes(d.edge) || d.ratio - 1 > cap ? signed(d.ratio) : ""));
      g.on("mousemove", (ev, d) => showTip(`<div class="t">${d.name}</div>` +
        row("Edge", (EDGE[d.edge] || EDGE.none).label) + row("Volume vs normal", signed(d.ratio)) +
        row("Share of source loss", d.share == null ? "–" : pct(d.share)) +
        row("Placebo p-value", d.p == null ? "–" : d.p.toFixed(3)), ev)).on("mouseleave", hideTip);
      // legend under the bars
      const used = [...new Set(nodes.map((d) => d.edge))].filter((e) => e !== "source");
      d3.select("#network-legend").html(used.map((e) =>
        `<span class="item"><svg width="12" height="12"><rect width="12" height="12" rx="2" fill="${EDGE[e].fill}"/></svg>${EDGE[e].label}</span>`).join(""));
      if (document.getElementById("corridor").firstChild) corridorChart(D);
    }
  }

  // ---------------------------------------------------------------- stories
  function stories(D) {
    const root = d3.select("#stories");
    D.stories.forEach((s, k) => {
      const card = root.append("div").attr("class", "card");
      const head = card.append("div").attr("class", "story-head");
      head.append("h2").text(s.title);
      const tabs = head.append("div").attr("class", "seg").attr("role", "tablist");
      const facts = card.append("div").attr("class", "facts");
      const chartId = `story-${k}`;
      card.append("div").attr("class", "chart").attr("id", chartId);
      const note = card.append("p").attr("class", "note");
      if (s.panels.length > 1) {
        tabs.selectAll("button").data(s.panels).join("button").attr("role", "tab").text((p) => short(p.name))
          .on("click", (ev, p) => draw(p));
      } else tabs.remove();
      draw(s.panels[0]);

      function draw(p) {
        tabs.selectAll("button").attr("aria-selected", (q) => String(q.name === p.name));
        const dates = d3.range(p.obs.length).map((i) => d3.utcDay.offset(parse(p.start), i));
        const up = p.direction === "up";
        const lead = p.alert_since && p.event_start ? daysBetween(p.event_start, p.alert_since) : null;
        const how = p.alert_trigger === "episode" ? "known episode" :
          lead == null ? "detected" : lead < 0 ? `flagged ${-lead} days before the event` : `detected ${lead} days after`;
        facts.html([
          ["Now", pct(p.ratio_now), "of normal"],
          [up ? "Average since alert" : "Average since alert", pct(p.mean_ratio), "of normal"],
          [up ? "Gained since alert" : "Lost since alert", p.gap_mt == null ? "–" : fmtInt(Math.abs(p.gap_mt)), "Mt"],
          ["In alert since", p.alert_since ? fmtDate(parse(p.alert_since)) : "–", ""],
        ].map(([k2, v, u], j) => `<div class="fact"><div class="k">${k2}</div><div class="v${j === 3 ? " date" : ""}">${v} <small>${u}</small></div></div>`).join(""));
        const markers = [];
        if (p.event_start) markers.push({ date: parse(p.event_start), label: `${s.marker}, ${fmtDate(parse(p.event_start))}` });
        if (p.alert_since && p.alert_since !== p.event_start) {
          markers.push({ date: parse(p.alert_since), label: `first alert, ${fmtDate(parse(p.alert_since))}`, cls: "alert" });
        }
        timeChart(`#${chartId}`, {
          dates, band: { lo: p.lo, hi: p.hi }, yLabel: "kt per day, 7-day average",
          series: [{ cls: "exp", values: p.exp }, { cls: "obs", values: p.obs }], markers,
          tip: (i) => `<div class="t">${p.name}, ${fmtDate(dates[i])}</div>` +
            row("Observed", `${fmtInt(p.obs[i])} kt/day`) + row("Baseline", `${fmtInt(p.exp[i])} kt/day`) +
            row("95% band", `${fmtInt(p.lo[i])}–${fmtInt(p.hi[i])}`) +
            row("Against normal", p.obs[i] != null && p.exp[i] ? pct(p.obs[i] / p.exp[i]) : "–"),
        });
        note.text(`${p.event_note || ""} Alert: ${how}. Blue line: observed; dashed: the monitor's baseline; shaded: 95% band.`);
      }
    });
  }

  // ---------------------------------------------------------------- explorer
  let selectExplorer = () => {};
  function explorer(D, weeks, statusAt, byName) {
    const sel = document.getElementById("explore-select");
    const names = D.chokepoints.map((c) => c.name).sort();
    sel.innerHTML = names.map((n) => `<option>${n}</option>`).join("");
    function draw(name) {
      sel.value = name;
      const s = D.series[name], c = byName.get(name);
      const strip = weeks.map((w, i) => statusAt(name, i));
      const now = strip[strip.length - 1];
      d3.select("#explore-facts").html([
        ["Status now", chip(now), ""],
        ["Against normal", pct(c.ratio), ""],
        ["Normal volume", fmtInt(c.normal_kt), "kt/day"],
        ["Alerts per year", c.alerts_per_year == null ? "–" : c.alerts_per_year.toFixed(2), "outside episodes"],
      ].map(([k, v, u]) => `<div class="fact"><div class="k">${k}</div><div class="v">${v} <small>${u}</small></div></div>`).join(""));
      timeChart("#explore", {
        dates: weeks, band: { lo: s.lo, hi: s.hi }, yLabel: "kt per day, weekly", strip,
        series: [{ cls: "exp", values: s.exp }, { cls: "obs", values: s.obs }],
        markers: D.episodes.filter((e) => e.chokepoint === name)
          .map((e) => ({ date: parse(e.start), label: `${EPISODE_LABEL[e.name] || e.name}, ${fmtMonth(parse(e.start))}` })),
        tip: (i) => `<div class="t">Week ending ${fmtDate(weeks[i])}</div><div style="margin:2px 0 6px">${chip(strip[i])}</div>` +
          row("Observed", `${fmtInt(s.obs[i])} kt/day`) + row("Baseline", `${fmtInt(s.exp[i])} kt/day`) +
          row("95% band", `${fmtInt(s.lo[i])}–${fmtInt(s.hi[i])}`),
      });
    }
    sel.addEventListener("change", () => draw(sel.value));
    selectExplorer = (name) => {
      draw(name);
      document.getElementById("explore-title").scrollIntoView({ behavior: "smooth", block: "start" });
    };
    draw(byName.has("Bab el-Mandeb Strait") ? "Bab el-Mandeb Strait" : names[0]);
  }

  // ---------------------------------------------------------------- model card
  function model(D) {
    const M = D.model;
    const ch = (M.challengers || [])[0];
    const champ = (check) => {
      const k = ch && ch.checks.find((c) => c.check === check);
      return k ? k : null;
    };
    const wape = champ("wape"), cov = champ("coverage_95");
    const nice = {
      snapshot_age_days: "Snapshot age, days", publication_lag_days: "Publication lag, days",
      chokepoints_without_recent_data: "Straits without recent data", band_coverage_95_recent: "Recent 95% band coverage",
      residual_psi: "Residual drift (PSI)",
    };
    const fmtCheck = (c) => (c.check.includes("coverage") ? pct1(c.value) : c.check.includes("without") ? pct(c.value) : c.value);
    const fmtThr = (c) => {
      const v = +c.threshold;
      if (!isFinite(v)) return c.threshold;
      if (c.check.includes("coverage")) return `≥ ${pct(v)}`;
      return `≤ ${c.check.includes("without") ? pct(v) : v}`;
    };
    document.getElementById("model").innerHTML =
      `<div class="box"><h3>Champion</h3><div class="big">${M.model} v${M.version}</div>` +
      `<p>Seasonal baseline with a calibrated band, served from the MLflow registry and scored on ${M.scored_at ? fmtDate(parse(M.scored_at)) : "–"}.</p>` +
      (wape ? `<p>1–2 weeks ahead, out of sample: WAPE <b style="color:#efefef">${pct1(wape.champion)}</b>, 95% band coverage <b style="color:#efefef">${pct1(cov ? cov.champion : null)}</b>.</p>` : "") +
      `</div>` +
      (ch ? `<div class="box"><h3>Challenger</h3><div class="big">${ch.kind} v${ch.version}</div>` +
        `<p>${ch.promoted ? "Promoted" : "Not promoted"}: it must cut WAPE by at least ${pct(M.rule.min_wape_gain)} ` +
        `with 95% coverage between ${pct(M.rule.coverage_95[0])} and ${pct(M.rule.coverage_95[1])}.</p>` +
        (wape ? `<p>WAPE ${pct1(wape.challenger)} vs ${pct1(wape.champion)} for the champion, 95% coverage ${pct1(cov ? cov.challenger : null)}.</p>` : "") + `</div>` : "") +
      `<div class="box"><h3>Health today</h3><div class="big">${chip(M.health === "OK" ? "normal" : "critical").replace(LABEL.normal, M.health).replace(LABEL.critical, M.health)}</div>` +
      `<ul class="checks">${M.checks.map((c) => `<li>${icon(c.status === "OK" ? "normal" : "critical", 13)}<span>${nice[c.check] || c.check}</span>` +
        `<span><b>${fmtCheck(c)}</b> ${fmtThr(c)}</span></li>`).join("")}</ul></div>`;
  }
})();
