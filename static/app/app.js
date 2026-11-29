"use strict";

// ---------- small helpers ----------
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const pad = (n) => String(n).padStart(2, "0");
const store = {
  get(k, d) { try { const v = localStorage.getItem("sr." + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem("sr." + k, JSON.stringify(v)); } catch {} },
  del(k) { try { localStorage.removeItem("sr." + k); } catch {} },
};
const icon = (id) => `<svg aria-hidden="true"><use href="#i-${id}"/></svg>`;
const scoreClass = (s) => (s >= 65 ? "good" : s >= 40 ? "ok" : "bad");
const scoreWord = (s) => (s >= 65 ? "Safer" : s >= 40 ? "Take care" : "Avoid if you can");
const COLOR = { good: "#12b76a", ok: "#f79009", bad: "#f04438", none: "#98a2b3" };
const CONF = { high: "High confidence", medium: "Medium confidence", low: "Low confidence", none: "Not rated" };
const MIN_CONF = 0.35; // below this a street has too little data to rate
const LABEL = { safest: "Recommended", balanced: "Balanced", fastest: "Fastest" };
const isMain = (r) => r.kind in LABEL;  // the other scanned routes ("#4"...) are drawn only when picked from the table
const MODE = { walk: { verb: "walking", noun: "walk", start: "Start walking", icon: "walk" },
  bike: { verb: "riding", noun: "ride", start: "Start riding", icon: "bike" }, car: { verb: "driving", noun: "drive", start: "Start driving", icon: "car" } };
// kinds of places along a route: map pin letter, colour and filter chip name
const GROUP = { shop: ["S", "#d99a00", "Shops"], food: ["R", "#f97316", "Food"], pharmacy: ["+", "#e11d74", "Pharmacies"],
  hospital: ["H", "#7c3aed", "Hospitals"], fuel: ["P", "#16a34a", "Petrol"], transit: ["B", "#2563eb", "Bus and metro"], cctv: ["C", "#0891b2", "Cameras"] };
const groupOf = (g) => (GROUP[g] ? g : "shop");
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const fmtDist = (m) => (m < 1000 ? `${Math.round(m / 10) * 10} m` : `${(m / 1000).toFixed(1)} km`);

function isoLocal(d) {
  const off = -d.getTimezoneOffset(), a = Math.abs(off);
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}:00${off >= 0 ? "+" : "-"}${pad(Math.floor(a / 60))}:${pad(a % 60)}`;
}
function metres(a, b) {
  const x = ((b[1] - a[1]) * Math.PI / 180) * Math.cos(((a[0] + b[0]) / 2) * Math.PI / 180);
  const y = ((b[0] - a[0]) * Math.PI / 180);
  return 6371000 * Math.hypot(x, y);
}
function segDist(p, a, b) {
  const k = Math.cos(a[0] * Math.PI / 180) * 111320;
  const px = (p[1] - a[1]) * k, py = (p[0] - a[0]) * 110540, bx = (b[1] - a[1]) * k, by = (b[0] - a[0]) * 110540;
  const t = Math.max(0, Math.min(1, (px * bx + py * by) / (bx * bx + by * by || 1)));
  return Math.hypot(px - t * bx, py - t * by);
}
// ---------- ride apps ----------
// Uber's free deep link takes several drop points ("multi-stop", developer.uber.com deep-links docs), so a cab can be
// steered onto our route; Ola's takes pickup and drop only. Every stop makes the driver pull over (and may cost waiting
// time), so we add at most 2, spread along the longest stretches where our route leaves the fastest drive.
// A stretch under 300 m is a corner or a parallel lane, not worth a stop: one such blip near the start sent a
// Gurugram test ride out to a corner and back (Nov 2026).
const RIDE_OFF_M = 150, RIDE_MAX_STOPS = 2, RIDE_MIN_RUN_M = 300, RIDE_TWO_STOPS_M = 3000;
function rideStops(r, fastest) {
  if (!fastest || fastest === r || r.same_as === "fastest" || (r.mode || "walk") !== "car") return [];
  const f = fastest.coords, off = (p) => { let d = Infinity; for (let i = 0; i < f.length - 1; i++) d = Math.min(d, segDist(p, f[i], f[i + 1])); return d; };
  const runs = []; let cur = null;  // each stretch of our route that is off the fastest road, with distance along it
  r.coords.forEach((p, i) => {
    if (off(p) <= RIDE_OFF_M) { cur = null; return; }
    if (!cur) runs.push(cur = { pts: [], len: 0 });
    if (cur.pts.length) cur.len += metres(cur.pts[cur.pts.length - 1].p, p);
    cur.pts.push({ i, p, at: cur.len });
  });
  const long = runs.filter((x) => x.len >= RIDE_MIN_RUN_M).sort((a, b) => b.len - a.len).slice(0, RIDE_MAX_STOPS);
  const at = (run, k) => run.pts.find((x) => x.at >= k * run.len);
  const picks = long.length === 1 && long[0].len >= RIDE_TWO_STOPS_M ? [at(long[0], 1 / 3), at(long[0], 2 / 3)] : long.map((x) => at(x, 1 / 2));
  return picks.map((x) => ({ pt: x.p, i: x.i, label: "On the SafeRoute route" }));
}
function rideLinks(a, b, stops, fromLabel, toLabel) {
  const n = (x) => +x.toFixed(6);
  const loc = (p, name) => JSON.stringify({ latitude: n(p[0]), longitude: n(p[1]), ...(name ? { addressLine1: name } : {}) });
  const uber = new URLSearchParams({ pickup: loc(a, fromLabel) });
  [...stops, { pt: b, label: toLabel }].forEach((s, i) => uber.append(`drop[${i}]`, loc(s.pt, s.label)));
  const ola = new URLSearchParams({ lat: n(a[0]), lng: n(a[1]), drop_lat: n(b[0]), drop_lng: n(b[1]), landing_page: "bk" });
  if (fromLabel) ola.set("address", fromLabel);
  if (toLabel) ola.set("drop_address", toLabel);
  // Uber's docs encode spaces as %20
  return { uber: `https://m.uber.com/looking?${uber.toString().replace(/\+/g, "%20")}`, ola: `https://olawebcdn.com/assets/ola-universal-link.html?${ola}` };
}
function rideBox(r) {
  const near = (pt) => r.coords.reduce((best, c, i) => (metres(c, pt) < metres(r.coords[best], pt) ? i : best), 0);
  const steer = rideStops(r, state.routes.find((x) => x.kind === "fastest"));
  // the user's own stops go to Uber too, in the order the route passes them
  const stops = [...state.stops.filter((s) => s.pt).map((s) => ({ pt: s.pt, i: near(s.pt), label: s.label })), ...steer].sort((a, b) => a.i - b.i);
  // the typed start and destination, not the route's ends, which are snapped to the nearest street
  const l = rideLinks(state.from || r.coords[0], state.to || r.coords[r.coords.length - 1], stops, state.fromLabel, state.toLabel);
  const how = (r.mode || "walk") !== "car" ? "Switch to Car above to get a cab route we can send to Uber as stops."
    : steer.length ? `Uber gets ${steer.length} extra ${steer.length === 1 ? "stop" : "stops"} on this route, so the driver follows it there. The driver pulls over at each stop, and Uber may charge for the waiting time.`
    : "This route is the same as the fastest drive, so no stops are needed.";
  return `<details class="why" id="rideBox"><summary>Book a cab, auto or bike</summary>
    <div class="actions" style="grid-template-columns:1fr 1fr"><a class="btn" id="uberLink" href="${esc(l.uber)}" target="_blank" rel="noopener">Uber${stops.length ? ` · ${stops.length} ${stops.length === 1 ? "stop" : "stops"}` : ""}</a>
      <a class="btn" id="olaLink" href="${esc(l.ola)}" target="_blank" rel="noopener">Ola</a></div>
    <p class="muted" style="margin:8px 0 12px">${esc(how)} Ola only takes the pickup and drop, so its driver picks the way. You book and pay in their app; SafeRoute doesn't see the ride.</p></details>`;
}

async function api(path, body, timeoutMs = 90000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  let res;
  try {
    res = await fetch(path, { signal: ctrl.signal, ...(body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {}) });
  } catch (e) {
    throw Object.assign(new Error(e.name === "AbortError" ? "The map service is slow right now. Please try again in a moment." : "Can't reach SafeRoute. Check your connection."), { timeout: e.name === "AbortError" });
  } finally { clearTimeout(timer); }
  const data = await res.json().catch(() => ({ error: "Unexpected response from the server" }));
  if (!res.ok || data.error) throw Object.assign(new Error(data.error || `Request failed (${res.status})`), { status: res.status });
  return data;
}
let toastTimer;
function toast(msg, ms = 3200) {
  const t = $("#toast");
  t.textContent = msg; t.hidden = false;
  const bar = $(".topbar");  // below the search card, so it never covers the fields being typed in
  if (bar && !state.trip) t.style.top = `${Math.round(bar.getBoundingClientRect().bottom + 8)}px`; else t.style.top = "";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), ms);
}
const vibrate = (p) => navigator.vibrate && navigator.vibrate(p);

// ---------- theme ----------
function applyTheme() {
  const t = store.get("theme", "system");
  if (t === "system") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.dataset.theme = t;
  const dark = t === "dark" || (t === "system" && matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.toggleAttribute("data-dark", dark);
}
applyTheme();
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { applyTheme(); setBaseMap(); });

// ---------- state ----------
const state = {
  from: null, fromLabel: "", // null start means "my location"
  stops: [], // [{pt, label}] visited in order between start and destination
  to: null, toLabel: "",
  when: null, // null means now
  here: null,
  routes: [], sel: "safest", rain: false, area: [],
  mode: store.get("mode", "walk"), groups: new Set(store.get("groups", Object.keys(GROUP))),
  trip: null,
  installPrompt: null,
  wishes: [], voicePrefer: {}, // from a voice request: "main"/"police" to stay on or near, and places wanted on the way (voice.js)
};

// ---------- map ----------
const map = L.map("map", { zoomControl: false, attributionControl: true, preferCanvas: true, worldCopyJump: true });
// Keep Leaflet and its MapLibre canvas in sync when the window, embedded app,
// or browser viewport changes size. Without this, the canvas can stay at its
// initial dimensions and leave most of the screen blank.
function resizeMap() {
  requestAnimationFrame(() => {
    map.invalidateSize({ pan: false });
    baseLayer?.getMaplibreMap?.()?.resize();
  });
}
window.addEventListener("resize", resizeMap);
if (window.visualViewport) window.visualViewport.addEventListener("resize", resizeMap);
new ResizeObserver(resizeMap).observe(document.getElementById("map"));
// Vector map from OpenFreeMap (free, no key) drawn by MapLibre; the plain OpenStreetMap tiles if WebGL or the style can't load
let baseLayer = null;
function rasterBase() {
  if (baseLayer) baseLayer.remove();
  document.body.classList.remove("vector-map");
  baseLayer = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19, attribution: "© OpenStreetMap" }).addTo(map);
}
function setBaseMap() {
  const webgl = (() => { try { return !!document.createElement("canvas").getContext("webgl"); } catch { return false; } })();
  if (!L.maplibreGL || !window.maplibregl || !webgl) return rasterBase();
  if (baseLayer) baseLayer.remove();
  // always the light map, like Google Maps: the dark style was too dark to read streets on a phone
  baseLayer = L.maplibreGL({ style: "https://tiles.openfreemap.org/styles/liberty",
    attribution: '<a href="https://openfreemap.org" target="_blank">OpenFreeMap</a> © <a href="https://www.openstreetmap.org/copyright" target="_blank">OpenStreetMap</a>' }).addTo(map);
  document.body.classList.add("vector-map");
  const layer = baseLayer;
  map.whenReady(() => {  // the MapLibre map exists once Leaflet has a view
    const gl = layer.getMaplibreMap?.();
    gl?.on("error", () => { if (baseLayer === layer && !gl.isStyleLoaded()) rasterBase(); });
    setTimeout(() => { if (gl && baseLayer === layer && !gl.isStyleLoaded()) rasterBase(); }, 8000);  // a hanging style server sends no error
  });
}
setBaseMap();
const routeLayer = L.layerGroup().addTo(map);
const havenLayer = L.layerGroup().addTo(map);
let heatLayer = null, meMarker = null, fromMarker = null, toMarker = null;
const divIcon = (cls, size = 22) => L.divIcon({ className: "", html: `<div class="${cls}"></div>`, iconSize: [size, size], iconAnchor: [size / 2, size / 2] });

// open where the user last looked, else on Delhi NCR (the area with street data) until we know where they are;
// a zoomed-out saved view (the old whole-country default) is ignored
const saved = store.get("view", null), lastView = saved && saved.z >= 9 ? saved : null;
if (lastView) map.setView(L.latLng(lastView.c).wrap(), lastView.z); else map.setView([28.57, 77.32], 11);
map.on("moveend", () => {
  const c = map.getCenter().wrap();  // a map dragged round the globe reports longitudes past ±180
  store.set("view", { c: [c.lat, c.lng], z: map.getZoom() });
  if (state.heatOn) loadHeatSoon();
});

function setMarker(which, pt) {
  const old = which === "from" ? fromMarker : toMarker;
  if (old) old.remove();
  const m = pt ? L.marker(pt, { icon: divIcon(`pin ${which === "from" ? "start" : "end"}`), keyboard: false }).addTo(map) : null;
  if (which === "from") fromMarker = m; else toMarker = m;
}

// ---------- location ----------
let watchId = null;
function startWatching() {
  if (watchId !== null || !navigator.geolocation) return;
  watchId = navigator.geolocation.watchPosition(onPosition, (err) => {
    if (err.code !== err.PERMISSION_DENIED) return;  // a timeout in an underpass: the watch carries on when the signal is back
    toast("Location is off. You can still pick places on the map.");
    navigator.geolocation.clearWatch(watchId); watchId = null;
  }, { enableHighAccuracy: true, maximumAge: 5000, timeout: 20000 });
}
function currentPosition(timeout = 8000) {
  if (state.here && Date.now() - state.hereAt < 30000) return Promise.resolve(state.here);
  return new Promise((resolve) => {
    if (!navigator.geolocation) return resolve(state.here);
    navigator.geolocation.getCurrentPosition((p) => { onPosition(p); resolve(state.here); }, () => resolve(state.here), { enableHighAccuracy: true, timeout });
  });
}
function onPosition(pos, simulated) {
  if (state.sim && !simulated) return;
  const pt = [pos.coords.latitude, pos.coords.longitude];
  state.here = pt; state.hereAt = Date.now();
  if (!meMarker) {
    meMarker = L.marker(pt, { icon: divIcon("me-dot", 18), keyboard: false, zIndexOffset: 1000 }).addTo(map);
    if (!state.to && !lastView) map.setView(pt, 16);
  }
  else meMarker.setLatLng(pt);
  if (state.trip) onTripPosition(pt);
}
$("#locateBtn").onclick = async () => {
  startWatching();
  const p = await currentPosition();
  if (p) map.setView(p, 17);
  else toast(window.isSecureContext ? "Couldn't find you. Check location permission." : "Your browser only shares location over https. Type where you are starting from instead.");
};

// ---------- search ----------
let searchSeq = 0, activeField = null;
function bindSearch(input, which) {
  input.addEventListener("focus", () => { activeField = which; startWatching(); showResults(input.value); });
  input.addEventListener("input", () => showResults(input.value));
  input.addEventListener("keydown", (e) => {
    const items = [...$("#results").children];
    const cur = items.findIndex((li) => li.getAttribute("aria-selected") === "true");
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const next = items[(cur + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length];
      items.forEach((li) => li.setAttribute("aria-selected", li === next));
    } else if (e.key === "Enter" && items.length) items[Math.max(cur, 0)].click();
    else if (e.key === "Escape") hideResults();
  });
}
bindSearch($("#fromInput"), "from");
bindSearch($("#toInput"), "to");
document.addEventListener("pointerdown", (e) => { if (!e.target.closest(".search-card")) hideResults(); });
function hideResults() { $("#results").hidden = true; }

async function showResults(q) {
  const seq = ++searchSeq;
  const extra = [];
  if (activeField === "from") extra.push({ name: "Your location", kind: "Use GPS", here: true });
  const typed = q.trim().toLowerCase(), saved = store.get("saved", {});
  const mine = Object.entries(SAVED).filter(([k, l]) => saved[k] && l.toLowerCase().startsWith(typed))
    .map(([k, l]) => ({ name: l, kind: saved[k].label, pt: saved[k].pt, saved: k }));
  extra.push({ name: "Choose on map", kind: "Tap anywhere on the map", pick: true });
  let found = [];
  if (q.trim().length >= 2) {
    await new Promise((r) => setTimeout(r, 250)); // wait for typing to pause before searching
    if (seq !== searchSeq) return;
    // suggest places around the other end of the trip if one is set, else the user, else where the map looks
    const c = map.getCenter().wrap(), other = activeField === "from" ? state.to : state.from;
    const near = other || state.here || [c.lat, c.lng];
    found = await api(`/api/search?q=${encodeURIComponent(q)}&near=${near.join(",")}`).catch(() => []);
  }
  if (seq !== searchSeq) return;
  const list = $("#results");
  list.classList.toggle("opening", list.hidden);
  list.innerHTML = "";
  [...mine, ...found, ...extra].forEach((r, i) => {
    const li = document.createElement("li");
    li.setAttribute("role", "option");
    li.setAttribute("aria-selected", i === 0 && (found.length || mine.length) ? "true" : "false");
    li.innerHTML = `<span class="ico">${icon(r.here ? "locate" : r.saved ? "check" : r.pick ? "flag" : r.kind === "street" ? "walk" : "store")}</span><span><b>${esc(r.name)}</b><small>${r.km != null ? `${r.km} km · ` : ""}${esc(cap(String(r.kind).replace(/_/g, " ")))}</small></span>`;
    li.onclick = () => choose(r);
    list.appendChild(li);
  });
  list.hidden = false;
}
async function choose(r) {
  hideResults();
  const which = activeField;
  if (r.pick) { pickMode = which; toast(`Tap the map to set your ${which === "from" ? "start" : "destination"}`); return; }
  if (r.here) {
    startWatching();
    state.from = null; state.fromLabel = ""; $("#fromInput").value = ""; setMarker("from", null);
  } else setPlace(which, r.pt, r.name);
  document.activeElement.blur();
  maybeRoute();
}
function setPlace(which, pt, label) {
  if (which.startsWith("stop")) { state.stops[+which.slice(4)] = { pt, label }; return renderStops(); }
  state[which] = pt; state[which + "Label"] = label;
  if (which === "to" && savingAs) { savePlace(savingAs, pt, label); savingAs = null; }
  $(which === "from" ? "#fromInput" : "#toInput").value = label;
  setMarker(which, pt);
}
$("#swapBtn").onclick = () => {
  const f = [state.from, state.fromLabel], t = [state.to, state.toLabel];
  if (!t[0]) return;
  state.stops.reverse(); renderStops();
  setPlace("from", t[0], t[1]);
  if (f[0]) setPlace("to", f[0], f[1]);
  else if (state.here) setPlace("to", state.here, "Your location");
  maybeRoute();
};

// ---------- saved places: Home and Work, one tap away, kept on this phone only ----------
const SAVED = { home: "Home", work: "Work" };
let savingAs = null;  // "home" or "work" while the user picks the place to save
function savePlace(k, pt, label) {
  store.set("saved", { ...store.get("saved", {}), [k]: { pt, label } });
  toast(`Saved as ${SAVED[k]}. Change it in Settings.`);
}
function goSaved(k) {
  const p = store.get("saved", {})[k];
  if (p) { setPlace("to", p.pt, SAVED[k]); return maybeRoute(); }
  savingAs = k; activeField = "to";
  $("#toInput").focus();
  toast(`Search for your ${SAVED[k].toLowerCase()} or tap it on the map`);
}

// ---------- stops ----------
const stopLayer = L.layerGroup().addTo(map);
const viaParam = (from = 0) => state.stops.slice(from).filter((s) => s.pt).map((s) => s.pt.join(",")).join(";");
function renderStops() {
  $("#stopFields").innerHTML = state.stops.map((s, i) => `<div class="field"><span class="dot stop" aria-hidden="true"></span>
    <input data-stop="${i}" placeholder="Add a stop" autocomplete="off" aria-label="Stop ${i + 1}" value="${esc(s.label)}">
    <button class="stop-del" data-del-stop="${i}" aria-label="Remove stop ${i + 1}">${icon("close")}</button></div>`).join("");
  document.querySelectorAll("[data-stop]").forEach((input) => bindSearch(input, "stop" + input.dataset.stop));
  document.querySelectorAll("[data-del-stop]").forEach((b) => (b.onclick = () => { state.stops.splice(+b.dataset.delStop, 1); renderStops(); maybeRoute(); }));
  stopLayer.clearLayers();
  state.stops.forEach((s) => s.pt && L.marker(s.pt, { icon: divIcon("pin stop", 16), keyboard: false }).addTo(stopLayer));
  $("#addStopBtn").hidden = state.stops.length >= 5;  // the server takes up to 5
}
$("#addStopBtn").onclick = () => {
  if (state.trip) return;
  state.stops.push({ pt: null, label: "" });
  renderStops();
  $(`[data-stop="${state.stops.length - 1}"]`).focus();
};

let pickMode = null, reportType = null;
map.on("click", (e) => {
  const { lat, lng } = e.latlng.wrap();
  const pt = [lat, lng];
  if (reportType) return sendReport(pt);
  if (state.trip) return;
  if (state.heatOn && !pickMode) return explainStreet(pt);
  const which = pickMode || "to";
  pickMode = null;
  setPlace(which, pt, "Dropped pin");
  maybeRoute();
});

// ---------- time ----------
function timeLabel() {
  if (!state.when) return "Leave now";
  const d = state.when, today = new Date();
  const day = d.toDateString() === today.toDateString() ? "Today" : d.toLocaleDateString([], { weekday: "short" });
  return `${day} ${d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}`;
}
$("#timeChip").onclick = () => {
  const d = state.when || new Date();
  openDrawer(`
    <h2 id="drawerTitle">When are you leaving?</h2>
    <p>Scores change through the day: shops close, streets empty and lighting matters more after sunset.</p>
    <input type="datetime-local" id="leaveAt" class="input" value="${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}">
    <button class="btn btn-primary btn-block" id="leaveSet">Set time</button>
    <button class="btn btn-block" id="leaveNow">Leave now</button>`);
  $("#leaveSet").onclick = () => { const v = $("#leaveAt").value; state.when = v ? new Date(v) : null; afterTime(); };
  $("#leaveNow").onclick = () => { state.when = null; afterTime(); };
};
function afterTime() {
  closeDrawer();
  $("#timeLabel").textContent = timeLabel();
  if (state.heatOn) loadHeat();
  maybeRoute();
}
const whenParam = () => isoLocal(state.when || new Date());

// ---------- routing ----------
// Places the user wants more of on the way, 0-3 each (settings); the server adds at most 10 points for them.
const PRIORITY = { pharmacy: "Medical stores", hospital: "Hospitals", food: "Places to eat", shop: "Shops", fuel: "Petrol pumps", transit: "Bus and metro stops" };
const preferParam = () => Object.entries({ ...store.get("prefer", {}), ...state.voicePrefer }).filter(([, w]) => w > 0).map(([k, w]) => `${k}:${w}`).join(",");
const routeQuery = (from, at, stopFrom) => new URLSearchParams({ from: from.join(","), to: state.to.join(","), at, mode: state.mode,
  extra: store.get("extra", ""), via: viaParam(stopFrom), prefer: preferParam(), wish: state.wishes.join(",") });
async function maybeRoute() {
  if (!state.to) return renderIdle();
  let from = state.from;
  if (!from) {
    startWatching();
    from = await currentPosition();
    if (!from) { renderSheet(`<div class="empty"><div class="badge">${icon("locate")}</div><div><h3>Where are you starting?</h3><p class="muted">Turn on location, or type a start point above.</p></div></div>`); $("#fromInput").focus(); return; }
  }
  if (metres(from, state.to) < 30) {
    routeLayer.clearLayers(); havenLayer.clearLayers(); state.placesFor = null;
    return renderSheet(`<div class="empty"><div class="badge">${icon("check")}</div><div><h3>You're already there</h3><p class="muted">Pick a destination further away.</p></div></div>`);
  }
  const seq = ++routeSeq;
  renderSheet(`<div class="empty"><div class="badge">${icon("shield")}</div><div><h3>Checking every street…</h3><p class="muted" id="routeWait">Lighting, open shops, police, CCTV and reports for ${esc(timeLabel().toLowerCase())}.</p></div></div>`);
  const slow = setTimeout(() => { const w = $("#routeWait"); if (w) w.textContent = "First trip in this area: downloading and scoring its streets. This can take a minute or two."; }, 6000);
  try {
    const res = await fetchRoute(routeQuery(from, whenParam(), 0), seq);
    if (seq !== routeSeq) return; // the user picked something else meanwhile
    state.routes = res.routes; state.rain = res.rain; state.alerts = res.alerts || []; state.routeFrom = from; state.sources = res.sources || {};
    state.sel = "safest";
    renderRoutes();
    drawRoutes(true);  // after the sheet is drawn, so the route is fitted into the map left above it
  } catch (err) {
    if (seq !== routeSeq) return;
    renderSheet(`<div class="note">${icon("alert")}<span>${esc(err.message)}</span></div><button class="btn btn-block" id="retryRoute">Try again</button>`);
    $("#retryRoute").onclick = maybeRoute;
  } finally { clearTimeout(slow); }
}
let routeSeq = 0;
// Cloudflare cuts a request off at 100 s, so each try waits 80 s. The server keeps downloading the area after a try
// gives up, and saves it, so asking again picks up where it got to. Only "busy or slow" answers are retried.
const ROUTE_TRIES = 3;
async function fetchRoute(q, seq) {
  for (let i = 1; ; i++) {
    try {
      return await api("/api/route?" + q, null, 80000);
    } catch (err) {
      if (!(err.timeout || [502, 503, 504, 520, 522, 524].includes(err.status)) || i >= ROUTE_TRIES || seq !== routeSeq) throw err;
      const w = $("#routeWait");
      if (w) w.textContent = `Still downloading the streets around here, it's the first trip in this area. Checking again (${i + 1} of ${ROUTE_TRIES})…`;
      await new Promise((r) => setTimeout(r, 2000 * i));
    }
  }
}

// New routes draw themselves from start to end in 0.7 s; any redraw before then stops it and shows them whole
const calm = matchMedia("(prefers-reduced-motion: reduce)");
let revealRun = 0;
function reveal(lines) {
  const run = revealRun, t0 = performance.now();
  if (calm.matches || !lines.length) return;
  const grow = (t) => {
    if (run !== revealRun) return;
    const k = Math.min(1, (t - t0) / 700), e = 1 - (1 - k) ** 3;
    lines.forEach(([l, c]) => l.setLatLngs(c.slice(0, Math.max(2, Math.ceil(e * c.length)))));
    if (k < 1) requestAnimationFrame(grow);
  };
  grow(t0);
}

function drawRoutes(fit) {
  routeLayer.clearLayers(); havenLayer.clearLayers();
  revealRun++;
  const grown = [];
  const order = state.routes.filter((r) => !r.same_as && (isMain(r) || r.kind === state.sel)).sort((a, b) => (a.kind === state.sel) - (b.kind === state.sel));
  for (const r of order) {
    const sel = r.kind === state.sel || (state.routes.find((x) => x.kind === state.sel)?.same_as === r.kind);
    const c = r.confidence_level === "none" ? COLOR.none : COLOR[scoreClass(r.score)];
    if (sel) grown.push([L.polyline(r.coords, { color: "#fff", weight: 11, opacity: 0.9 }).addTo(routeLayer), r.coords]);
    const line = L.polyline(r.coords, { color: sel ? c : "#8f8aa0", weight: sel ? 7 : 5, opacity: sel ? 1 : 0.6 }).addTo(routeLayer);
    grown.push([line, r.coords]);
    line.on("click", (e) => { L.DomEvent.stop(e); if (!state.trip) { state.sel = r.kind; drawRoutes(); renderRoutes(); } });
    if (sel) {
      if (r.weakest && r.weakest.score < 45)
        L.polyline(r.weakest.coords, { color: "#16131f", weight: 7, opacity: 0.8, dashArray: "2 10", lineCap: "round" }).addTo(routeLayer)
          .bindTooltip(`Weakest stretch: ${esc(r.weakest.name)}`);
      r.segments.forEach(([a, b, c, d]) => L.polyline([[a, b], [c, d]], { color: COLOR.none, weight: 7, dashArray: "6 8", interactive: false }).addTo(routeLayer));
      drawPlaces(r);
    }
  }
  (state.alerts || []).forEach((h) => L.circle(h.pt, { radius: h.r, color: COLOR.bad, weight: 1, fillOpacity: 0.12, interactive: false }).addTo(routeLayer));
  if (fit) {
    const all = state.routes.filter(isMain).flatMap((r) => r.coords);
    const desk = innerWidth >= 900; // keep the route clear of the search card and the sheet
    const top = $(".topbar").getBoundingClientRect().bottom + 16, sheet = $("#sheet").getBoundingClientRect().height + 16;
    if (all.length) map.fitBounds(all, { paddingTopLeft: desk ? [460, 40] : [24, top], paddingBottomRight: desk ? [40, 40] : [90, sheet] });
    reveal(grown);
  }
}

// Hundreds of pins hid the route line, so zoomed out only places open when you pass show; zoom in to see the rest
const PINS_ALL_ZOOM = 16, PINS_OPEN_ZOOM = 15;
map.on("zoomend", () => { if (state.placesFor) { havenLayer.clearLayers(); drawPlaces(state.placesFor); } });
function drawPlaces(r) {
  state.placesFor = r;
  const z = map.getZoom();
  for (const pl of r.places || []) {
    const g = groupOf(pl.group);
    if (!state.groups.has(g)) continue;
    if (z < PINS_ALL_ZOOM && (z < PINS_OPEN_ZOOM || pl.open !== true)) continue;
    const [letter, color, name] = GROUP[g];
    const status = g === "cctv" ? "" : pl.open === true ? "open when you pass" : pl.open === false ? "closed when you pass" : "hours not published";
    L.marker(pl.pt, { icon: L.divIcon({ className: "", html: `<div class="gpin ${g === "cctv" ? "" : pl.open === true ? "open" : pl.open === false ? "closed" : "unknown"}" style="background:${color}">${letter}</div>`, iconSize: [22, 22], iconAnchor: [11, 11] }), keyboard: false })
      .addTo(havenLayer).bindTooltip(`${esc(pl.name)}${status ? `: ${status}` : ""} · ${pl.minutes} min into the ${MODE[r.mode || "walk"].noun}${pl.source && pl.source !== "OpenStreetMap" ? ` · ${esc(pl.source)}` : ""}`);
  }
}

function groupChips(r) {
  const n = {};
  (r.places || []).forEach((pl) => { const g = groupOf(pl.group); n[g] = (n[g] || 0) + 1; });
  return `<div class="groups" role="group" aria-label="Show on the map">${Object.entries(GROUP).filter(([g]) => n[g]).map(([g, [, color, name]]) =>
    `<button data-group="${g}" aria-pressed="${state.groups.has(g)}"><i style="background:${color}"></i>${name} ${n[g]}</button>`).join("")}</div>`;
}

function stripRow(x, r) {
  const ends = `<span class="end" style="left:0;background:var(--brand)"></span><span class="end" style="left:100%;background:var(--risk)"></span>`;
  const gaps = (x.strip?.gaps || []).map(([a, b]) => `<span class="gap" style="left:${a * 100}%;width:${(b - a) * 100}%"></span>`).join("");
  const dark = (x.strip?.dark || []).map(([a, b]) => `<span class="dark" style="left:${a * 100}%;width:${(b - a) * 100}%"></span>`).join("");
  const dots = (x.places || []).filter((p) => p.group !== "cctv" && p.group !== "transit").map((p) =>
    `<span class="p" style="left:${p.frac * 100}%;background:${p.open === true ? "var(--safe)" : p.open === false ? "#475467" : "#c0c5d0"}"></span>`).join("");
  const n = (x.strip?.gaps || []).length;
  return `<div class="strip-row ${x.kind === r.kind || r.same_as === x.kind ? "this" : ""}" data-kind="${x.kind}">
    <small><span><b>${LABEL[x.kind] || `Route ${x.kind}`}</b> · ${x.minutes} min</span><span>${n ? `${n} long empty ${n === 1 ? "stretch" : "stretches"}` : "No long empty stretches"}</span></small>
    <div class="strip" aria-hidden="true">${gaps}${dark}${dots}${ends}</div></div>`;
}

function lookTable(r) {
  const g = r.look?.groups || {}, z = { found: 0, open: 0, no_hours: 0 };
  const row = (label, k) => { const v = g[k] || z; return `<tr><td>${label}</td><td>${v.found ? `${v.found} found · ${v.open} open${v.no_hours ? `, ${v.no_hours} unknown` : ""}` : "None found"}</td></tr>`; };
  const shops = ["shop", "food", "other"].reduce((a, k) => ({ found: a.found + (g[k]?.found || 0), open: a.open + (g[k]?.open || 0) }), z);
  const help = ["pharmacy", "hospital", "fuel"].reduce((a, k) => a + (g[k]?.open || 0), 0);
  const noHours = Object.values(g).reduce((a, v) => a + (v.no_hours || 0), 0);
  const arrive = r.look?.arrive ? r.look.arrive.slice(11, 16) : "";
  return `<details class="why"><summary>A closer look at this route</summary>
    <table class="look"><tbody>
    ${row("Medical stores and clinics", "pharmacy")}${row("Hospitals", "hospital")}${row("Petrol pumps", "fuel")}
    <tr><td>Shops and food</td><td>${shops.found} found · ${shops.open} open</td></tr>
    <tr><td>Bus and metro stops</td><td>${g.transit?.found || 0}</td></tr>
    <tr><td>CCTV cameras mapped</td><td>${g.cctv?.found || 0}</td></tr>
    <tr><td>Help points open as you pass</td><td>${help}</td></tr>
    <tr><td>Longest stretch without an open help point or police</td><td>${fmtDist(r.look?.help_gap_m || 0)}</td></tr>
    <tr><td>Longest stretch with nothing open</td><td>${fmtDist(r.look?.nothing_open_m || 0)}</td></tr>
    ${arrive ? `<tr><td>You arrive about</td><td>${arrive}</td></tr>` : ""}
    </tbody></table>
    <p class="muted" style="margin:0 0 12px">Opening hours are checked for the minute you pass each place, not when you leave. ${noHours ? `${noHours} places publish no hours, so they count as unknown, never as open. ` : ""}Help points are medical stores, hospitals and petrol pumps that are open, and police stations within 150 m.</p></details>`;
}

function gauge(score) {
  const c = 2 * Math.PI * 36, cls = scoreClass(score);
  return `<div class="gauge" role="img" aria-label="Route score ${score} out of 100">
    <svg viewBox="0 0 84 84"><circle class="track" cx="42" cy="42" r="36"/><circle class="val" cx="42" cy="42" r="36" stroke="${COLOR[cls]}" stroke-dasharray="${c}" stroke-dashoffset="${c * (1 - score / 100)}"/></svg>
    <div><span>${score}<small>SCORE</small></span></div></div>`;
}

const daysAgo = (ts) => { const d = Math.floor((Date.now() / 1000 - ts) / 86400); return d < 1 ? "today" : d === 1 ? "yesterday" : `${d} days ago`; };
function renderRoutes() {
  const r = state.routes.find((x) => x.kind === state.sel);
  const fastest = state.routes.find((x) => x.kind === "fastest");
  const tabs = state.routes.filter(isMain).map((x) => {
    const extra = x.minutes - fastest.minutes;
    return `<button class="tab" role="tab" aria-selected="${x.kind === state.sel}" data-kind="${x.kind}">
      <b>${LABEL[x.kind]}</b><span class="num ${x.confidence_level === "none" ? "" : scoreClass(x.score)}">${x.confidence_level === "none" ? "–" : x.score}</span>
      <small>${x.same_as ? `Same as ${LABEL[x.same_as].toLowerCase()}` : `${x.minutes} min${extra > 0 ? ` · +${extra}` : ""}`}</small></button>`;
  }).join("");
  const factors = Object.entries(r.factors).map(([k, v]) =>
    v === null ? `<div class="bar"><span>${esc(k)}</span><span class="track"></span><span class="muted">No data</span></div>`
      : `<div class="bar"><span>${esc(k)}<small class="muted"> · ${v.measured}% measured${v.estimated ? `, ${v.estimated}% estimated` : ""}</small></span><span class="track"><span class="fill" style="display:block;width:${v.score}%;background:${COLOR[scoreClass(v.score)]}"></span></span><span>${v.score}</span></div>`).join("");
  const notes = [];
  if (r.confidence_level === "none") notes.push(["", "There isn't enough real data on these streets to rate this route yet. Grey dashes mark the unrated parts. Reports and the street survey fill this in."]);
  else if (r.unrated_pct >= 10) notes.push(["", `${r.unrated_pct}% of this route is too thinly mapped to rate. It's shown in grey dashes, and those streets earn no points, which pulls the score down.`]);
  if (state.rain) notes.push(["", "It's raining, so streets may be emptier than usual."]);
  if (r.weakest && r.weakest.score < 45) notes.push(["", `Weakest stretch: ${r.weakest.name} (score ${r.weakest.score}), mainly because ${[r.weakest.why, r.weakest.also].filter(Boolean).map((k) => WEAK_WHY[k] || "of " + k.toLowerCase()).join(" and ")}. It's dashed on the map.`]);
  const unknown = (r.places || []).filter((pl) => pl.open === null).length;
  if (unknown) notes.push(["info", `Zoom in to see the places along the way: bright pins are open when you pass, faded pins are the ${unknown} places with no published hours, so we can't say if they're open. Tap "Report" and "Shops open now" to fix that for everyone.`]);
  if (r.headline) notes.unshift(["info", r.headline]);
  if (r.checked > 1) notes.push(["info", `We scored ${r.checked} different ways there${r.max_extra_min ? `, up to ${r.max_extra_min} min longer than the fastest` : ""}. This one ranks #${r.rank}.`]);
  else if (r.checked === 1) notes.push(["info", "This is the only sensible way there on the map, so all three options are the same."]);
  if (r.same_as) notes.push(["info", `This is the same way as the ${LABEL[r.same_as].toLowerCase()} route.`]);
  const dusk = r.daylight > 0 && r.daylight < 1;
  renderSheet(`
    <div class="tabs" role="tablist" aria-label="Route options">${tabs}</div>
    <div class="detail">
      ${r.confidence_level === "none" ? "" : gauge(r.score)}
      <div>
        <h3>${r.confidence_level === "none" ? "Not rated" : scoreWord(r.score)}</h3>
        <p class="conf conf-${r.confidence_level}">${CONF[r.confidence_level]} · ${Math.round(r.confidence * 100)}% measured</p>
        <div class="stats">
          <div><b>${r.minutes} min</b>${MODE[r.mode || "walk"].noun}</div>
          <div><b>${fmtDist(r.length_m)}</b>distance</div>
          <div><b>${r.turns}</b>${r.turns === 1 ? "turn" : "turns"}</div>
        </div>
      </div>
    </div>
    <ul class="tags">
      ${r.reasons.map((t) => `<li>${esc(t)}</li>`).join("")}
      ${r.warnings.map((t) => `<li class="warn">${esc(t)}</li>`).join("")}
      <li class="info">${r.daylight >= 1 ? "Daylight" : dusk ? "Dusk" : "After dark"}</li>
    </ul>
    <div class="actions">
      <button class="btn btn-primary" id="startBtn">${icon(MODE[r.mode || "walk"].icon)}${MODE[r.mode || "walk"].start}</button>
      <button class="btn" id="shareRouteBtn" aria-label="Share this trip">${icon("share")}</button>
    </div>
    ${rideBox(r)}
    ${groupChips(r)}
    <div class="strips">${state.routes.filter((x) => !x.same_as && isMain(x)).map((x) => stripRow(x, r)).join("")}
      <div class="strip-key"><span><i style="background:var(--risk)"></i>300 m or more with nothing open</span><span><i style="background:#6941c6"></i>unlit</span><span><i style="background:var(--safe);width:8px;height:8px;border-radius:50%"></i>open</span><span><i style="background:#c0c5d0;width:8px;height:8px;border-radius:50%"></i>hours unknown</span></div></div>
    ${notes.map(([kind, n]) => `<div class="note ${kind}">${icon(kind === "info" ? "shield" : "alert")}<span>${esc(n)}</span></div>`).join("")}
    ${lookTable(r)}
    ${r.compared && r.compared.length > 1 ? `<details class="why"><summary>${r.rank === 1 ? "Why this is recommended" : `Why this ranks #${r.rank}`} · ${r.checked} ways scanned</summary>
      <ul class="why-list">${(r.why || []).map((t) => `<li class="${t.startsWith("But:") ? "warn" : ""}">${esc(t)}</li>`).join("")}</ul>
      <div class="compare"><table><thead><tr><th>#</th><th>Score</th><th>Time</th><th>Lit</th><th>Open</th><th>Unrated</th></tr></thead><tbody>
      ${r.compared.map((c) => `<tr class="${c.rank === r.rank ? "this" : ""}" data-kind="${state.routes.find((x) => x.rank === c.rank && !x.same_as)?.kind || ""}"><td>${c.rank}</td><td><b class="${c.confidence_level === "none" ? "" : scoreClass(c.score)}">${c.confidence_level === "none" ? "–" : c.score}</b></td><td>${c.minutes} min</td><td>${c.stats.lit_pct || c.stats.dark_pct ? `${c.stats.lit_pct}%` : "–"}</td><td>${c.stats.open_now ?? 0}</td><td>${c.unrated_pct}%</td></tr>`).join("")}
      </tbody></table><p class="muted" style="margin:6px 0 0">Tap a row to see that route on the map.</p></div></details>` : ""}
    ${(r.area || []).map((a) => `<details class="why"><summary>Past crime in ${esc(a.district)} · ${a.year}</summary>
      <p style="margin:0 0 8px">Police recorded <b>${a.assault}</b> cases of assault on women (IPC 354, BNS 74-78) and <b>${a.insult}</b> of insulting a woman's modesty (IPC 509, BNS 79) across the whole of ${esc(a.district)} district in ${a.year}${a.previous ? `, against ${a.previous.assault} and ${a.previous.insult} in ${a.previous.year}` : ""}.</p>
      ${a.year >= 2024 ? `<p class="muted" style="margin:0 0 8px">NCRB warns that ${a.year} isn't directly comparable with earlier years: the new criminal law (BNS) replaced the IPC on 1 July 2024.</p>` : ""}
      <p class="muted" style="margin:0 0 12px">Background only, it doesn't change the score: it covers the whole district, only counts cases reported to police, and says nothing about a single street tonight. Source: ${esc(a.source)}.</p></details>`).join("")}
    <details class="why"><summary>Directions · ${r.steps.length - 1} ${r.steps.length === 2 ? "step" : "steps"}</summary><ol class="steps-list">${r.steps.map((st) =>
      `<li><span class="turn">${turnIcon(st.turn)}</span>${esc(st.text)}<small>${st.dist ? fmtDist(st.dist) : ""}</small></li>`).join("")}</ol></details>
    <details class="why"><summary>Why this score?</summary><div class="bars">${factors}</div>
      <p class="muted" style="margin:0 0 8px">Data used: ${r.sources.map(esc).join(", ") || "none"}. Downloaded: ${Object.entries(state.sources).map(([k, ts]) => `${esc(k)} ${daysAgo(ts)}`).join(", ") || "unknown"}. "No data" means nothing is mapped there, which is not the same as bad. "Estimated" means a guess from the road type, area brightness or AI-read hours, not something measured on that street.</p>
      <p class="muted" style="margin:0 0 12px">Scores compare routes. They mean <b>safer</b>, never guaranteed safe. Trust your instincts.</p></details>`, true);
  document.querySelectorAll(".tab, .strip-row, .compare tr[data-kind]").forEach((t) => (t.onclick = () => { if (state.trip || !t.dataset.kind) return; state.sel = t.dataset.kind; drawRoutes(); renderRoutes(); }));
  document.querySelectorAll("[data-group]").forEach((b) => (b.onclick = () => {
    const g = b.dataset.group;
    if (state.groups.has(g)) state.groups.delete(g); else state.groups.add(g);
    store.set("groups", [...state.groups]);
    b.setAttribute("aria-pressed", state.groups.has(g));
    drawRoutes();
  }));
  $("#startBtn").onclick = startTrip;
  $("#shareRouteBtn").onclick = () => startTrip({ shareOnly: true });
}

// ---------- sheet ----------
// A different panel rises in; the same panel redrawn (a new GPS fix, another route tab) and the live trip panel don't move
let sheetKind = "";
function renderSheet(html, keepSize) {
  const b = $("#sheetBody"), kind = html.trimStart().slice(0, 24);
  b.classList.toggle("enter", kind !== sheetKind && !state.trip);
  sheetKind = kind;
  b.innerHTML = html;
  if (!keepSize) setSheet("half");
}
// The sheet has three heights: peek (just the top), half (default) and full. Drag or tap the handle to change it.
function setSheet(size) {
  const s = $("#sheet");
  s.classList.toggle("peek", size === "peek"); s.classList.toggle("full", size === "full");
  if (size !== "full") s.scrollTop = 0;
}
{
  const sizes = ["peek", "half", "full"];
  const now = () => $("#sheet").classList.contains("full") ? 2 : $("#sheet").classList.contains("peek") ? 0 : 1;
  let startY = null;
  $("#grabber").addEventListener("pointerdown", (e) => { startY = e.clientY; e.target.setPointerCapture?.(e.pointerId); });
  $("#grabber").addEventListener("pointerup", (e) => {
    if (startY === null) return;
    const dy = e.clientY - startY, i = now();
    startY = null;
    setSheet(sizes[Math.abs(dy) < 10 ? (i === 2 ? 1 : i + 1) : Math.max(0, Math.min(2, i + (dy < 0 ? 1 : -1)))]);
  });
}
// keep the SOS button floating just above the sheet whatever its height
new ResizeObserver(([e]) => document.documentElement.style.setProperty("--sheet-h", e.target.offsetHeight + "px")).observe($("#sheet"));
async function renderIdle() {
  routeLayer.clearLayers(); havenLayer.clearLayers(); state.placesFor = null;
  const hour = new Date().getHours();
  const greet = hour < 5 ? "Out late?" : hour < 12 ? "Good morning" : hour < 17 ? "Good afternoon" : "Good evening";
  const contacts = store.get("contacts", []);
  const install = state.installPrompt
    ? `<button class="btn btn-block" id="installBtn">${icon("check")}Install SafeRoute on this phone</button>`
    : isIOS() && !standalone() ? `<p class="muted">Install: tap <b>Share</b> then <b>Add to Home Screen</b>.</p>` : "";
  renderSheet(`
    <div class="sheet-head"><div><h3>${greet}</h3><p class="muted" style="margin:0">Search a place or tap the map to see the recommended way there.</p></div></div>
    <div class="actions saved-places" style="grid-template-columns:1fr 1fr">${Object.entries(SAVED).map(([k, l]) =>
      `<button class="btn" data-go="${k}">${icon(k === "home" ? "shield" : "store")}${store.get("saved", {})[k] ? l : `Set ${l.toLowerCase()}`}</button>`).join("")}</div>
    ${contacts.length ? "" : `<button class="btn btn-block" id="addContactsBtn">${icon("user")}Add a trusted contact for SOS</button>`}
    <div id="nearby"></div>
    ${install}`);
  $("#addContactsBtn")?.addEventListener("click", openSettings);
  document.querySelectorAll("[data-go]").forEach((b) => (b.onclick = () => goSaved(b.dataset.go)));
  $("#installBtn")?.addEventListener("click", async () => { state.installPrompt.prompt(); state.installPrompt = null; renderIdle(); });
  if (state.here) {
    const list = await api(`/api/havens?near=${state.here.join(",")}&at=${encodeURIComponent(whenParam())}`).catch(() => []);
    if (list.length && $("#nearby")) {
      $("#nearby").innerHTML = `<p class="muted" style="margin:12px 0 4px">Open near you right now · tap for the way there</p>` + list.slice(0, 3).map((h, i) =>
        `<button class="haven" data-haven="${i}"><span class="ico">${icon(h.kind === "police" ? "shield" : "store")}</span><div><b>${esc(h.name)}</b><div class="muted">${fmtDist(h.distance_m)} away</div></div></button>`).join("");
      document.querySelectorAll("[data-haven]").forEach((b) => (b.onclick = () => { const h = list[+b.dataset.haven]; setPlace("to", h.pt, h.name); maybeRoute(); }));
    }
  }
}

// ---------- live trip ----------
const tripLink = (id) => `${location.origin}/t/?id=${id}`;
async function createTrip(dest, eta, timeoutMs, mode = "walk") {
  const t = await api("/api/trip", { dest, eta, mode, name: store.get("myName", "") }, timeoutMs);
  if (state.here) api(`/api/trip/${t.id}`, { key: t.key, lat: state.here[0], lon: state.here[1] }).catch(() => {});
  return t;
}
async function shareText(text, url) {
  if (navigator.share) {
    try { await navigator.share({ title: "SafeRoute", text, url }); return true; } catch (e) { if (e.name === "AbortError") return false; }
  }
  const contacts = store.get("contacts", []);
  if (contacts.length) { location.href = smsLink(contacts, `${text} ${url}`); return true; }
  try { await navigator.clipboard.writeText(`${text} ${url}`); toast("Link copied. Paste it to a friend."); return true; } catch { return false; }
}
const smsLink = (contacts, body) => `sms:${contacts.map((c) => c.phone.replace(/[^\d+]/g, "")).join(",")}?&body=${encodeURIComponent(body)}`;

async function startTrip(opts = {}) {
  const r = state.routes.find((x) => x.kind === state.sel);
  let t = state.shared?.to === state.to ? state.shared.t : null;  // friends already have this link from Share
  try { t ||= await createTrip(state.to, r.minutes, undefined, r.mode || "walk"); } catch (e) { return toast(e.message); }
  state.shared = opts.shareOnly ? { t, to: state.to } : null;
  const shared = shareText(`I'm ${MODE[r.mode || "walk"].verb} to ${state.toLabel || "my destination"} with SafeRoute, about ${r.minutes} min. Follow me live:`, tripLink(t.id));
  if (opts.shareOnly) { await shared; return; }
  await beginTrip(t, r);
}
// saved: the trip kept in this browser from before the phone killed the page, so friends' link carries on moving
async function beginTrip(t, r, saved) {
  startWatching();
  // only what resuming needs; the page already holds the id and key in memory
  store.set("trip", saved || { id: t.id, key: t.key, dest: state.to, label: state.toLabel, eta: r.minutes, mode: r.mode || "walk", started: Date.now() });
  state.trip = { ...t, route: r, started: Date.now(), offCount: 0, lastMovePt: state.here, lastMoveAt: Date.now(), lastPost: 0, nextCheck: 0,
    spoken: {}, lastReroute: 0, nextStop: 0, lastRecheck: Date.now() };
  state.follow = true;
  // phones stop reporting the position while she stands still (waiting for a bus), and friends would be told "No update"
  clearInterval(state.beat);
  state.beat = setInterval(() => {
    const t = state.trip;
    if (!t || !state.here || Date.now() - t.lastPost < 30000) return;
    t.lastPost = Date.now();
    api(`/api/trip/${t.id}`, { key: t.key, lat: state.here[0], lon: state.here[1], battery: state.battery ? Math.round(state.battery.level * 100) : null }).catch(() => {});
  }, 30000);
  document.body.classList.add("navigating");
  $("#navBanner").hidden = false;
  drawTripRoute();
  await keepScreenOn();
  const start = state.here && metres(state.here, r.coords[0]) < 60 ? state.here : r.coords[0];
  map.setView(start, 18);
  renderTrip();
  updateGuidance(start);
  if (!state.here || metres(state.here, r.coords[0]) > 200) toast("No GPS fix near the start. Use Simulate walk to preview the trip.", 5000);
}

// The phone may kill SafeRoute in the background mid-trip; friends would then see no updates for up to 12 hours.
const TRIP_TTL_MS = 12 * 3600000;  // server.py TRIP_TTL
function checkSavedTrip() {
  const sos = store.get("sos", null);
  if (sos && Date.now() - sos.started < TRIP_TTL_MS) {
    api(`/api/trip/${sos.id}`, null, 8000).then((v) => (v.ended ? store.del("sos") : resumeSOS(sos)),
      (e) => (e.status === 404 ? store.del("sos") : resumeSOS(sos)));
  } else store.del("sos");
  const s = store.get("trip", null);
  if (!s) return;
  if (!(Date.now() - s.started < TRIP_TTL_MS)) return store.del("trip");
  api(`/api/trip/${s.id}`, null, 8000).then((v) => (v.ended ? store.del("trip") : offerResume(s)),
    (e) => (e.status === 404 ? store.del("trip") : offerResume(s)));  // offline: still offer; the end message retries
}
function offerResume(s) {
  openDrawer(`<h2 id="drawerTitle">You're still sharing a trip</h2>
    <p>SafeRoute closed on the way to ${esc(s.label || "your destination")}. Friends with your link have had no updates since.</p>
    <button class="btn btn-primary btn-block" id="resumeTrip">${icon("share")}Carry on sharing</button>
    <button class="btn btn-block" id="endSavedTrip">${icon("check")}I'm safe, end it</button>`);
  $("#resumeTrip").onclick = () => { closeDrawer(); resumeTrip(s); };
  $("#endSavedTrip").onclick = () => { closeDrawer(); store.del("trip"); endShare(s, true); toast("Trip ended. Friends see you arrived safely."); };
}
async function resumeTrip(s) {
  setPlace("to", s.dest, s.label);
  state.mode = s.mode; showMode();
  startWatching();
  const from = await currentPosition();
  if (!from) { toast("Turn on location to carry on sharing."); return offerResume(s); }
  toast("Finding your way from here…");
  try {
    const res = await api("/api/route?" + routeQuery(from, isoLocal(new Date()), 0), null, 60000);
    state.routes = res.routes; state.sel = "safest";
    await beginTrip(s, res.routes.find((x) => x.kind === state.sel) || res.routes[0], s);
  } catch (e) { toast(e.message); offerResume(s); }
}

async function keepScreenOn() {
  try { state.wakeLock = await navigator.wakeLock?.request("screen"); } catch {}
}
// the browser drops the lock whenever the page is hidden (sharing the link in WhatsApp), and the phone would then sleep
document.addEventListener("visibilitychange", () => { if (state.trip && document.visibilityState === "visible") keepScreenOn(); });
// a lost "ended" leaves friends told to check on her for hours, so keep trying while the page is open
function endShare(t, arrived = false, tries = 60) {
  api(`/api/trip/${t.id}`, { key: t.key, ended: true, arrived }).catch(() => tries && setTimeout(() => endShare(t, arrived, tries - 1), 10000));
}

function drawTripRoute() {
  const r = state.trip.route;
  routeLayer.clearLayers(); havenLayer.clearLayers();
  L.polyline(r.coords, { color: "#fff", weight: 12, opacity: 0.9 }).addTo(routeLayer);
  state.tripLine = L.polyline(r.coords, { color: COLOR[scoreClass(r.score)], weight: 8 }).addTo(routeLayer);
  drawPlaces(r);
}

// ---------- turn-by-turn ----------
const TURN_ANGLE = { depart: 0, straight: 0, "slight right": 45, right: 90, "slight left": -45, left: -90, "u-turn": 180 };
const turnIcon = (turn) => turn === "arrive" ? icon("flag") : `<svg aria-hidden="true" style="transform:rotate(${TURN_ANGLE[turn] || 0}deg)"><use href="#i-arrow"/></svg>`;
const speakDist = (m) => (m >= 1000 ? `${(m / 1000).toFixed(1)} kilometres` : `${Math.max(10, Math.round(m / 10) * 10)} metres`);
function speak(text) {
  if (store.get("muted", false) || !window.speechSynthesis) return;
  speechSynthesis.cancel();
  speechSynthesis.speak(Object.assign(new SpeechSynthesisUtterance(text), { rate: 1.02 }));
}
$("#muteBtn").onclick = () => {
  const m = !store.get("muted", false);
  store.set("muted", m);
  if (m) speechSynthesis?.cancel();
  $("#muteBtn").setAttribute("aria-pressed", m);
  $("#muteBtn").innerHTML = icon(m ? "mute" : "volume");
};
$("#muteBtn").innerHTML = icon(store.get("muted", false) ? "mute" : "volume");

function updateGuidance(pt) {
  const t = state.trip, r = t.route;
  const p = routeProgress(pt, r.coords);
  const done = r.length_m - p.left;
  const i = r.steps.findIndex((st) => st.dist > done + 5);
  const step = r.steps[i] || r.steps[r.steps.length - 1];
  const togo = Math.max(0, step.dist - done);
  const then = r.steps[i + 1];
  $("#navArrow").innerHTML = turnIcon(step.turn);
  $("#navArrow").classList.toggle("arrive", step.turn === "arrive");
  $("#navDist").textContent = fmtDist(togo);
  $("#navText").textContent = step.text;
  $("#navThen").textContent = then && then.dist - step.dist < 80 ? `Then ${then.text.charAt(0).toLowerCase()}${then.text.slice(1)}` : "";
  // say the first instruction once, warn at ~150 m, and again just before the turn
  if (!t.spoken.start) { t.spoken.start = 1; speak(`${r.steps[0].text}. Then in ${speakDist(togo)}, ${step.text.toLowerCase()}.`); }
  else if (togo < 30 && !t.spoken[i + "now"]) { t.spoken[i + "now"] = 1; speak(step.text); }
  else if (togo < 160 && togo > 60 && !t.spoken[i + "soon"]) { t.spoken[i + "soon"] = 1; speak(`In ${speakDist(togo)}, ${step.text.toLowerCase()}`); }
  return p;
}

map.on("dragstart", () => { if (state.trip) { state.follow = false; $("#recenterBtn").hidden = false; } });
$("#recenterBtn").onclick = () => { state.follow = true; $("#recenterBtn").hidden = true; if (state.here) map.setView(state.here, 18); };

async function reroute(pt) {
  const t = state.trip;
  if (Date.now() - t.lastReroute < 20000) return;
  t.lastReroute = Date.now();
  speak("Off route. Finding the recommended way from here.");
  toast("Off route. Finding the recommended way from here…");
  try {
    const res = await api("/api/route?" + routeQuery(pt, whenParam(), t.nextStop), null, 60000);
    if (state.trip !== t) return;
    t.route = res.routes.find((x) => x.kind === state.sel) || res.routes[0];
    t.spoken = { start: 1 };
    drawTripRoute();
    renderTrip();
    updateGuidance(pt);
  } catch (e) { toast(e.message); }
}

// Every few minutes while moving, re-score the way ahead for right now: shops shut, night falls, people report things.
// If another way from here is now clearly safer than the rest of the current route, switch to it.
const RECHECK_MS = 3 * 60000, SWITCH_BY = 10;
async function recheck(pt) {
  const t = state.trip;
  t.lastRecheck = Date.now();
  try {
    const res = await api("/api/route?" + routeQuery(pt, isoLocal(new Date()), t.nextStop), null, 60000);
    if (state.trip !== t) return;
    // the current route from here is the scanned way that stays on it (nearly every point within 25 m)
    const onRoute = (r) => r.coords.filter((c) => routeProgress(c, t.route.coords).off < 25).length >= 0.9 * r.coords.length;
    const mine = res.routes.find(onRoute), best = res.routes[0];
    if (!mine || mine === best || best.score < mine.score + SWITCH_BY) return;
    t.route = best;
    t.spoken = { start: 1 };
    drawTripRoute();
    renderTrip();
    updateGuidance(pt);
    speak("A safer way is available now. Switching your route.");
    toast(`Safer way found: ${best.score} vs ${mine.score} on your route now`, 5000);
    vibrate([200, 100, 200]);
  } catch {}  // keep the current route; the next check tries again
}

// Demo: walk the route at 4x walking speed so the trip can be shown without GPS
function simulateWalk() {
  const t = state.trip;
  if (!t) return;
  if (state.sim) { clearInterval(state.sim); state.sim = null; return renderTrip(); }
  let along = Math.max(0, t.route.length_m - routeProgress(state.here || t.route.coords[0], t.route.coords).left);
  state.sim = setInterval(() => {
    if (!state.trip) { clearInterval(state.sim); state.sim = null; return; }
    along += 1.4 * 4;
    const c = state.trip.route.coords;
    let left = along, pt = c[c.length - 1];
    for (let k = 0; k < c.length - 1; k++) {
      const d = metres(c[k], c[k + 1]);
      if (left <= d) { const f = left / d; pt = [c[k][0] + (c[k + 1][0] - c[k][0]) * f, c[k][1] + (c[k + 1][1] - c[k][1]) * f]; break; }
      left -= d;
    }
    onPosition({ coords: { latitude: pt[0], longitude: pt[1] } }, true);
  }, 1000);
  renderTrip();
}

function routeProgress(pt, coords) {
  let best = Infinity, idx = 0;
  for (let i = 0; i < coords.length - 1; i++) {
    const d = segDist(pt, coords[i], coords[i + 1]);
    if (d < best) { best = d; idx = i; }
  }
  let left = metres(pt, coords[idx + 1] || coords[idx]);
  for (let i = idx + 1; i < coords.length - 1; i++) left += metres(coords[i], coords[i + 1]);
  return { off: best, idx, left };
}

function renderTrip() {
  const t = state.trip, r = t.route;
  const p = state.here ? routeProgress(state.here, r.coords) : { left: r.length_m, idx: 0 };
  const done = Math.max(0, Math.min(100, 100 * (1 - p.left / Math.max(r.length_m, 1))));
  const speed = r.length_m / Math.max(60, r.minutes * 60);  // this route's own pace, so a drive isn't timed at walking speed
  const ahead = state.here ? r.havens.map((h) => ({ ...h, d: metres(state.here, h.pt) })).sort((a, b) => a.d - b.d)[0] : r.havens[0];
  renderSheet(`
    <div class="nav-head"><div style="flex:1"><h3>${Math.max(1, Math.round(p.left / speed / 60))} min · ${fmtDist(p.left)} left</h3>
      <p class="muted" style="margin:0">to ${esc(state.toLabel || "destination")}</p></div><span class="live">Sharing live</span></div>
    <div class="progress"><div style="width:${done}%"></div></div>
    <p class="muted" style="margin:0">Keep SafeRoute open with the screen on. If the phone locks, your friends' map stops updating and check-ins pause.</p>
    ${ahead ? `<div class="haven"><span class="ico">${icon("store")}</span><div><b>${esc(ahead.name)}</b><div class="muted">Open now${ahead.d ? ` · ${fmtDist(ahead.d)}` : ""}. Step in if anything feels off.</div></div></div>` : ""}
    ${r.mode && r.mode !== "walk" ? `<form class="form vehicle" id="vehicleForm"><input name="v" maxlength="20" autocomplete="off" placeholder="Cab, auto or bike-taxi number" aria-label="Vehicle number" value="${esc(t.vehicle || "")}">
      <button class="btn" type="submit">${t.vehicle ? "Update" : "Share"}</button></form>` : ""}
    <p class="muted" style="margin:0">How is it here right now? One tap, anonymous.</p>
    <div class="report-grid quick">${REPORTS.filter(([k]) => QUICK.includes(k)).map(([k, e, l]) => `<button data-quick="${k}"><span>${e}</span>${l}</button>`).join("")}</div>
    <div class="actions"><button class="btn btn-primary" id="safeBtn">${icon("check")}I've arrived safely</button>
      <button class="btn" id="tripShare" aria-label="Share live link again">${icon("share")}</button></div>
    <div class="actions" style="grid-template-columns:1fr 1fr"><button class="btn btn-ghost" id="simBtn">${icon("walk")}${state.sim ? "Stop simulation" : "Simulate walk"}</button>
      <button class="btn btn-ghost" id="endTrip">End trip</button></div>`);
  document.querySelectorAll("[data-quick]").forEach((b) => (b.onclick = () => {
    if (!state.here) return toast("Waiting for your location");
    reportType = b.dataset.quick;
    sendReport(state.here);
  }));
  $("#simBtn").onclick = simulateWalk;
  $("#safeBtn").onclick = () => endTrip(true);
  $("#endTrip").onclick = () => endTrip(false);
  $("#tripShare").onclick = () => shareText(`Follow my ${MODE[r.mode || "walk"].noun} live on SafeRoute:${t.vehicle ? ` I'm in vehicle ${t.vehicle}.` : ""}`, tripLink(t.id));
  $("#vehicleForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const v = e.target.v.value.trim().toUpperCase();
    try { await api(`/api/trip/${t.id}`, { key: t.key, vehicle: v }); } catch (err) { return toast(err.message); }
    t.vehicle = v;
    toast(v ? `Your live link now shows ${v}` : "Vehicle number removed");
    renderTrip();
  });
}

// Android Chrome tells the page the battery level; friends see it on the live map, and at 15% we offer a last-location text
// The factor that scored lowest, said as what is missing ("main road" alone reads as if the main road were the problem)
const WEAK_WHY = { "Main road": "it isn't a main road", "Lighting": "it is poorly lit", "People and open places": "few people or open places are around",
  "Public transport": "no bus stop or metro is near", "Shops and windows overlooking": "few shops or windows face the street",
  "Police and CCTV": "there is no police or CCTV nearby", "Footpath": "the footpath is poor", "Openness and ways out": "it is closed in, with few ways out" };
const LOW_BATTERY = 15;
navigator.getBattery?.().then((b) => (state.battery = b), () => {});
function lowBattery(level, pt) {
  const t = state.trip, contacts = store.get("contacts", []);
  const text = `My phone is at ${level}% battery. I'm on my way to ${state.toLabel || "my destination"}. Last location: https://maps.google.com/?q=${pt[0].toFixed(6)},${pt[1].toFixed(6)} Live:`;
  vibrate([200, 100, 200]);
  openDrawer(`<h2 id="drawerTitle">Battery at ${level}%</h2>
    <p>If your phone dies, your friends' map stops. Send them where you are now, while you can.</p>
    ${contacts.length ? `<a class="btn btn-primary btn-block" id="batterySms" href="${esc(smsLink(contacts, `${text} ${tripLink(t.id)}`))}">${icon("share")}Text my contacts</a>`
      : `<button class="btn btn-primary btn-block" id="batteryShare">${icon("share")}Share my location</button>`}
    <button class="btn btn-block" data-close>Not now</button>`);
  $("#batteryShare")?.addEventListener("click", () => { closeDrawer(); shareText(text, tripLink(t.id)); });
  $("#batterySms")?.addEventListener("click", closeDrawer);
}
function onTripPosition(pt) {
  const t = state.trip, r = t.route;
  const p = updateGuidance(pt);
  if (state.follow) map.setView(pt, Math.max(map.getZoom(), 17), { animate: true });
  if (metres(pt, t.lastMovePt || pt) > 15) { t.lastMovePt = pt; t.lastMoveAt = Date.now(); }
  if (Date.now() - t.lastPost > 10000) {
    t.lastPost = Date.now();
    const battery = state.battery ? Math.round(state.battery.level * 100) : null;
    api(`/api/trip/${t.id}`, { key: t.key, lat: pt[0], lon: pt[1], battery }).catch(() => {});
    if (battery !== null && battery <= LOW_BATTERY && !state.battery.charging && !t.batteryWarned) { t.batteryWarned = true; lowBattery(battery, pt); }
  }
  if (metres(pt, r.coords[r.coords.length - 1]) < 40) return endTrip(true, true);
  const stop = state.stops.filter((s) => s.pt)[t.nextStop];
  if (stop && metres(pt, stop.pt) < 40) { t.nextStop++; speak(`You've reached ${stop.label || "your stop"}.`); toast(`Reached ${stop.label || "your stop"}`); }
  if (Date.now() - t.lastRecheck > RECHECK_MS) recheck(pt);
  t.offCount = p.off > 40 ? t.offCount + 1 : 0;
  if (t.offCount >= 3) { t.offCount = 0; reroute(pt); checkIn("You seem to have left your route."); }
  renderTrip();
}

setInterval(() => {
  const t = state.trip;
  if (!t || !$("#checkin").hidden || !$("#sosOverlay").hidden || Date.now() < t.nextCheck) return;
  const buffer = store.get("buffer", 10) * 60000;
  if (Date.now() - t.lastMoveAt > 4 * 60000) checkIn("You haven't moved for a few minutes.");
  else if (Date.now() - t.started > t.route.minutes * 60000 * 1.5 + buffer) checkIn("You're taking longer than expected.");
}, 5000);

async function endTrip(safe, auto) {
  const t = state.trip;
  if (!t) return;
  state.trip = null;
  store.del("trip");
  state.routes = [];
  clearInterval(state.sim); state.sim = null; clearInterval(state.beat);
  document.body.classList.remove("navigating");
  $("#navBanner").hidden = true; $("#recenterBtn").hidden = true;
  if (safe) speak("You have arrived.");
  endShare(t, !!safe);
  state.wakeLock?.release?.().catch(() => {});
  vibrate(200);
  const contacts = store.get("contacts", []);
  renderSheet(`<div class="empty"><div class="badge" style="background:var(--safe-soft);color:var(--safe)">${icon("check")}</div>
    <div><h3>${safe ? (auto ? "You've arrived" : "Glad you're safe") : "Trip ended"}</h3><p class="muted">Live sharing has stopped.</p></div></div>
    ${safe && contacts.length ? `<a class="btn btn-primary btn-block" style="margin-top:12px" href="${esc(smsLink(contacts, "I've reached safely 🙂 (sent from SafeRoute)"))}">Tell my contacts I'm safe</a>` : ""}
    <div id="feel" style="margin-top:12px"><p class="muted">How did this route feel?</p>
      <div style="display:flex;gap:8px">${[["safe", "Safe"], ["uneasy", "Uneasy"], ["unsafe", "Unsafe"]].map(([k, v]) => `<button class="btn" style="flex:1" data-feel="${k}">${v}</button>`).join("")}</div></div>
    <button class="btn btn-block" style="margin-top:8px" id="newTrip">Plan another trip</button>`);
  // one tap teaches the route model: only the route's measures, the hour and the rough area are sent, never the trip itself
  document.querySelectorAll("[data-feel]").forEach((b) => b.onclick = () => {
    const r = t.route, when = new Date(t.started);
    api("/api/route-feel", { feel: b.dataset.feel, mid: r.coords[Math.floor(r.coords.length / 2)], hour: when.getHours(),
      weekend: [0, 6].includes(when.getDay()), measures: { ...r.stats, length_m: r.length_m, unrated_pct: r.unrated_pct } }).catch(() => {});
    $("#feel").innerHTML = '<p class="muted">Thanks, that helps SafeRoute learn.</p>';
  });
  $("#newTrip").onclick = () => { state.to = null; $("#toInput").value = ""; setMarker("to", null); renderIdle(); };
}

// ---------- check-in ----------
let checkTimer = null;
function checkIn(why) {
  if (state.trip) state.trip.nextCheck = Date.now() + 3 * 60000;
  $("#checkWhy").textContent = why;
  $("#checkin").hidden = false;
  vibrate([300, 150, 300, 150, 300]);
  beep();
  let left = 60;
  $("#checkSecs").textContent = left;
  clearInterval(checkTimer);
  checkTimer = setInterval(() => {
    left -= 1; $("#checkSecs").textContent = left;
    if (left % 10 === 0) { vibrate(400); beep(); }
    if (left <= 0) { closeCheckIn(); openSOS(); }
  }, 1000);
  $("#checkOk").focus();
}
function closeCheckIn() { clearInterval(checkTimer); $("#checkin").hidden = true; }
$("#checkOk").onclick = () => { closeCheckIn(); if (state.trip) { state.trip.lastMoveAt = Date.now(); state.trip.started = Date.now() - state.trip.route.minutes * 30000; } toast("Okay, we'll keep watching your trip."); };
$("#checkHelp").onclick = () => { closeCheckIn(); openSOS(true); };

// ---------- SOS ----------
const sosBtn = $("#sosBtn");
let holdTimer = null;
sosBtn.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  sosBtn.classList.add("holding");
  vibrate(30);
  holdTimer = setTimeout(() => { sosBtn.classList.remove("holding"); openSOS(); }, 1500);
});
["pointerup", "pointerleave", "pointercancel"].forEach((ev) => sosBtn.addEventListener(ev, () => {
  if (holdTimer && sosBtn.classList.contains("holding")) toast("Press and hold SOS to text your contacts");
  clearTimeout(holdTimer); holdTimer = null; sosBtn.classList.remove("holding");
}));
sosBtn.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openSOS(); } });
sosBtn.addEventListener("contextmenu", (e) => e.preventDefault());

let sosTimer = null;
// an alert replaces the countdown text, so reopening SOS while it is still up (a missed check-in) must put it back,
// or the countdown stops at 5, never alerts, and Escape can't close it
function resetSOSText() {
  $("#sosTitle").textContent = "SOS message";
  $("#sosSub").innerHTML = 'Your messages app opens in <b id="sosSecs">5</b> seconds with your location written in. Tap cancel if you\'re OK.';
}
async function openSOS(now = false) {
  resetSOSText();
  $("#sosOverlay").hidden = false;
  vibrate([500, 200, 500]);
  let left = now ? 0 : 5;
  const tick = () => {
    $("#sosCount").textContent = left > 0 ? left : "SOS";
    $("#sosCount").classList.toggle("done", left <= 0);
    const secs = $("#sosSecs");  // gone if the previous alert, still finding a location, rewrote the text after a reopen
    if (secs) secs.textContent = left;
    if (left <= 0) { clearInterval(sosTimer); alertContacts(); }
    left -= 1;
  };
  clearInterval(sosTimer);
  tick();
  if (!now) sosTimer = setInterval(tick, 1000);
  $("#sosCancel").focus();
  startWatching();
  const pt = await currentPosition(5000);
  if (pt) {
    const hv = await api(`/api/havens?near=${pt.join(",")}&at=${encodeURIComponent(isoLocal(new Date()))}`).catch(() => []);
    $("#sosHavens").innerHTML = hv.length ? `<b>Nearest open places</b><br>${hv.slice(0, 3).map((h) => `${esc(h.name)} · ${fmtDist(h.distance_m)}`).join("<br>")}` : "";
  }
}
const MEDICAL = [["blood", "Blood group"], ["conditions", "Conditions"], ["allergies", "Allergies"], ["meds", "Medication"]];
// the server asks Gemini to put the critical facts first; any failure or slow answer keeps the plain text
const reword = (text) => api("/api/sos-text", { text }, 5000).then((r) => r.text || text, () => text);
async function alertContacts(medical = false) {
  const contacts = store.get("contacts", []);
  $("#sosTitle").textContent = "Getting your message ready";
  $("#sosSub").textContent = "Finding your location. If you're in danger, call 112 now.";
  const pt = await currentPosition(5000);
  let link = "";
  try {
    // short timeout: on a weak signal the text must not wait for the live link
    if (!state.trip && (pt || state.to)) {
      const t = await createTrip(pt || state.to, 0, 4000); state.sosTrip = t; link = tripLink(t.id);
      store.set("sos", { id: t.id, key: t.key, started: Date.now() });  // opening the messages app may get this page killed
    }
    else link = tripLink(state.trip.id);
  } catch {}
  const maps = pt ? `https://maps.google.com/?q=${pt[0].toFixed(6)},${pt[1].toFixed(6)}` : "";
  const who = store.get("myName", "me") || "me", where = `${link ? "Live location: " + link : ""} ${maps}`;
  const med = store.get("medical", {});
  const facts = MEDICAL.filter(([k]) => med[k]).map(([k, l]) => `${l}: ${med[k]}.`).join(" ");
  const body = medical
    ? await reword(`Medical emergency: ${who === "me" ? "I need" : who + " needs"} an ambulance. ${facts} ${where}`.replace(/\s+/g, " ").trim())
    : `SOS from ${who}: I need help.${state.trip?.vehicle ? ` I'm in vehicle ${state.trip.vehicle}.` : ""} ${where}`.trim();
  // a web page can't send a text or call by itself: it opens the messages app or share sheet, and the user presses Send
  $("#sosTitle").textContent = contacts.length ? "Press Send in your messages app" : "Choose who to send it to";
  $("#sosSub").textContent = `${contacts.length ? "Your text is written, but it only goes out when you press Send." : "Send it from the share menu, or paste it into a chat if it was copied."} ${
    link ? "The link shows where you are while SafeRoute stays open on this screen." : pt ? "It holds your current position only, there's no live link." : "We couldn't find your location, so tell them where you are."} If you're in danger, call 112.`;
  if (contacts.length) location.href = smsLink(contacts, body);
  else shareText(body, link);
  if (state.sosTrip && !state.trip) pingSOS();
}
// keep the SOS trip's dot moving while the screen is open
function pingSOS() {
  clearInterval(state.sosPing);
  state.sosPing = setInterval(async () => {
    const p = await currentPosition(5000);
    if (p && state.sosTrip) api(`/api/trip/${state.sosTrip.id}`, { key: state.sosTrip.key, lat: p[0], lon: p[1] }).catch(() => {});
  }, 15000);
}
// she sent an SOS and the phone closed SafeRoute: the link friends got starts moving again without a tap
function resumeSOS(s) {
  state.sosTrip = s;
  $("#sosOverlay").hidden = false;
  $("#sosCount").textContent = "SOS"; $("#sosCount").classList.add("done");
  $("#sosTitle").textContent = "Your SOS link is still live";
  $("#sosSub").textContent = "People you sent it to see where you are while SafeRoute stays open. Tap \"I'm OK, cancel\" when you're safe. If you're in danger, call 112.";
  $("#sosCancel").focus();
  startWatching();
  pingSOS();
}
const alertNow = (medical) => { clearInterval(sosTimer); $("#sosCount").textContent = "SOS"; $("#sosCount").classList.add("done"); alertContacts(medical); };
$("#sosAlertNow").onclick = () => alertNow(false);
$("#sosMedical").onclick = () => alertNow(true);
$("#sosCancel").onclick = () => {
  clearInterval(sosTimer); clearInterval(state.sosPing); stopSiren();
  if (state.sosTrip) { endShare(state.sosTrip); state.sosTrip = null; }
  store.del("sos");
  $("#sosOverlay").hidden = true;
  resetSOSText();
  sosBtn.focus();
};
// alertdialog: Escape cancels, and Tab cycles inside it instead of reaching the map behind
$("#sosOverlay").addEventListener("keydown", (e) => {
  if (e.key === "Escape") return $("#sosCancel").click();
  const f = $("#sosOverlay").querySelectorAll("a[href], button"), end = e.shiftKey ? f[0] : f[f.length - 1];
  if (e.key === "Tab" && document.activeElement === end) { e.preventDefault(); (e.shiftKey ? f[f.length - 1] : f[0]).focus(); }
});

// ---------- sound: siren, beeps, ringtone ----------
let audio = null, siren = null, ring = null;
const ctx = () => (audio ||= new (window.AudioContext || window.webkitAudioContext)());
function beep() {
  try {
    const a = ctx(), o = a.createOscillator(), g = a.createGain();
    o.frequency.value = 880; g.gain.value = 0.3; o.connect(g).connect(a.destination);
    o.start(); o.stop(a.currentTime + 0.25);
  } catch {}
}
function stopSiren() { if (siren) { siren.stop(); siren = null; } $("#sirenBtn").setAttribute("aria-pressed", "false"); }
$("#sirenBtn").onclick = () => {
  if (siren) return stopSiren();
  const a = ctx(), o = a.createOscillator(), lfo = a.createOscillator(), depth = a.createGain(), g = a.createGain();
  o.type = "square"; o.frequency.value = 1000;
  lfo.frequency.value = 1.5; depth.gain.value = 400;
  lfo.connect(depth).connect(o.frequency);
  g.gain.value = 1; o.connect(g).connect(a.destination);
  o.start(); lfo.start();
  siren = { stop() { o.stop(); lfo.stop(); } };
  $("#sirenBtn").setAttribute("aria-pressed", "true");
};
function startRing() {
  try {
    const a = ctx(), g = a.createGain(), o1 = a.createOscillator(), o2 = a.createOscillator();
    o1.frequency.value = 440; o2.frequency.value = 480; g.gain.value = 0;
    o1.connect(g); o2.connect(g); g.connect(a.destination);
    o1.start(); o2.start();
    const t0 = a.currentTime;
    for (let i = 0; i < 20; i++) { g.gain.setValueAtTime(0.15, t0 + i * 6); g.gain.setValueAtTime(0, t0 + i * 6 + 2); }
    ring = { stop() { o1.stop(); o2.stop(); } };
  } catch {}
  vibrate([1000, 500, 1000, 500, 1000, 500, 1000]);
}
function stopRing() { ring?.stop(); ring = null; vibrate(0); }

// ---------- fake call ----------
let callTimer = null;
function fakeCall() {
  const name = store.get("caller", "Mom");
  $("#callerName").textContent = name;
  $("#callerInitial").textContent = name.trim()[0]?.toUpperCase() || "?";
  $("#callStatus").textContent = "mobile · incoming call";
  $("#callActions").innerHTML = `<button class="round decline" id="declineCall" aria-label="Decline">${icon("phone")}</button><button class="round accept" id="acceptCall" aria-label="Accept">${icon("phone")}</button>`;
  $("#fakeCall").hidden = false;
  startRing();
  $("#acceptCall").onclick = () => {
    stopRing();
    let s = 0;
    $("#callActions").innerHTML = `<button class="round decline" id="declineCall" aria-label="Hang up">${icon("phone")}</button>`;
    $("#declineCall").onclick = endCall;
    clearInterval(callTimer);
    callTimer = setInterval(() => { s++; $("#callStatus").textContent = `${pad(Math.floor(s / 60))}:${pad(s % 60)}`; }, 1000);
    $("#callStatus").textContent = "00:00";
  };
  $("#declineCall").onclick = endCall;
}
function endCall() { stopRing(); clearInterval(callTimer); $("#fakeCall").hidden = true; }
$("#fakeCallBtn").onclick = () => { $("#sosCancel").click(); fakeCall(); };

// ---------- reports ----------
const REPORTS = [
  ["lights_on", "💡", "Street is lit"], ["broken_light", "🌑", "Dark or broken light"],
  ["shops_open", "🏪", "Shops open now"], ["shops_closed", "🔒", "Shops closed now"],
  ["people_around", "👥", "People around"], ["deserted", "🚶", "Deserted"],
  ["felt_unsafe", "👀", "Felt unsafe"], ["harassment", "🚫", "Harassment"], ["felt_safe", "✅", "Felt safe"],
  ["no_footpath", "🚧", "No footpath"], ["dogs", "🐕", "Stray dogs"], ["flooded", "🌊", "Flooded"],
];
const QUICK = ["people_around", "deserted", "shops_open", "shops_closed"];  // the foot-traffic taps offered while navigating
$("#reportBtn").onclick = () => {
  openDrawer(`
    <h2 id="drawerTitle">Report something</h2>
    <p>Anonymous, and it updates scores for everyone straight away. You count once per street for each kind of report. Light reports only count after dark.</p>
    <div class="report-grid">${REPORTS.map(([k, e, l]) => `<button data-type="${k}" aria-pressed="false"><span>${e}</span>${l}</button>`).join("")}</div>
    <div class="sticky-actions">
      <button class="btn btn-primary btn-block" id="reportHere" disabled>${icon("locate")}At my location</button>
      <button class="btn btn-block" id="reportMap" disabled>${icon("flag")}Pick the spot on the map</button>
    </div>`);
  let type = null;
  document.querySelectorAll(".report-grid button").forEach((b) => (b.onclick = () => {
    type = b.dataset.type;
    document.querySelectorAll(".report-grid button").forEach((x) => x.setAttribute("aria-pressed", x === b));
    $("#reportHere").disabled = $("#reportMap").disabled = false;
  }));
  $("#reportHere").onclick = async () => {
    closeDrawer();
    reportType = type;
    const p = await currentPosition();
    if (p) sendReport(p); else { reportType = null; toast("Couldn't get your location. Pick the spot on the map instead."); }
  };
  $("#reportMap").onclick = () => { closeDrawer(); reportType = type; $("#reportBtn").classList.add("on"); toast("Tap where it happened", 6000); };
};
// a random id made once on this phone, so people sharing one network address still count as separate reporters
function deviceId() {
  let id = store.get("device", "");
  if (!id) { id = crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2) + Date.now(); store.set("device", id); }
  return id;
}
async function sendReport(pt) {
  const type = reportType;
  reportType = null; $("#reportBtn").classList.remove("on");
  try {
    await api("/api/report", { lat: pt[0], lon: pt[1], type, at: isoLocal(new Date()), device: deviceId() });
    toast("Thanks. Your report is helping others get home safer.");
    if (state.heatOn) loadHeat();
    if (state.routes.length && !state.trip) maybeRoute();
  } catch (e) { toast(e.message); }
}

// ---------- safety map ----------
let heatTimer = null, heatSeq = 0;
const loadHeatSoon = () => { clearTimeout(heatTimer); heatTimer = setTimeout(loadHeat, 400); };
async function loadHeat() {
  if (map.getZoom() < 15) { heatLayer?.remove(); heatLayer = null; return toast("Zoom in to see the safety map"); }
  const seq = ++heatSeq, b = map.getBounds();
  const bbox = [b.getSouth(), b.getWest(), b.getNorth(), b.getEast()].map((v) => v.toFixed(5)).join(",");
  let segs;
  try { segs = await api("/api/heat?" + new URLSearchParams({ bbox, at: whenParam() })); } catch (e) { return toast(e.message); }
  if (seq !== heatSeq || !state.heatOn) return;
  heatLayer?.remove();
  heatLayer = L.layerGroup(segs.map(([a, b, c, d, s, conf]) => conf < MIN_CONF
    ? L.polyline([[a, b], [c, d]], { color: COLOR.none, weight: 3, opacity: 0.8, dashArray: "4 6", interactive: false })
    : L.polyline([[a, b], [c, d]], { color: COLOR[scoreClass(s)], weight: 4, opacity: conf >= 0.5 ? 0.85 : 0.5, interactive: false }))).addTo(map);
  routeLayer.eachLayer((l) => l.bringToFront?.());
}
async function explainStreet(pt) {
  let x;
  try { x = await api("/api/explain?" + new URLSearchParams({ at_pt: pt.join(","), at: whenParam() })); } catch (e) { return toast(e.message); }
  const rows = x.factors.map((f) => `<tr><td>${esc(f.factor)}</td><td>${f.score === null ? '<span class="muted">No data</span>' : f.score}</td><td>${esc(f.sources.join(", ") || "—")}</td></tr>`).join("");
  L.popup({ maxWidth: 320 }).setLatLng(pt).setContent(`<b>${esc(cap(x.name))}</b><br>
    ${x.confidence_level === "none" ? "Not rated" : `Score ${x.score}`} · ${CONF[x.confidence_level]} (${Math.round(x.confidence * 100)}% measured)
    <table class="explain"><tr><th>Factor</th><th>Score</th><th>Data</th></tr>${rows}</table>`).openOn(map);
}
$("#heatBtn").onclick = () => {
  state.heatOn = !state.heatOn;
  $("#heatBtn").setAttribute("aria-pressed", state.heatOn);
  $("#legend").hidden = !state.heatOn;
  if (state.heatOn) { loadHeat(); toast(`Safety map for ${timeLabel().toLowerCase()}. Tap a street to see its data.`); } else { heatLayer?.remove(); heatLayer = null; }
};

// ---------- drawer, settings, onboarding ----------
function openDrawer(html) {
  $("#drawerBody").innerHTML = html;
  $("#drawer").hidden = false;
  if (matchMedia("(pointer: fine)").matches) $("#drawer").querySelector("input, button:not(.close)")?.focus();  // on phones focus pops the keyboard
}
function closeDrawer() { $("#drawer").hidden = true; }
$("#drawer").addEventListener("click", (e) => { if (e.target.id === "drawer" || e.target.closest("[data-close]")) closeDrawer(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("#drawer").hidden) closeDrawer(); });

function contactsHtml() {
  const list = store.get("contacts", []);
  return (list.length ? list.map((c, i) => `<div class="contact"><span class="avatar-s">${esc(c.name[0]?.toUpperCase() || "?")}</span><div><b>${esc(c.name)}</b><small>${esc(c.phone)}</small></div>
    <button class="icon-btn" data-del="${i}" aria-label="Remove ${esc(c.name)}" style="box-shadow:none">${icon("trash")}</button></div>`).join("")
    : `<p class="muted">No contacts yet. SOS writes a text with your location to the people you add here, and you press Send.</p>`) +
    `<form class="form" id="contactForm"><input name="name" placeholder="Name" required maxlength="40" aria-label="Contact name">
     <input name="phone" type="tel" placeholder="Phone" required pattern="[\\d\\s\\+\\-\\(\\)]{6,}" aria-label="Contact phone">
     <button class="btn btn-primary" type="submit">${icon("user")}Add contact</button></form>`;
}
function bindContacts(rerender) {
  $("#contactForm").onsubmit = (e) => {
    e.preventDefault();
    const f = new FormData(e.target);
    const list = store.get("contacts", []);
    list.push({ name: f.get("name").trim(), phone: f.get("phone").trim() });
    store.set("contacts", list);
    rerender();
  };
  document.querySelectorAll("[data-del]").forEach((b) => (b.onclick = () => {
    const list = store.get("contacts", []);
    list.splice(+b.dataset.del, 1);
    store.set("contacts", list);
    rerender();
  }));
}
function savedHtml() {
  const s = store.get("saved", {}), set = Object.keys(SAVED).filter((k) => s[k]);
  return set.length ? set.map((k) => `<div class="contact"><span class="avatar-s">${SAVED[k][0]}</span><div><b>${SAVED[k]}</b><small>${esc(s[k].label)}</small></div>
    <button class="icon-btn" data-unsave="${k}" aria-label="Forget ${SAVED[k]}" style="box-shadow:none">${icon("trash")}</button></div>`).join("")
    : `<p class="muted">Tap "Set home" or "Set work" on the start screen. They stay on this phone.</p>`;
}
function openSettings() {
  const sel = (id, val, opts) => `<select id="${id}" class="input">${opts.map(([v, l]) => `<option value="${v}" ${String(v) === String(val) ? "selected" : ""}>${l}</option>`).join("")}</select>`;
  openDrawer(`
    <h2 id="drawerTitle">Settings</h2>
    <h3 style="font-size:16px;margin-top:6px">Trusted contacts</h3>
    <div id="contactsBox" style="display:grid;gap:8px">${contactsHtml()}</div>
    <h3 style="font-size:16px;margin-top:6px">Saved places</h3>
    <div id="savedBox" style="display:grid;gap:8px">${savedHtml()}</div>
    <div class="row"><label for="myName">Your name in alerts</label><input id="myName" class="input" style="width:50%" maxlength="40" value="${esc(store.get("myName", ""))}"></div>
    <h3 style="font-size:16px;margin-top:6px">Medical info for ambulance alerts</h3>
    ${MEDICAL.map(([k, l]) => `<div class="row"><label for="med_${k}">${l}</label><input id="med_${k}" class="input" style="width:50%" maxlength="120" value="${esc(store.get("medical", {})[k] || "")}"></div>`).join("")}
    <p class="muted">Added only to the SOS ambulance alert. It's stored on this phone; when you send that alert it passes through SafeRoute's server (and Google Gemini, if set up) to be worded, and isn't kept.</p>
    <div class="row"><label for="buffer">Check in if I'm late by</label>${sel("buffer", store.get("buffer", 10), [[5, "5 min"], [10, "10 min"], [15, "15 min"], [30, "30 min"]])}</div>
    <div class="row"><label for="caller">Fake caller name</label><input id="caller" class="input" style="width:50%" maxlength="30" value="${esc(store.get("caller", "Mom"))}"></div>
    <div class="row"><span>Fake call</span><button class="btn" id="fakeIn10">Ring me in 10 s</button></div>
    <div class="row"><label for="extra">Consider routes up to</label>${sel("extra", store.get("extra", ""), [["", "Any reasonable detour"], [5, "5 min longer"], [10, "10 min longer"], [15, "15 min longer"], [20, "20 min longer"]])}</div>
    <h3 style="font-size:16px;margin-top:6px">More of these on my way</h3>
    ${Object.entries(PRIORITY).map(([k, l]) => `<div class="row prio-row"><label for="prio-${k}">${l} <span class="muted" id="prio-${k}-v"></span></label>
      <input type="range" id="prio-${k}" data-prio="${k}" min="0" max="3" step="1" value="${store.get("prefer", {})[k] || 0}"></div>`).join("")}
    <div class="row"><label for="theme">Appearance</label>${sel("theme", store.get("theme", "system"), [["system", "Automatic"], ["light", "Light"], ["dark", "Dark"]])}</div>
    <div class="row"><span>Your data</span><button class="btn" id="wipe">Delete everything</button></div>
    <p class="muted">Your contacts and settings stay on this phone. Trip locations are deleted from the server when a trip ends, and 12 hours after it started at the latest. We never sell location data.</p>`);
  const rerender = () => { $("#contactsBox").innerHTML = contactsHtml(); bindContacts(rerender); };
  bindContacts(rerender);
  const bindSaved = () => document.querySelectorAll("[data-unsave]").forEach((b) => (b.onclick = () => {
    const s = store.get("saved", {});
    delete s[b.dataset.unsave];
    store.set("saved", s);
    $("#savedBox").innerHTML = savedHtml(); bindSaved();
    if (!state.to && !state.trip) renderIdle();
  }));
  bindSaved();
  $("#myName").onchange = (e) => store.set("myName", e.target.value.trim());
  $("#caller").onchange = (e) => store.set("caller", e.target.value.trim() || "Mom");
  $("#buffer").onchange = (e) => store.set("buffer", +e.target.value);
  MEDICAL.forEach(([k]) => ($(`#med_${k}`).onchange = (e) => store.set("medical", { ...store.get("medical", {}), [k]: e.target.value.trim() })));
  $("#theme").onchange = (e) => { store.set("theme", e.target.value); applyTheme(); setBaseMap(); };
  $("#extra").onchange = (e) => { store.set("extra", e.target.value); if (state.to) maybeRoute(); };
  const LEVEL = ["Don't mind", "A little", "More", "Most"];
  document.querySelectorAll("[data-prio]").forEach((input) => {
    const show = () => { $(`#prio-${input.dataset.prio}-v`).textContent = LEVEL[input.value]; };
    show();
    input.oninput = show;
    input.onchange = () => { store.set("prefer", { ...store.get("prefer", {}), [input.dataset.prio]: +input.value }); if (state.to && !state.trip) maybeRoute(); };
  });
  $("#fakeIn10").onclick = () => { closeDrawer(); toast("Fake call in 10 seconds. You can lock your screen."); setTimeout(fakeCall, 10000); };
  $("#wipe").onclick = () => { if (confirm("Delete your contacts and settings from this phone?")) { try { Object.keys(localStorage).filter((k) => k.startsWith("sr.")).forEach((k) => localStorage.removeItem(k)); } catch {} location.reload(); } };
}
$("#settingsBtn").onclick = openSettings;

function showMode() { document.querySelectorAll(".modes [data-mode]").forEach((b) => b.setAttribute("aria-checked", b.dataset.mode === state.mode)); }
document.querySelectorAll(".modes [data-mode]").forEach((b) => (b.onclick = () => {
  if (state.trip || state.mode === b.dataset.mode) return;
  state.mode = b.dataset.mode; store.set("mode", state.mode); showMode();
  if (state.to) maybeRoute();
}));
showMode();

function onboarding(step = 0) {
  const dots = `<div class="steps">${[0, 1, 2].map((i) => `<i class="${i === step ? "on" : ""}"></i>`).join("")}</div>`;
  const pages = [
    `<div class="hero-ico">${icon("shield")}</div><h2 id="drawerTitle">Get there the safer way</h2>
     <p class="stat-line"><b>52%</b> of urban Indian women say they always or often feel unsafe walking alone at night. <span class="muted">(YouGov survey)</span></p>
     <p>SafeRoute checks every street on your walk, ride or drive for lighting, open shops, police, CCTV, isolated stretches and reports from people like you, for the moment you'll be there.</p>
     <button class="btn btn-primary btn-block" data-next>Continue</button>`,
    `<div class="hero-ico">${icon("check")}</div><h2 id="drawerTitle">Private by design</h2>
     <ul class="promise"><li>${icon("check")}No account needed</li><li>${icon("check")}Contacts never leave your phone</li>
     <li>${icon("check")}Live location only while you share a trip, deleted when it ends</li><li>${icon("check")}We never sell your data</li></ul>
     <button class="btn btn-primary btn-block" data-next>Continue</button>`,
    `<div class="hero-ico">${icon("user")}</div><h2 id="drawerTitle">Who should we alert?</h2>
     <p>When you hold SOS or miss a check-in, SafeRoute texts your live location to these people.</p>
     <div id="contactsBox" style="display:grid;gap:8px">${contactsHtml()}</div>
     <button class="btn btn-primary btn-block" id="finishOnboard">${icon("locate")}Done, use my location</button>
     <button class="btn btn-ghost btn-block" id="skipOnboard">Skip for now</button>`,
  ];
  openDrawer(pages[step] + dots);
  $("#drawer .close").hidden = step < 2;
  $("[data-next]")?.addEventListener("click", () => onboarding(step + 1));
  if (step === 2) {
    const rerender = () => { $("#contactsBox").innerHTML = contactsHtml(); bindContacts(rerender); };
    bindContacts(rerender);
    const finish = (locate) => { store.set("onboarded", true); $("#drawer .close").hidden = false; closeDrawer(); if (locate) $("#locateBtn").click(); renderIdle(); };
    $("#finishOnboard").onclick = () => finish(true);
    $("#skipOnboard").onclick = () => finish(false);
  }
}

// ---------- install (PWA) ----------
const isIOS = () => /iphone|ipad|ipod/i.test(navigator.userAgent);
const standalone = () => matchMedia("(display-mode: standalone)").matches || navigator.standalone;
addEventListener("beforeinstallprompt", (e) => { e.preventDefault(); state.installPrompt = e; if (!state.to) renderIdle(); });
if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js?v=35").catch(() => {});

// ---------- start ----------
renderIdle();
if (!store.get("onboarded", false)) onboarding();
else checkSavedTrip();
if (store.get("onboarded", false) && navigator.permissions) navigator.permissions.query({ name: "geolocation" }).then((p) => { if (p.state === "granted") { startWatching(); currentPosition().then(() => !state.to && renderIdle()); } }).catch(() => {});
const params = new URLSearchParams(location.search);
if (params.get("sos") === "1") openSOS();
