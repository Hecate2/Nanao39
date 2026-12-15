/* 四国军棋 web UI: lobby, setup, play, AI advice. */

const FULL = ["军旗","地雷","炸弹","工兵","排长","连长","营长","团长","旅长","师长","军长","司令"];
const PRESETS = {
  full: FULL,
  short: ["旗","雷","炸","兵","排","连","营","团","旅","师","军","司"],
  num: ["旗","雷","炸","32","33","34","35","36","37","38","39","40"],
};
const SEAT_COLOR = ["#1d4ed8", "#dc2626", "#0891b2", "#ea580c"];
const SEAT_NAME = ["北", "东", "南", "西"];
// Quarter turns (clockwise) that bring each four-country camp to the bottom.
const VIEW_TURN = [2, 1, 0, 3];
const PIECE_SET = [1, 2,2,2, 3,3, 4,4,4, 5,5,5, 6,6,6, 7,7, 8,8, 9,9, 10,10, 11, 12];

const S = {
  room: null, key: null, seat: 0, viewer: 0,
  board: null, geom: null, state: null, version: -1,
  names: loadNames(), sel: null, advice: null, setup: null,
  busy: false, lastPly: 0,
};

function loadNames() {
  try {
    const raw = localStorage.getItem("junqi.names");
    if (raw) {
      const v = JSON.parse(raw);
      if (Array.isArray(v) && v.length === 12) return v;
    }
  } catch (e) {}
  return PRESETS.short.slice();
}

function $(id) { return document.getElementById(id); }

async function api(path, body) {
  const opt = body
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : {};
  const r = await fetch(path, opt);
  const text = await r.text();
  let j;
  try { j = JSON.parse(text); } catch (e) { throw new Error(text.slice(0, 120) || "bad response"); }
  if (j.error) throw new Error(j.error);
  return j;
}

/* ---------- geometry ---------- */

function buildGeom(board) {
  const U = 46, pad = 30;
  let minX = 99, maxX = -99, minY = 99, maxY = -99;
  for (const n of board.nodes) {
    minX = Math.min(minX, n.x); maxX = Math.max(maxX, n.x);
    minY = Math.min(minY, n.y); maxY = Math.max(maxY, n.y);
  }
  const X = {}, Y = {}, info = {};
  for (const n of board.nodes) {
    X[n.id] = (n.x - minX) * U + pad;
    Y[n.id] = (n.y - minY) * U + pad;
    info[n.id] = n;
  }
  return { U, X, Y, info, W: (maxX - minX) * U + pad * 2, H: (maxY - minY) * U + pad * 2 };
}

// The two-country map only has seats 0 and 2, with seat 2 already at the bottom.
function viewTurn(map, seat) {
  return map === "two" ? (seat === 0 ? 2 : 0) : (VIEW_TURN[seat] || 0);
}

// Rotate the drawn board so the viewer's camp is always at the bottom. Node
// ids are unchanged, so clicks, setup, moves and AI advice still use engine ids.
function viewGeometry() {
  const g = S.geom;
  const turn = viewTurn(S.board.map, S.viewer);
  const cx = g.W / 2, cy = g.H / 2;
  const X = {}, Y = {};
  for (const n of S.board.nodes) {
    const dx = g.X[n.id] - cx, dy = g.Y[n.id] - cy;
    if (turn === 1) { X[n.id] = cx - dy; Y[n.id] = cy + dx; }
    else if (turn === 2) { X[n.id] = cx - dx; Y[n.id] = cy - dy; }
    else if (turn === 3) { X[n.id] = cx + dy; Y[n.id] = cy - dx; }
    else { X[n.id] = g.X[n.id]; Y[n.id] = g.Y[n.id]; }
  }
  return { X, Y, W: turn % 2 ? g.H : g.W, H: turn % 2 ? g.W : g.H };
}

function seatName(seat) {
  return SEAT_NAME[(seat + viewTurn(S.board.map, S.viewer)) % 4];
}

function pieceLabel(code) {
  if (code >= 1 && code <= 12) return S.names[code - 1] || "?";
  return "?";
}

function labelSize(text) {
  const n = [...String(text)].length;
  if (n >= 4) return 11;
  if (n === 3) return 12.5;
  if (n === 2) return 15;
  return 18;
}

/* ---------- drawing ---------- */

function drawBoard() {
  const b = S.board;
  if (!b) return;
  const g = viewGeometry();
  const st = S.state;
  const pieces = {};
  if (st && st.nodes) for (const n of st.nodes) pieces[n.id] = n;

  const targets = new Set();
  const sel = S.sel;
  if (st && st.legal && sel != null) {
    for (const [f, t] of st.legal) if (f === sel) targets.add(t);
  }

  let out = `<defs></defs>`;
  out += `<g stroke="#c3ccdf" stroke-width="2">`;
  for (const [a, c] of b.roads) {
    out += `<line x1="${g.X[a]}" y1="${g.Y[a]}" x2="${g.X[c]}" y2="${g.Y[c]}"/>`;
  }
  out += `</g>`;
  out += `<g stroke="#4b5563" stroke-width="5" stroke-linecap="round" opacity="0.85">`;
  for (const [a, c] of b.rails) {
    out += `<line x1="${g.X[a]}" y1="${g.Y[a]}" x2="${g.X[c]}" y2="${g.Y[c]}"/>`;
  }
  out += `</g>`;
  out += `<g stroke="#e2e8f0" stroke-width="1.4" stroke-dasharray="6 6">`;
  for (const [a, c] of b.rails) {
    out += `<line x1="${g.X[a]}" y1="${g.Y[a]}" x2="${g.X[c]}" y2="${g.Y[c]}"/>`;
  }
  out += `</g>`;

  const lastMove = st && st.events && st.events.length ? st.events[st.events.length - 1] : null;

  for (const n of b.nodes) {
    const x = g.X[n.id], y = g.Y[n.id];
    if (n.k === "camp") {
      out += `<circle cx="${x}" cy="${y}" r="17" fill="#eef2ff" stroke="#93a5c4" stroke-width="1.5"/>`;
    } else if (n.k === "hq") {
      out += `<rect x="${x - 17}" y="${y - 17}" width="34" height="34" rx="4" fill="#fff7ed" stroke="#c2855a" stroke-width="1.5"/>`;
    } else {
      out += `<circle cx="${x}" cy="${y}" r="6" fill="#a9b6cc"/>`;
    }
  }

  for (const idStr of Object.keys(pieces)) {
    const id = +idStr;
    const p = pieces[id];
    if (!p || !p.c && p.o === undefined) continue;
    const x = g.X[id], y = g.Y[id];
    const color = SEAT_COLOR[p.o] || "#64748b";
    const hidden = !p.c;
    const text = hidden ? "?" : pieceLabel(p.c);
    const fs = hidden ? 18 : labelSize(text);
    const ring = S.sel === id ? `<rect x="${x - 21}" y="${y - 21}" width="42" height="42" rx="9" fill="none" stroke="#f59e0b" stroke-width="3"/>` : "";
    const advRing = S.advice && S.advice.from === id ? `<rect x="${x - 23}" y="${y - 23}" width="46" height="46" rx="10" fill="none" stroke="#a21caf" stroke-width="2.5" stroke-dasharray="4 3"/>` : "";
    out += `<g data-id="${id}" style="cursor:pointer">
      <rect x="${x - 19}" y="${y - 19}" width="38" height="38" rx="8" fill="${hidden ? "#cbd5e1" : color}" stroke="#fff" stroke-width="2"/>
      ${hidden ? `<rect x="${x - 19}" y="${y - 19}" width="38" height="38" rx="8" fill="none" stroke="${color}" stroke-width="2.5"/>` : ""}
      <text x="${x}" y="${y + fs * 0.36}" font-size="${fs}" font-weight="700" text-anchor="middle"
        fill="${hidden ? color : "#fff"}" font-family="inherit">${escapeXml(text)}</text>
      ${ring}${advRing}
    </g>`;
  }

  for (const t of targets) {
    const x = g.X[t], y = g.Y[t];
    out += `<g data-id="${t}" style="cursor:pointer">
      <circle cx="${x}" cy="${y}" r="7" fill="#16a34a" opacity="0.85"/>
    </g>`;
  }

  if (lastMove) {
    for (const id of [lastMove.f, lastMove.t]) {
      const x = g.X[id], y = g.Y[id];
      out += `<circle cx="${x}" cy="${y}" r="21" fill="none" stroke="#f97316" stroke-width="2" opacity="0.75"/>`;
    }
  }

  if (S.advice && S.advice.to != null) {
    const x = g.X[S.advice.to], y = g.Y[S.advice.to];
    out += `<circle cx="${x}" cy="${y}" r="20" fill="none" stroke="#a21caf" stroke-width="3" opacity="0.9"/>`;
  }

  const svg = $("board");
  svg.setAttribute("viewBox", `0 0 ${g.W} ${g.H}`);
  const availW = Math.max(320, (svg.parentElement ? svg.parentElement.clientWidth : 900) - 18);
  const availH = Math.max(360, window.innerHeight - 170);
  const scale = Math.min(availW / g.W, availH / g.H);
  svg.setAttribute("width", String(Math.round(g.W * scale)));
  svg.setAttribute("height", String(Math.round(g.H * scale)));
  svg.innerHTML = out;
}

function escapeXml(s) {
  return String(s).replace(/[<>&"']/g, c => ({ "<": "&lt;", ">": "&gt;", "&": "&amp;", '"': "&quot;", "'": "&#39;" }[c]));
}

/* ---------- rendering ---------- */

function render() {
  const st = S.state;
  if (!st) { drawBoard(); return; }
  drawBoard();
  const seats = st.seats;
  const me = seats[S.viewer] || seats[0];
  $("roomInfo").textContent = S.room ? `房间 ${S.room} · 你执 ${seatName(S.seat)}` : "";

  if (st.phase === "setup") {
    $("phaseTitle").textContent = "布阵阶段";
    $("status").innerHTML = `座位：` + seats.filter(s => s.exists).map(s =>
      `${seatName(s.seat)} <b>${escapeXml(s.name)}</b>${s.ready ? " ✅" : " …"}`).join(" · ");
    const acts = $("actions");
    acts.innerHTML = "";
    addBtn(acts, "随机布阵", () => { S.setup = randomLayout(S.seat); render(); });
    addBtn(acts, "推荐布阵", async () => {
      await api("/api/layout", { room: S.room, key: S.key, seat: S.seat, layout: [] });
      S.setup = null;
      await refresh();
    });
    addBtn(acts, "开战", async () => {
      if (S.setup) {
        await api("/api/layout", { room: S.room, key: S.key, seat: S.seat, layout: S.setup });
      }
      await api("/api/start", { room: S.room, key: S.key });
      S.setup = null;
      await refresh();
    }, true);
    $("hint").textContent = "点两枚自己的棋子交换位置。约束：军旗在大本营、地雷在后两排、炸弹不在一线。";
    $("log").innerHTML = "";
    return;
  }

  $("hint").textContent =
    S.sel != null
      ? "点绿色圆点走子，或点别处取消。"
      : st.report
        ? "点当前该走那一方的棋子，再点目标格；吃到子时选结果。"
        : "点自己的棋子看可走位置。";
  const turn = st.turn;
  const myTurn = turn === S.viewer;
  $("phaseTitle").textContent =
    st.phase === "playing" ? (myTurn ? "轮到你" : `轮到 ${seatName(turn)}（${escapeXml(seats[turn].name)}）`)
      : st.phase === "over" ? "对局结束" : "和棋";

  let status = "";
  if (st.phase === "playing") {
    status = `当前行棋：<b>${seatName(turn)}</b> ${escapeXml(seats[turn].name)}<br>`;
    status += seats.filter(s => s.exists)
      .map(s => `${seatName(s.seat)} ${s.alive ? "在" : "<span style='color:#b91c1c'>阵亡</span>"}`).join(" · ");
  } else if (st.winner !== null && st.winner !== undefined) {
    const winners = seats.filter(s => s.exists && teamOf(s.seat) === st.winner).map(s => seatName(s.seat) + s.name);
    status = `<b>第 ${st.winner + 1} 方获胜</b>（${winners.join("、")}）`;
  } else {
    status = "和棋（长时间无吃子）";
  }
  $("status").innerHTML = status;

  const acts = $("actions");
  acts.innerHTML = "";
  if (st.phase !== "playing") addBtn(acts, "再来一局", () => openLobby(), true);
  if (st.report && st.ply === 0 && !S.setupMode) {
    addBtn(acts, "输入我方布阵", () => {
      S.setupMode = true;
      S.setup = (st.nodes || []).filter(n => n.o === S.seat).map(n => [n.id, n.c]);
      S.sel = null;
      render();
    });
  }
  if (S.setupMode) {
    addBtn(acts, "完成布阵", async () => {
      await api("/api/layout", { room: S.room, key: S.key, seat: S.seat, layout: S.setup });
      S.setupMode = false;
      S.setup = null;
      await refresh();
    }, true);
  }
  addBtn(acts, "刷新", () => refresh());

  const logs = (st.events || []).map(e => {
    const who = `${seatName(e.p)}${escapeXml(seats[e.p] ? seats[e.p].name : "")}`;
    const res = { move: "移动", win: "吃掉对手", lose: "被吃", both: "兑子", flag: "扛旗获胜" }[e.r] || e.r;
    return `<li>${who}：${e.f} → ${e.t} <span class="dim">${res}</span></li>`;
  });
  $("log").innerHTML = logs.join("");
  $("log").scrollTop = $("log").scrollHeight;
}

function teamOf(seat) {
  const st = S.state;
  if (!st) return seat % 2;
  const humans = st.seats.filter(s => s.exists);
  if (humans.length === 4) return seat % 2;
  return seat === 0 ? 0 : 1;
}

function addBtn(parent, text, fn, primary) {
  const b = document.createElement("button");
  b.textContent = text;
  if (primary) b.className = "primary";
  b.onclick = fn;
  parent.appendChild(b);
}

/* ---------- setup helpers ---------- */

function nodeInfo(id) { return S.geom.info[id]; }

function randomLayout(seat) {
  for (let attempt = 0; attempt < 200; attempt++) {
    const nodes = S.board.setup[seat].slice();
    const layout = [];
    const hqs = nodes.filter(id => nodeInfo(id).k === "hq");
    const flag = hqs[Math.floor(Math.random() * hqs.length)];
    layout.push([flag, 1]);
    let free = nodes.filter(id => id !== flag);
    const mines = free.filter(id => nodeInfo(id).row >= 5);
    if (mines.length < 3) continue;
    shuffle(mines);
    for (let i = 0; i < 3; i++) layout.push([mines[i], 2]);
    free = free.filter(id => !mines.slice(0, 3).includes(id));
    const bombs = free.filter(id => nodeInfo(id).row > 1);
    if (bombs.length < 2) continue;
    shuffle(bombs);
    for (let i = 0; i < 2; i++) layout.push([bombs[i], 3]);
    free = free.filter(id => !bombs.slice(0, 2).includes(id));
    const rest = [4,4,4, 5,5,5, 6,6,6, 7,7, 8,8, 9,9, 10,10, 11, 12];
    shuffle(rest);
    shuffle(free);
    for (let i = 0; i < rest.length; i++) layout.push([free[i], rest[i]]);
    if (layout.length === 25) return layout;
  }
  return null;
}

function shuffle(a) {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
}

/* ---------- interaction ---------- */

async function onBoardClick(id) {
  const st = S.state;
  if (!st) return;
  if (st.phase === "setup" || S.setupMode) {
    if (!S.setup) S.setup = (st.nodes || []).filter(n => n.o === S.seat).map(n => [n.id, n.c]);
    const i = S.setup.findIndex(p => p[0] === id);
    if (i < 0) return;
    if (S.swapIdx == null) { S.swapIdx = i; S.sel = id; render(); return; }
    if (S.swapIdx === i) { S.swapIdx = null; S.sel = null; render(); return; }
    const other = S.swapIdx;
    const a = S.setup[i], b = S.setup[other];
    const na = nodeInfo(a[0]), nb = nodeInfo(b[0]);
    if (!allowed(nb, a[1]) || !allowed(na, b[1])) {
      alert("这个交换会违反布阵规则：军旗只能在大本营，地雷只能在后两排，炸弹不能在一线。");
      return;
    }
    S.setup[i] = [a[0], b[1]];
    S.setup[other] = [b[0], a[1]];
    S.swapIdx = null;
    S.sel = null;
    render();
    return;
  }
  if (st.phase !== "playing" || S.busy) return;
  const piece = (st.nodes || []).find(n => n.id === id);
  const isMine = piece && piece.o === st.turn;
  if (S.sel != null) {
    const legal = (st.legal || []).some(([f, t]) => f === S.sel && t === id);
    if (legal) {
      const target = (st.nodes || []).find(n => n.id === id);
      let result = "auto";
      if (st.report && target) {
        const pick = await askResult(S.sel, id);
        if (!pick) return;
        result = pick;
      }
      await doMove(S.sel, id, result);
      return;
    }
  }
  if (isMine) {
    const canTouch = $("hotseat").checked || piece.o === S.seat;
    if (canTouch) {
      S.sel = S.sel === id ? null : id;
      S.advice = null;
      render();
      return;
    }
  }
  S.sel = null;
  render();
}

function allowed(node, code) {
  if (code === 1) return node.k === "hq";
  if (code === 2) return node.row >= 5;
  if (code === 3) return node.row !== 1;
  return true;
}

function askResult(from, to) {
  return new Promise(resolve => {
    const box = $("result");
    $("resultInfo").textContent = `${from} → ${to}`;
    box.classList.remove("hidden");
    const done = v => {
      box.classList.add("hidden");
      box.querySelectorAll("button").forEach(b => (b.onclick = null));
      resolve(v === "cancel" ? null : v);
    };
    box.querySelectorAll("button").forEach(b => {
      b.onclick = () => done(b.getAttribute("data-res"));
    });
  });
}

async function doMove(from, to, result) {
  S.busy = true;
  try {
    const st = await api("/api/move", { room: S.room, key: S.key, seat: S.state.turn, from, to, result: result || "auto" });
    S.state = st;
    S.sel = null;
    S.advice = null;
    renderSafe();
  } catch (e) {
    alert(e.message);
  } finally {
    S.busy = false;
  }
}

function renderSafe() {
  try { render(); } catch (e) { console.error(e); }
}

$("board").addEventListener("click", ev => {
  const g = ev.target.closest("[data-id]");
  if (!g) return;
  const id = +g.getAttribute("data-id");
  onBoardClick(id).catch(e => alert(e.message));
});

/* ---------- state ---------- */

async function refresh() {
  if (!S.room) return;
  const st = await api(`/api/state?room=${S.room}&seat=${S.viewer}`);
  if (!S.board || S.board.map !== st.map) {
    S.board = await api(`/api/board?map=${st.map}`);
    S.geom = buildGeom(S.board);
  }
  S.state = st;
  renderSafe();
}

async function poll() {
  if (S.room) {
    try { await refresh(); } catch (e) { /* keep polling */ }
  }
  setTimeout(poll, 1200);
}

/* ---------- lobby ---------- */

function openLobby() {
  $("lobby").classList.remove("hidden");
}
function closeLobby() {
  $("lobby").classList.add("hidden");
}

async function createRoom() {
  const map = $("fMap").value;
  const vis = $("fVis").value;
  const mode = $("fMode").value;
  const bot = $("fBot").value;
  let seats, quick = true;
  if (mode === "ai4") seats = ["human", `bot:${bot}`, `bot:${bot}`, `bot:${bot}`];
  else if (mode === "ai1v1") seats = ["human", "open", `bot:${bot}`, "open"];
  else if (mode === "hot2") seats = ["human", "open", `bot:${bot}`, "open"];
  else if (mode === "show") seats = [`bot:${bot}`, `bot:${bot}`, `bot:${bot}`, `bot:${bot}`];
  else if (mode === "observe") {
    try {
      const res = await api("/api/observe", { map, vis });
      S.room = res.room; S.key = res.key; S.seat = 0; S.viewer = 0;
      S.sel = null; S.advice = null; S.setup = null; S.swapIdx = null; S.setupMode = false;
      S.state = res.state;
      localStorage.setItem("junqi.room", JSON.stringify({ room: S.room, key: S.key, seat: 0, viewer: 0 }));
      S.board = await api(`/api/board?map=${res.state.map}`);
      S.geom = buildGeom(S.board);
      await api("/api/layout", { room: S.room, key: S.key, seat: 0, layout: [] });
      closeLobby();
      window.scrollTo(0, 0);
      await refresh();
    } catch (e) {
      $("lobbyMsg").textContent = e.message;
    }
    return;
  }
  else { seats = ["human", "open", "open", "open"]; quick = false; }
  if (mode !== "show") quick = false;
  const realMap = mode === "hot2" ? "two" : map;
  try {
    const res = await api("/api/rooms", { map: realMap, vis, seats, quick });
    S.room = res.room;
    S.key = res.key;
    S.seat = 0;
    S.viewer = 0;
    S.sel = null;
    S.advice = null;
    S.setup = null;
    S.swapIdx = null;
    S.state = res.state;
    localStorage.setItem("junqi.room", JSON.stringify({ room: S.room, key: S.key, seat: S.seat, viewer: S.viewer }));
    window.scrollTo(0, 0);
    if (!S.board || S.board.map !== S.state.map) {
      S.board = await api(`/api/board?map=${S.state.map}`);
      S.geom = buildGeom(S.board);
    }
    closeLobby();
    if (S.state.phase === "setup") {
      await api("/api/layout", { room: S.room, key: S.key, seat: S.seat, layout: [] });
      await refresh();
    } else {
      await refresh();
    }
  } catch (e) {
    $("lobbyMsg").textContent = e.message;
  }
}

async function joinRoom() {
  const room = $("jRoom").value.trim();
  const key = $("jKey").value.trim();
  const seat = +$("jSeat").value;
  if (!room) { $("lobbyMsg").textContent = "请填房间号"; return; }
  S.room = room; S.key = key; S.seat = seat; S.viewer = seat;
  try {
    await refresh();
    localStorage.setItem("junqi.room", JSON.stringify({ room, key, seat, viewer: seat }));
    closeLobby();
  } catch (e) {
    $("lobbyMsg").textContent = e.message;
    S.room = null;
  }
}

/* ---------- piece names ---------- */

function openNames() {
  const grid = $("nameGrid");
  grid.innerHTML = "";
  for (let i = 0; i < 12; i++) {
    const d = document.createElement("div");
    d.innerHTML = `<label>${FULL[i]}</label><input data-idx="${i}" value="${escapeXml(S.names[i])}" maxlength="6">`;
    grid.appendChild(d);
  }
  $("names").classList.remove("hidden");
}

function saveNames() {
  const inputs = $("nameGrid").querySelectorAll("input");
  const next = S.names.slice();
  for (const inp of inputs) {
    const i = +inp.getAttribute("data-idx");
    next[i] = inp.value.trim() || FULL[i];
  }
  S.names = next;
  localStorage.setItem("junqi.names", JSON.stringify(next));
  $("names").classList.add("hidden");
  renderSafe();
}

/* ---------- wiring ---------- */

$("btnLobby").onclick = openLobby;
$("btnCloseLobby").onclick = closeLobby;
$("btnCreate").onclick = createRoom;
$("btnJoin").onclick = joinRoom;
$("btnNames").onclick = openNames;
$("btnCloseNames").onclick = () => $("names").classList.add("hidden");
$("btnSaveNames").onclick = saveNames;
document.querySelectorAll("[data-preset]").forEach(b => {
  b.onclick = () => {
    const p = PRESETS[b.getAttribute("data-preset")];
    const inputs = $("nameGrid").querySelectorAll("input");
    for (const inp of inputs) inp.value = p[+inp.getAttribute("data-idx")];
  };
});
$("btnAdvice").onclick = async () => {
  const st = S.state;
  if (!st || st.phase !== "playing") return;
  $("advice").textContent = "AI 思考中…";
  try {
    const a = await api("/api/advice", { room: S.room, key: S.key, seat: st.turn });
    S.advice = a;
    const why = (a.reasons || []).map(r => `<div>· ${r}</div>`).join("");
    $("advice").innerHTML =
      `建议 <b>${seatName(st.turn)}</b>：<b>${a.from} → ${a.to}</b>（${a.ms} ms）` +
      (why ? `<div class="why">${why}</div>` : "");
    render();
  } catch (e) {
    $("advice").textContent = e.message;
  }
};

let resizeTimer = null;
window.addEventListener("resize", () => {
  if (resizeTimer) clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => renderSafe(), 150);
});

(async function boot() {
  const saved = localStorage.getItem("junqi.room");
  S.board = await api("/api/board?map=four");
  S.geom = buildGeom(S.board);
  if (saved) {
    try {
      const r = JSON.parse(saved);
      S.room = r.room; S.key = r.key; S.seat = r.seat; S.viewer = r.viewer;
      await refresh();
    } catch (e) {
      S.room = null;
    }
  }
  if (!S.room) openLobby();
  renderSafe();
  setTimeout(poll, 1200);
})();
