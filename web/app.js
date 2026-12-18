/* 四国军棋 web UI: lobby, setup, play, replay, undo and local notes. */

const FULL = ["军旗","地雷","炸弹","工兵","排长","连长","营长","团长","旅长","师长","军长","司令"];
const PRESETS = {
  full: FULL,
  short: ["旗","雷","炸","兵","排","连","营","团","旅","师","军","司"],
  num: ["旗","雷","炸","32","33","34","35","36","37","38","39","40"],
};
const LAYOUT_COUNTS = [0, 1, 3, 2, 3, 3, 3, 2, 2, 2, 2, 1, 1];
// Standard four-country order: orange, purple, green, blue. The engine's
// seats 0..3 move in exactly this order (orange first, blue last).
const SEAT_COLOR = ["#f97316", "#9333ea", "#16a34a", "#2563eb"];
const SEAT_COLOR_NAME = ["橙", "紫", "绿", "蓝"];
const SEAT_COMPASS = ["北", "东", "南", "西"];
// Quarter turns (clockwise) that bring each four-country camp to the bottom.
const VIEW_TURN = [2, 1, 0, 3];
const RESULTS = { move: "移动", win: "吃掉对手", lose: "被吃", both: "兑子", flag: "扛旗获胜" };
const QUICK_MARKS = [
  "司", "军", "师", "旅", "团", "营", "连", "排", "兵", "旗", "炸", "雷", "!", "?",
];

const S = {
  room: null, key: null, seat: 0, viewer: 0, spectator: false,
  board: null, geom: null, state: null, liveState: null,
  names: loadNames(), sel: null, advice: null,
  setup: null, setupMode: false, swapIdx: null, setupMsg: "",
  busy: false,
  review: false, reviewPly: 0, reviewTimer: 0,
  marks: {}, marksByPly: {}, markEdit: null, markSize: 3, autoMarked: false,
  anim: null, animRAF: 0, pollTimer: 0,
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

function toast(msg, bad) {
  const el = $("toast");
  if (!el) return;
  el.textContent = msg;
  el.className = "toast show" + (bad ? " bad" : "");
  clearTimeout(S.toastTimer);
  S.toastTimer = setTimeout(() => { el.className = "toast"; }, 2200);
}

/* ---------- local marks ---------- */

function marksKey() { return `junqi.marks.${S.room || ""}`; }
function autoMarkKey() { return `junqi.autoMark.${S.room || ""}`; }

function autoMarkDone() {
  if (!S.room) return false;
  try { return localStorage.getItem(autoMarkKey()) === "1"; } catch (e) { return false; }
}

/** At ply 0, mark every hidden enemy front-row piece (and the ally's in dark
 *  mode) with "!". Bombs cannot be placed on the front row, so these pieces
 *  are definitely not bombs. Runs once per room; the marks then follow the
 *  pieces through normal mark updates. */
function autoMarkFirstRow(st) {
  if (S.autoMarked || !S.room || !st || st.phase !== "playing" || st.ply !== 0) return;
  S.autoMarked = true;
  const ally = st.vis === "ally" && S.viewer >= 0 && st.teams;
  let added = false;
  for (const n of st.nodes || []) {
    if (n.c || n.o === S.viewer) continue;
    if (ally && st.teams[n.o] === st.teams[S.viewer]) continue;
    const info = nodeInfo(n.id);
    if (!info || info.row !== 1) continue;
    if (!S.marks[n.id]) {
      S.marks[n.id] = { t: "!", s: 3 };
      added = true;
    }
  }
  if (added) {
    S.marksByPly[0] = cloneMarks(S.marks);
    persistMarks();
  }
  try { localStorage.setItem(autoMarkKey(), "1"); } catch (e) {}
}

function cloneMarks(m) {
  const out = {};
  for (const [k, v] of Object.entries(m || {})) out[k] = { ...v };
  return out;
}

function cleanMark(v) {
  if (!v || typeof v !== "object") return null;
  const t = String(v.t || "").slice(0, 12);
  if (!t) return null;
  const s = Math.max(1, Math.min(3, Number(v.s) || 2));
  return { t, s };
}

function loadMarks() {
  S.marks = {};
  S.marksByPly = {};
  if (!S.room) return;
  try {
    const raw = JSON.parse(localStorage.getItem(marksKey()) || "null");
    if (!raw || typeof raw !== "object") return;
    for (const [k, v] of Object.entries(raw.marks || {})) {
      const m = cleanMark(v);
      if (m) S.marks[k] = m;
    }
    for (const [ply, table] of Object.entries(raw.byPly || {})) {
      if (!table || typeof table !== "object") continue;
      const out = {};
      for (const [k, v] of Object.entries(table)) {
        const m = cleanMark(v);
        if (m) out[k] = m;
      }
      S.marksByPly[ply] = out;
    }
  } catch (e) {}
}

function persistMarks() {
  if (!S.room) return;
  try {
    localStorage.setItem(marksKey(), JSON.stringify({ marks: S.marks, byPly: S.marksByPly }));
  } catch (e) {}
}

function marksForDisplay(st) {
  if (!st) return {};
  if (S.anim || S.review) return S.marksByPly[st.ply] || {};
  return S.marks;
}

function moveMark(m, e) {
  if (e.r === "lose") { delete m[e.f]; return; }
  if (e.r === "both") { delete m[e.f]; delete m[e.t]; return; }
  const mk = m[e.f];
  delete m[e.t];
  if (mk) m[e.t] = mk;
  delete m[e.f];
}

/** Follow marks through new events. Marks exist only on hidden pieces of
 *  other players; a forced flag reveal (or any public reveal) removes them. */
function updateMarks(old, st) {
  const base = old
    ? (S.marksByPly[old.ply] || S.marks)
    : (S.marksByPly[st.ply] || S.marks);
  const m = cloneMarks(base);
  if (old && st.ply > old.ply) {
    for (const e of st.events || []) {
      if (e.ply > old.ply && e.ply <= st.ply) moveMark(m, e);
    }
  }
  for (const n of st.nodes || []) {
    if (n.o === S.viewer || n.c === 0) continue;
    delete m[n.id];
  }
  const seen = new Set((st.nodes || []).map(n => n.id));
  for (const id of Object.keys(m)) {
    if (!seen.has(Number(id))) delete m[id];
  }
  S.marks = m;
  S.marksByPly[st.ply] = cloneMarks(m);
  for (const k of Object.keys(S.marksByPly)) {
    if (Number(k) > st.ply) delete S.marksByPly[k];
  }
  persistMarks();
}

function restoreMarksAt(ply) {
  S.marks = cloneMarks(S.marksByPly[ply] || {});
  S.marksByPly[ply] = cloneMarks(S.marks);
  for (const k of Object.keys(S.marksByPly)) {
    if (Number(k) > ply) delete S.marksByPly[k];
  }
  persistMarks();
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

function seatPlain(seat) {
  return seat >= 0 && seat < 4 ? `${SEAT_COLOR_NAME[seat]}方` : "观战";
}

function seatDot(seat) {
  if (seat < 0 || seat >= 4) return "";
  return `<span class="dot" style="background:${SEAT_COLOR[seat]}"></span>`;
}

function seatLabel(seat) {
  return seat >= 0 && seat < 4 ? `${seatDot(seat)}${seatPlain(seat)}` : "观战";
}

function seatFull(seat) {
  return seat >= 0 && seat < 4
    ? `${seatDot(seat)}${seatPlain(seat)}（${SEAT_COMPASS[seat]}）`
    : "观战";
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

function emWidth(text) {
  let w = 0;
  for (const ch of String(text)) w += ch.codePointAt(0) > 0x2e80 ? 1 : 0.62;
  return w;
}

function markFontSize(text, size) {
  const base = [9.5, 12, 15][Math.max(0, Math.min(2, (size || 2) - 1))];
  return Math.max(3.5, Math.min(base, 30 / Math.max(0.5, emWidth(text))));
}

/* ---------- drawing ---------- */

function isSetupDisplay() {
  const st = S.state;
  return !!st && (st.phase === "setup" || S.setupMode);
}

function displayPieces(st) {
  const pieces = {};
  if (isSetupDisplay() && S.setup) {
    for (const [id, c] of S.setup) pieces[id] = { id, c, o: S.seat, pub: true };
    return pieces;
  }
  for (const n of (st && st.nodes) || []) pieces[n.id] = n;
  return pieces;
}

/** One piece square. Every piece is filled with its seat colour. Hidden pieces
 *  stay blank unless the player marked them; revealed pieces use white text
 *  and marks use yellow text on the same seat background. */
function pieceBody(x, y, p, mark) {
  const color = SEAT_COLOR[p.o] || "#64748b";
  const hidden = !p.c;
  const base = `<rect x="${x - 19}" y="${y - 19}" width="38" height="38" rx="8" fill="${color}" stroke="#fff" stroke-width="2"/>`;
  if (hidden && mark) {
    const text = String(mark.t || "").slice(0, 12);
    const fs = markFontSize(text, mark.s);
    return `<title>${escapeXml(text)}</title>${base}
      <rect x="${x - 16}" y="${y - 16}" width="32" height="32" rx="5" fill="none" stroke="#fde047" stroke-width="1.2" stroke-dasharray="3 2"/>
      <text x="${x}" y="${y + fs * 0.36}" font-size="${fs}" font-weight="800" text-anchor="middle"
        fill="#fde047" stroke="#111827" stroke-width="0.7" paint-order="stroke" font-family="inherit">${escapeXml(text)}</text>`;
  }
  if (hidden) return base;
  const text = pieceLabel(p.c);
  const fs = Math.max(5, Math.min(
    labelSize(text),
    32 / Math.max(0.6, emWidth(text))
  ));
  return `${base}
    <text x="${x}" y="${y + fs * 0.36}" font-size="${fs}" font-weight="700" text-anchor="middle"
      fill="#fff" font-family="inherit">${escapeXml(text)}</text>`;
}

function drawBoard() {
  const b = S.board;
  if (!b) return;
  const g = viewGeometry();
  const anim = S.anim;
  const st = anim ? anim.base : S.state;
  const pieces = displayPieces(st);
  const setup = isSetupDisplay();
  const marks = setup ? {} : marksForDisplay(st);

  const targets = new Set();
  const sel = S.sel;
  if (!setup && !S.review && !anim && st && st.legal && sel != null) {
    for (const [f, t] of st.legal) if (f === sel) targets.add(t);
  }

  let out = `<defs>
    <filter id="pieceShadow" x="-40%" y="-40%" width="180%" height="180%">
      <feDropShadow dx="0" dy="3" stdDeviation="3" flood-color="#0f172a" flood-opacity="0.28"/>
    </filter>
  </defs>`;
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

  const lastMove = anim ? anim.ev
    : (st && st.events && st.events.length ? st.events[st.events.length - 1] : null);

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
    // The ghost stands in for the moving piece while the old position is shown.
    if (anim && id === anim.ev.f) continue;
    const x = g.X[id], y = g.Y[id];
    const mark = !setup && !p.c && p.o !== S.viewer ? marks[id] : null;
    const selected = S.sel === id && !S.review && !anim;
    const ring = selected
      ? `<rect x="${x - 21}" y="${y - 21}" width="42" height="42" rx="9" fill="none" stroke="#0ea5e9" stroke-width="3"/>`
      : "";
    const advRing = S.advice && S.advice.from === id && !setup && !S.review
      ? `<rect x="${x - 23}" y="${y - 23}" width="46" height="46" rx="10" fill="none" stroke="#db2777" stroke-width="2.5" stroke-dasharray="4 3"/>`
      : "";
    const cursor = S.review || S.spectator ? "default" : "pointer";
    out += `<g data-id="${id}" style="cursor:${cursor}">
      ${pieceBody(x, y, p, mark)}${ring}${advRing}
    </g>`;
  }

  for (const t of targets) {
    const x = g.X[t], y = g.Y[t];
    out += `<g data-id="${t}" style="cursor:pointer">
      <circle cx="${x}" cy="${y}" r="7" fill="#16a34a" opacity="0.85"/>
    </g>`;
  }

  if (lastMove && !setup) {
    for (const id of [lastMove.f, lastMove.t]) {
      const x = g.X[id], y = g.Y[id];
      out += `<circle cx="${x}" cy="${y}" r="21" fill="none" stroke="#64748b" stroke-width="2"
        stroke-dasharray="4 3" opacity="0.75"/>`;
    }
  }

  if (S.advice && S.advice.to != null && !setup) {
    const x = g.X[S.advice.to], y = g.Y[S.advice.to];
    out += `<circle cx="${x}" cy="${y}" r="20" fill="none" stroke="#db2777" stroke-width="3" opacity="0.9"/>`;
  }

  if (anim) {
    const ev = anim.ev;
    const p = pieces[ev.f];
    if (p) {
      const mark = !p.c && p.o !== S.viewer ? marks[ev.f] : null;
      out += `<g id="animGhost" pointer-events="none" transform="translate(0 0)"
        filter="url(#pieceShadow)" opacity="0.96">
        ${pieceBody(g.X[ev.f], g.Y[ev.f], p, mark)}
      </g>`;
    }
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

/* ---------- animation ---------- */

function stopAnim() {
  if (S.animRAF) cancelAnimationFrame(S.animRAF);
  S.animRAF = 0;
  if (S.anim) {
    const a = S.anim;
    S.anim = null;
    S.state = a.next;
    if (a.review && S.review) S.reviewPly = a.next.ply;
  }
}

function finishAnim(anim) {
  if (S.anim !== anim) return;
  S.anim = null;
  S.state = anim.next;
  if (anim.review && S.review) S.reviewPly = anim.next.ply;
  render();
  const msg = RESULTS[anim.ev.r];
  if (msg && msg !== RESULTS.move) toast(`${seatPlain(anim.ev.p)} ${msg}`);
  if (!anim.review) schedulePoll(180);
}

function beginAnim(ev, base, next, review) {
  const anim = { ev, base, next, t0: performance.now(), dur: 420, review: !!review };
  S.anim = anim;
  render();
  if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    finishAnim(anim);
    return;
  }
  const step = (now) => {
    if (S.anim !== anim) return;
    const t = Math.min(1, (now - anim.t0) / anim.dur);
    const e = 1 - Math.pow(1 - t, 3);
    const g = viewGeometry();
    const dx = (g.X[ev.t] - g.X[ev.f]) * e;
    const dy = (g.Y[ev.t] - g.Y[ev.f]) * e;
    const ghost = document.getElementById("animGhost");
    if (ghost) ghost.setAttribute("transform", `translate(${dx} ${dy})`);
    if (t < 1) S.animRAF = requestAnimationFrame(step);
    else finishAnim(anim);
  };
  S.animRAF = requestAnimationFrame(step);
}

/* ---------- rendering ---------- */

function render() {
  const st = S.state;
  if (!st) { drawBoard(); return; }
  drawBoard();
  const seats = st.seats;
  $("roomInfo").textContent = S.room
    ? (S.spectator ? `房间 ${S.room} · 观战` : `房间 ${S.room} · 你执 ${seatPlain(S.seat)}`)
    : "";

  if (st.phase === "setup") {
    $("phaseTitle").textContent = "布阵阶段";
    $("status").innerHTML = `座位：` + seats.filter(s => s.exists).map(s =>
      `${seatLabel(s.seat)} <b>${escapeXml(s.name)}</b>${s.ready ? " ✅" : " …"}`).join(" · ");
    const acts = $("actions");
    acts.innerHTML = "";
    addBtn(acts, "随机布阵", randomSetup);
    addBtn(acts, "推荐布阵", recommendSetup);
    addBtn(acts, "开战", startGame, true);
    $("hint").textContent = S.setupMsg ||
      `点击两枚自己的棋子交换位置；已放置 ${S.setup ? S.setup.length : 0}/25。` +
      " 军旗必须在大本营，地雷只能在后两排，炸弹不能在一线。";
    $("log").innerHTML = "";
    $("replayCard").classList.add("hidden");
    return;
  }

  if (S.setupMode) {
    $("phaseTitle").textContent = "输入我方布阵";
    $("hint").textContent = S.setupMsg ||
      "点击两枚自己的棋子交换位置，完成后点“完成布阵”。";
  } else if (S.review) {
    $("phaseTitle").textContent = `历史回放 · 第 ${st.ply} 手`;
    $("hint").textContent = "历史回放是只读的；点“返回当前”继续对局，▶ 会播放动画。";
  } else if (S.spectator) {
    $("phaseTitle").textContent = st.phase === "playing"
      ? `轮到 ${seatPlain(st.turn)}`
      : st.phase === "over" ? "对局结束" : "和棋";
    $("hint").textContent = "观战中；棋盘只显示公开信息和已经亮明的棋子。";
  } else {
    const myTurn = st.turn === S.seat;
    $("phaseTitle").textContent = st.phase === "playing"
      ? (myTurn ? "轮到你" : `轮到 ${seatPlain(st.turn)}`)
      : st.phase === "over" ? "对局结束" : "和棋";
    $("hint").textContent = S.sel != null
      ? "点绿色圆点走子，或点别处取消。"
      : st.report
        ? "点当前行棋方的棋子，再点目标格；吃到子时选择结果。右键其他玩家的暗子可标记。"
        : myTurn
          ? "点自己的棋子看可走位置；右键其他玩家的暗子可做标记。"
          : `等待 ${seatPlain(st.turn)} 行动…（可右键标记其他玩家的暗子）`;
  }

  const turn = st.turn;
  let status = "";
  if (st.phase === "playing" || st.phase === "over" || st.phase === "draw") {
    if (st.phase === "playing" && S.review) {
      status = `历史回放：第 ${st.ply} 手，轮到 <b>${seatLabel(turn)}</b> ${escapeXml(seats[turn].name)}`;
    } else if (st.phase === "playing" && !S.setupMode) {
      status = `当前行棋：<b>${seatLabel(turn)}</b> ${escapeXml(seats[turn].name)}`;
    } else if (st.phase !== "playing") {
      if (st.winner !== null && st.winner !== undefined) {
        const winners = seats.filter(s => s.exists && teamOf(s.seat) === st.winner)
          .map(s => seatFull(s.seat) + escapeXml(s.name));
        status = `<b>${winners.join("、")} 获胜</b>`;
      } else {
        status = "和棋（长时间无吃子）";
      }
    }
    const order = seats.filter(s => s.exists).sort((a, b) => a.seat - b.seat)
      .map(s => `${seatDot(s.seat)}${SEAT_COLOR_NAME[s.seat]}`).join(" → ");
    status += `<div class="seat-order">行动顺序：${order}</div>`;
    status += `<div class="alive">` + seats.filter(s => s.exists)
      .map(s => `${seatLabel(s.seat)} ${s.alive ? "在" : "<span class='dead'>阵亡</span>"}`).join(" · ") + `</div>`;
  }
  $("status").innerHTML = status;

  const acts = $("actions");
  acts.innerHTML = "";
  if (S.review) {
    addBtn(acts, "返回当前", exitReview, true);
  } else if (S.setupMode) {
    addBtn(acts, "随机布阵", randomSetup);
    addBtn(acts, "推荐布阵", recommendSetup);
    addBtn(acts, "完成布阵", finishSetup, true);
    addBtn(acts, "取消", cancelSetup);
  } else {
    if (st.report && st.ply === 0) addBtn(acts, "输入我方布阵", beginSetupEdit);
    if (st.undoable) addBtn(acts, "悔棋", doUndo);
    if (st.ply > 0) addBtn(acts, "查看历史", enterReview);
    if (st.phase === "playing") addBtn(acts, "刷新", manualRefresh);
    else addBtn(acts, "再来一局", () => openLobby(), true);
  }

  const logs = (st.events || []).map(e => {
    const who = `${seatLabel(e.p)}${seats[e.p] ? escapeXml(seats[e.p].name) : ""}`;
    const res = RESULTS[e.r] || e.r;
    const cur = S.review && e.ply === st.ply ? ' class="cur"' : "";
    return `<li${cur}>${who} · 第 ${e.ply} 手 <span class="dim">${res}</span></li>`;
  });
  $("log").innerHTML = logs.join("");
  $("log").scrollTop = $("log").scrollHeight;
  updateReplayCard();
}

function teamOf(seat) {
  const st = S.state;
  if (st && st.teams && st.teams[seat] != null) return st.teams[seat];
  return seat % 2;
}

function addBtn(parent, text, fn, primary) {
  const b = document.createElement("button");
  b.textContent = text;
  if (primary) b.className = "primary";
  b.onclick = fn;
  parent.appendChild(b);
}

/* ---------- replay ---------- */

function updateReplayCard() {
  const card = $("replayCard");
  if (!S.review) { card.classList.add("hidden"); return; }
  card.classList.remove("hidden");
  const max = Math.max(0, S.liveState ? S.liveState.maxPly : S.reviewPly);
  $("replayRange").max = String(max);
  $("replayRange").value = String(S.reviewPly);
  const turn = S.state ? S.state.turn : null;
  const playing = S.state && S.state.phase === "playing";
  $("replayInfo").innerHTML =
    `第 <b>${S.reviewPly}</b> / ${max} 手` +
    (playing && turn !== null && turn !== undefined ? ` · ${seatLabel(turn)} 行棋` : "") +
    ` <span class="dim">（只读）</span>`;
  $("btnReplayPrev").disabled = !!S.anim || S.reviewPly <= 0;
  $("btnReplayNext").disabled = !!S.anim || S.reviewPly >= max;
}

async function fetchReplay(ply) {
  if (S.anim) return;
  try {
    const st = await fetchState(ply);
    if (!S.review) return;
    S.reviewPly = st.ply;
    S.state = st;
    S.sel = null;
    S.advice = null;
    render();
  } catch (e) { toast(e.message, true); }
}

async function replayForward() {
  if (!S.review || S.anim || S.busy) return;
  const max = Math.max(0, S.liveState ? S.liveState.maxPly : S.reviewPly);
  if (S.reviewPly >= max) return;
  const target = S.reviewPly + 1;
  const base = S.state;
  try {
    const st = await fetchState(target);
    if (!S.review || S.anim) return;
    const ev = (st.events || []).find(e => e.ply === target);
    S.reviewPly = target;
    S.sel = null;
    S.advice = null;
    S.state = st;
    if (ev && ev.f !== ev.t && base && base.ply === target - 1) {
      beginAnim(ev, base, st, true);
    } else {
      render();
    }
  } catch (e) { toast(e.message, true); }
}

async function enterReview() {
  if (!S.liveState || S.liveState.ply <= 0 || S.busy || S.anim) return;
  clearTimeout(S.pollTimer);
  S.review = true;
  S.reviewPly = S.liveState.maxPly != null ? S.liveState.maxPly : S.liveState.ply;
  S.sel = null;
  S.advice = null;
  S.setupMode = false;
  closeMark();
  await fetchReplay(S.reviewPly);
}

function exitReview() {
  if (!S.review) return;
  if (S.anim) stopAnim();
  S.review = false;
  S.reviewPly = 0;
  S.state = S.liveState;
  S.sel = null;
  S.advice = null;
  closeMark();
  render();
  schedulePoll(160);
}

/* ---------- setup helpers ---------- */

function nodeInfo(id) { return S.geom.info[id]; }

function isFullLayout(layout) {
  if (!layout || layout.length !== 25) return false;
  const counts = new Array(13).fill(0);
  for (const [, c] of layout) {
    if (!(c >= 1 && c <= 12)) return false;
    counts[c]++;
  }
  for (let c = 1; c <= 12; c++) if (counts[c] !== LAYOUT_COUNTS[c]) return false;
  return true;
}

function setupFromState(st) {
  const own = (st.nodes || []).filter(n => n.o === S.seat).map(n => [n.id, n.c]);
  return isFullLayout(own) ? own : null;
}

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

function allowed(node, code) {
  if (code === 1) return node.k === "hq";
  if (code === 2) return node.row >= 5;
  if (code === 3) return node.row !== 1;
  return true;
}

function randomSetup() {
  const l = randomLayout(S.seat);
  if (!l) { toast("无法生成合法布阵", true); return; }
  S.setup = l;
  S.swapIdx = null;
  S.sel = null;
  S.setupMsg = "";
  render();
}

async function recommendSetup() {
  try {
    await api("/api/layout", { room: S.room, key: S.key, seat: S.seat, layout: [] });
    await refresh();
    const own = setupFromState(S.state);
    if (own) S.setup = own;
    S.swapIdx = null;
    S.sel = null;
    S.setupMsg = "";
    render();
  } catch (e) { toast(e.message, true); }
}

async function startGame() {
  try {
    if (S.setup) {
      await api("/api/layout", { room: S.room, key: S.key, seat: S.seat, layout: S.setup });
    }
    await api("/api/start", { room: S.room, key: S.key, seat: S.seat });
    S.setup = null;
    S.swapIdx = null;
    S.sel = null;
    S.setupMsg = "";
    await refresh();
    schedulePoll(250);
  } catch (e) { toast(e.message, true); }
}

function beginSetupEdit() {
  const own = setupFromState(S.state);
  S.setupMode = true;
  S.setup = own || randomLayout(S.seat);
  S.sel = null;
  S.swapIdx = null;
  S.setupMsg = "";
  render();
}

async function finishSetup() {
  try {
    await api("/api/layout", { room: S.room, key: S.key, seat: S.seat, layout: S.setup });
    S.setupMode = false;
    S.setup = null;
    S.sel = null;
    S.swapIdx = null;
    S.setupMsg = "";
    await refresh();
  } catch (e) { toast(e.message, true); }
}

function cancelSetup() {
  S.setupMode = false;
  S.setup = null;
  S.sel = null;
  S.swapIdx = null;
  S.setupMsg = "";
  render();
}

/* ---------- interaction ---------- */

async function onBoardClick(id) {
  const st = S.state;
  if (!st) return;
  if (S.busy || S.anim || S.review) return;

  if (st.phase === "setup" || S.setupMode) {
    if (S.spectator && st.phase === "setup") return;
    if (!S.setup) {
      S.setup = randomLayout(S.seat);
      if (!S.setup) return;
    }
    const i = S.setup.findIndex(p => p[0] === id);
    if (i < 0) { S.swapIdx = null; S.sel = null; render(); return; }
    if (S.swapIdx == null) {
      S.swapIdx = i; S.sel = id; S.setupMsg = ""; render(); return;
    }
    if (S.swapIdx === i) {
      S.swapIdx = null; S.sel = null; render(); return;
    }
    const other = S.swapIdx;
    const a = S.setup[i], b = S.setup[other];
    const na = nodeInfo(a[0]), nb = nodeInfo(b[0]);
    if (!allowed(nb, a[1]) || !allowed(na, b[1])) {
      S.setupMsg = "这个交换会违反布阵规则：军旗只能在大本营，地雷只能在后两排，炸弹不能在一线。";
      S.swapIdx = null;
      S.sel = null;
      render();
      return;
    }
    S.setup[i] = [a[0], b[1]];
    S.setup[other] = [b[0], a[1]];
    S.swapIdx = null;
    S.sel = null;
    S.setupMsg = "";
    render();
    return;
  }

  if (st.phase !== "playing" || S.spectator) return;
  const piece = (st.nodes || []).find(n => n.id === id);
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
  const canTouch = st.report
    ? (piece && piece.o === st.turn)
    : (piece && piece.o === S.seat && st.turn === S.seat);
  if (canTouch) {
    S.sel = S.sel === id ? null : id;
    S.advice = null;
    render();
    return;
  }
  S.sel = null;
  render();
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
    const st = await api("/api/move", {
      room: S.room, key: S.key, seat: S.state.turn, from, to, result: result || "auto",
    });
    S.sel = null;
    S.advice = null;
    applyLive(st);
  } catch (e) {
    toast(e.message, true);
  } finally {
    S.busy = false;
  }
  if (!S.anim && !S.review) schedulePoll(220);
}

async function doUndo() {
  if (!confirm("悔棋会撤销你上一手以及之后电脑的走子，确定吗？")) return;
  S.busy = true;
  stopAnim();
  try {
    const st = await api("/api/undo", { room: S.room, key: S.key, seat: S.seat });
    S.review = false;
    S.reviewPly = 0;
    S.liveState = st;
    S.state = st;
    restoreMarksAt(st.ply);
    S.sel = null;
    S.advice = null;
    S.setupMode = false;
    render();
    schedulePoll(250);
    toast("已回到你上一手之前");
  } catch (e) {
    toast(e.message, true);
  } finally {
    S.busy = false;
  }
}

function openMark(id, x, y) {
  if (S.review || S.busy || S.anim || !S.state || S.state.phase !== "playing") return;
  const piece = (S.state.nodes || []).find(n => n.id === id);
  if (!piece) return;
  if (piece.o === S.viewer) { toast("只能标记其他玩家的棋子"); return; }
  if (piece.c) { toast("这枚棋子已经亮明，不需要标记"); return; }
  S.markEdit = id;
  const old = S.marks[id];
  S.markSize = old ? old.s : 3;
  $("markText").value = old ? old.t : "";
  $("markPiece").textContent = `（${seatPlain(piece.o)}）`;
  for (const b of document.querySelectorAll("#markPop [data-size]")) {
    b.classList.toggle("active", Number(b.getAttribute("data-size")) === S.markSize);
  }
  for (const b of document.querySelectorAll("#markQuick [data-mark]")) {
    b.classList.toggle("active", !!old && b.getAttribute("data-mark") === old.t);
  }
  const pop = $("markPop");
  pop.classList.remove("hidden");
  const w = pop.offsetWidth, h = pop.offsetHeight;
  pop.style.left = Math.min(Math.max(8, x + 8), window.innerWidth - w - 8) + "px";
  pop.style.top = Math.min(Math.max(8, y + 8), window.innerHeight - h - 8) + "px";
  $("markText").focus();
  $("markText").select();
}

function closeMark() {
  $("markPop").classList.add("hidden");
  S.markEdit = null;
}

function applyMark() {
  if (S.markEdit == null) return;
  const text = $("markText").value.trim();
  if (!text) { clearMark(); return; }
  S.marks[S.markEdit] = { t: text.slice(0, 12), s: S.markSize };
  if (S.liveState && !S.review) {
    S.marksByPly[S.liveState.ply] = cloneMarks(S.marks);
  }
  persistMarks();
  closeMark();
  render();
}

function clearMark() {
  if (S.markEdit == null) return;
  delete S.marks[S.markEdit];
  if (S.liveState && !S.review) {
    S.marksByPly[S.liveState.ply] = cloneMarks(S.marks);
  }
  persistMarks();
  closeMark();
  render();
}

/* ---------- state ---------- */

async function ensureBoard(st) {
  if (!S.board || S.board.map !== st.map) {
    S.board = await api(`/api/board?map=${st.map}`);
    S.geom = buildGeom(S.board);
  }
}

function fetchState(ply) {
  let url = `/api/state?room=${encodeURIComponent(S.room)}`;
  if (S.viewer >= 0) url += `&seat=${S.viewer}`;
  if (ply !== undefined && ply !== null) url += `&ply=${ply}`;
  return api(url);
}

function syncSetup(st) {
  if (st.phase !== "setup" || S.spectator || S.seat < 0 || S.setup) return;
  const own = setupFromState(st);
  if (own) { S.setup = own; return; }
  const l = randomLayout(S.seat);
  if (l) S.setup = l;
}

function applyLive(st) {
  const old = S.liveState;
  S.liveState = st;
  if (S.review) { updateReplayCard(); return; }
  syncSetup(st);
  if (!old || old.ply !== st.ply) updateMarks(old, st);
  autoMarkFirstRow(st);
  let anim = null;
  if (!S.anim && old && st.ply === old.ply + 1 && st.ply > 0) {
    const ev = (st.events || []).find(e => e.ply === st.ply);
    if (ev && ev.f !== ev.t) anim = ev;
  }
  if (old && old.ply !== st.ply) S.advice = null;
  S.state = st;
  if (anim) beginAnim(anim, old, st, false);
  else render();
}

async function refresh() {
  if (!S.room) return;
  const st = await fetchState(null);
  await ensureBoard(st);
  applyLive(st);
}

async function manualRefresh() {
  if (S.busy || S.anim || S.review) return;
  try {
    await refresh();
    if (!S.anim) schedulePoll(200);
  } catch (e) { toast(e.message, true); }
}

function schedulePoll(ms) {
  clearTimeout(S.pollTimer);
  if (!S.room || S.review) return;
  const delay = ms != null ? ms : 700;
  S.pollTimer = setTimeout(poll, delay);
}

async function poll() {
  if (!S.room || S.review) return;
  if (S.anim) { schedulePoll(120); return; }
  if (S.busy) { schedulePoll(200); return; }
  if (!$("markPop").classList.contains("hidden")) { schedulePoll(500); return; }
  try {
    await refresh();
    if (S.anim || S.review) return;
    const myTurn = !S.spectator && S.state && S.state.turn === S.seat;
    schedulePoll(myTurn ? 1000 : 550);
  } catch (e) {
    schedulePoll(1500);
  }
}

/* ---------- lobby ---------- */

function openLobby() {
  $("lobby").classList.remove("hidden");
}
function closeLobby() {
  $("lobby").classList.add("hidden");
}

function saveSession() {
  if (!S.room) return;
  localStorage.setItem("junqi.room", JSON.stringify({
    room: S.room, key: S.key, seat: S.seat, viewer: S.viewer, spectator: S.spectator,
  }));
}

function resetRoomState() {
  clearTimeout(S.pollTimer);
  stopAnim();
  S.state = null;
  S.liveState = null;
  S.sel = null;
  S.advice = null;
  S.setup = null;
  S.setupMode = false;
  S.swapIdx = null;
  S.setupMsg = "";
  S.review = false;
  S.reviewPly = 0;
  closeMark();
  loadMarks();
  S.autoMarked = autoMarkDone();
}

async function createRoom() {
  const map = $("fMap").value;
  const vis = $("fVis").value;
  const mode = $("fMode").value;
  const bot = $("fBot").value;
  if (mode === "observe") {
    try {
      const res = await api("/api/observe", { map, vis });
      S.room = res.room; S.key = res.key; S.seat = 0; S.viewer = 0; S.spectator = false;
      resetRoomState();
      saveSession();
      S.board = await api(`/api/board?map=${res.state.map}`);
      S.geom = buildGeom(S.board);
      await api("/api/layout", { room: S.room, key: S.key, seat: 0, layout: [] });
      closeLobby();
      window.scrollTo(0, 0);
      await refresh();
      schedulePoll(250);
    } catch (e) {
      $("lobbyMsg").textContent = e.message;
    }
    return;
  }

  let seats, quick = false, spectator = false, realMap = map, humanSeat = 0;
  if (mode === "ai4") {
    seats = [`bot:${bot}`, `bot:${bot}`, "human", `bot:${bot}`];
    humanSeat = 2;
  } else if (mode === "ai1v1") {
    seats = [`bot:${bot}`, "open", "human", "open"];
    humanSeat = 2;
  } else if (mode === "hot2") {
    seats = [`bot:${bot}`, "open", "human", "open"];
    humanSeat = 2;
    realMap = "two";
  } else if (mode === "show") {
    seats = [`bot:${bot}`, `bot:${bot}`, `bot:${bot}`, `bot:${bot}`];
    quick = true;
    spectator = true;
    humanSeat = -1;
  } else {
    seats = ["human", "open", "open", "open"];
  }

  try {
    const res = await api("/api/rooms", { map: realMap, vis, seats, quick });
    S.room = res.room; S.key = res.key;
    S.seat = humanSeat; S.viewer = humanSeat; S.spectator = spectator;
    resetRoomState();
    saveSession();
    S.board = await api(`/api/board?map=${realMap}`);
    S.geom = buildGeom(S.board);
    closeLobby();
    window.scrollTo(0, 0);
    // Give the human a valid starting layout; they can swap pieces in setup.
    if (!spectator && res.state.phase === "setup") {
      await api("/api/layout", { room: S.room, key: S.key, seat: S.seat, layout: [] });
    }
    await refresh();
    schedulePoll(250);
  } catch (e) {
    $("lobbyMsg").textContent = e.message;
  }
}

async function joinRoom() {
  const room = $("jRoom").value.trim();
  const key = $("jKey").value.trim();
  const seat = +$("jSeat").value;
  if (!room) { $("lobbyMsg").textContent = "请填房间号"; return; }
  S.room = room; S.key = key; S.seat = seat; S.viewer = seat; S.spectator = false;
  resetRoomState();
  try {
    const st = await api("/api/join", { room, key, seat });
    await ensureBoard(st);
    S.liveState = null;
    applyLive(st);
    saveSession();
    closeLobby();
    window.scrollTo(0, 0);
    schedulePoll(250);
  } catch (e) {
    $("lobbyMsg").textContent = e.message;
    S.room = null;
    S.state = null;
    S.liveState = null;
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
  render();
}

/* ---------- wiring ---------- */

$("board").addEventListener("click", ev => {
  const g = ev.target.closest("[data-id]");
  if (!g) return;
  const id = +g.getAttribute("data-id");
  onBoardClick(id).catch(e => toast(e.message, true));
});

$("board").addEventListener("contextmenu", ev => {
  ev.preventDefault();
  const g = ev.target.closest("[data-id]");
  if (!g) return;
  openMark(+g.getAttribute("data-id"), ev.clientX, ev.clientY);
});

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

$("btnReplayPrev").onclick = () => {
  if (S.reviewPly > 0) fetchReplay(S.reviewPly - 1);
};
$("btnReplayNext").onclick = replayForward;
$("btnReplayLive").onclick = exitReview;
$("replayRange").addEventListener("input", ev => {
  if (S.anim) return;
  S.reviewPly = +ev.target.value;
  updateReplayCard();
  clearTimeout(S.reviewTimer);
  S.reviewTimer = setTimeout(() => fetchReplay(S.reviewPly), 120);
});

const quickBox = $("markQuick");
for (const text of QUICK_MARKS) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = text;
  b.setAttribute("data-mark", text);
  b.onclick = () => {
    $("markText").value = text;
    applyMark();
  };
  quickBox.appendChild(b);
}
$("markText").addEventListener("keydown", ev => {
  if (ev.key === "Enter") { ev.preventDefault(); applyMark(); }
});
document.querySelectorAll("#markPop [data-size]").forEach(b => {
  b.onclick = () => {
    S.markSize = Number(b.getAttribute("data-size"));
    for (const x of document.querySelectorAll("#markPop [data-size]")) {
      x.classList.toggle("active", x === b);
    }
  };
});
$("btnMarkApply").onclick = applyMark;
$("btnMarkClear").onclick = clearMark;
$("btnMarkClose").onclick = closeMark;
document.addEventListener("click", ev => {
  const pop = $("markPop");
  if (pop.classList.contains("hidden")) return;
  if (ev.target.closest("#markPop") || ev.target.closest("[data-id]")) return;
  closeMark();
});
document.addEventListener("keydown", ev => {
  if (ev.key === "Escape") {
    if (!$("markPop").classList.contains("hidden")) closeMark();
    else if (S.review) exitReview();
  }
});

$("btnAdvice").onclick = async () => {
  const st = S.state;
  if (!st || st.phase !== "playing" || S.review || S.spectator) return;
  $("advice").textContent = "AI 思考中…";
  try {
    const a = await api("/api/advice", { room: S.room, key: S.key, seat: st.turn });
    S.advice = a;
    const why = (a.reasons || []).map(r => `<div>· ${escapeXml(r)}</div>`).join("");
    $("advice").innerHTML =
      `建议 <b>${seatLabel(st.turn)}</b>：<b>${a.from} → ${a.to}</b>（${a.ms} ms）` +
      (why ? `<div class="why">${why}</div>` : "");
    render();
  } catch (e) {
    $("advice").textContent = e.message;
  }
};

let resizeTimer = null;
window.addEventListener("resize", () => {
  if (resizeTimer) clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => render(), 150);
});

(async function boot() {
  S.board = await api("/api/board?map=four");
  S.geom = buildGeom(S.board);
  const saved = localStorage.getItem("junqi.room");
  if (saved) {
    try {
      const r = JSON.parse(saved);
      S.room = r.room; S.key = r.key; S.seat = r.seat; S.viewer = r.viewer;
      S.spectator = !!r.spectator;
      resetRoomState();
      await refresh();
      schedulePoll(300);
    } catch (e) {
      S.room = null;
      S.state = null;
    }
  }
  if (!S.room) openLobby();
  render();
})();
