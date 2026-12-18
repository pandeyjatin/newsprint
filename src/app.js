const invoke = window.__TAURI__?.core?.invoke;

const state = {
  puzzles: [],
  activePuzzleId: null,
  clues: new Array(81).fill(0),
  current: new Array(81).fill(0),
  pencilMasks: new Array(81).fill(0),
  selectedIdx: 0,
  pencilMode: false,
  editCluesMode: false,
  undoStack: [],
  redoStack: [],
  elapsedSeconds: 0,
  timerPaused: false,
  dirty: false,
  autosaveTimer: null,
  conflicts: new Set(),
  lastPasteAt: 0,

  // Import inspector state
  importImageB64: null,
  importFilename: null,
  importImgObj: null,
  importOcr: null,
  importBoard: new Array(81).fill(0),
  importCorners: null, // [[x,y]x4] normalized
  importSelectedIdx: 0,
  draggingCorner: -1,
};

const els = {
  puzzleList: document.getElementById("puzzleList"),
  archiveCount: document.getElementById("archiveCount"),
  mastheadToday: document.getElementById("mastheadToday"),
  saveLocPath: document.getElementById("saveLocPath"),
  toastBanner: document.getElementById("toastBanner"),
  searchInput: document.getElementById("searchInput"),
  filterDate: document.getElementById("filterDate"),
  sortOrder: document.getElementById("sortOrder"),
  emptyStage: document.getElementById("emptyStage"),
  playStage: document.getElementById("playStage"),
  playBoard: document.getElementById("playBoard"),
  solvedStamp: document.getElementById("solvedStamp"),
  numpad: document.getElementById("numpad"),
  metaTitle: document.getElementById("metaTitle"),
  metaSource: document.getElementById("metaSource"),
  metaDate: document.getElementById("metaDate"),
  metaTime: document.getElementById("metaTime"),
  metaMemo: document.getElementById("metaMemo"),
  timerDisplay: document.getElementById("timerDisplay"),
  btnToggleTimer: document.getElementById("btnToggleTimer"),
  saveStatus: document.getElementById("saveStatus"),
  solverStatus: document.getElementById("solverStatus"),
  hintBanner: document.getElementById("hintBanner"),
  hintText: document.getElementById("hintText"),
  btnModeNormal: document.getElementById("btnModeNormal"),
  btnModePencil: document.getElementById("btnModePencil"),
  btnEditClues: document.getElementById("btnEditClues"),

  importModal: document.getElementById("importModal"),
  cornerCanvas: document.getElementById("cornerCanvas"),
  rectifiedPreview: document.getElementById("rectifiedPreview"),
  ocrBoard: document.getElementById("ocrBoard"),
  diagMethod: document.getElementById("diagMethod"),
  diagClues: document.getElementById("diagClues"),
  diagSolvable: document.getElementById("diagSolvable"),
  diagCorr: document.getElementById("diagCorr"),
  inspectorTitle: document.getElementById("inspectorTitle"),
  probBars: document.getElementById("probBars"),
  quickEditRow: document.getElementById("quickEditRow"),
  impTitle: document.getElementById("impTitle"),
  impSource: document.getElementById("impSource"),
  impDate: document.getElementById("impDate"),
  impTime: document.getElementById("impTime"),
  impMemo: document.getElementById("impMemo"),
  importWarning: document.getElementById("importWarning"),
  dragOverlay: document.getElementById("dragOverlay"),
  fileInput: document.getElementById("fileInput"),
};

let toastTimeout = null;
function showToast(msg) {
  els.toastBanner.textContent = msg;
  els.toastBanner.classList.remove("hidden");
  clearTimeout(toastTimeout);
  toastTimeout = setTimeout(() => els.toastBanner.classList.add("hidden"), 3200);
}

function fmtDuration(sec) {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function nowDateTimeLocal() {
  const d = new Date();
  const yyyy = d.getFullYear();
  const mm = String(d.getMonth() + 1).padStart(2, "0");
  const dd = String(d.getDate()).padStart(2, "0");
  const hh = String(d.getHours()).padStart(2, "0");
  const min = String(d.getMinutes()).padStart(2, "0");
  return { date: `${yyyy}-${mm}-${dd}`, time: `${hh}:${min}` };
}

function setDirty(flag) {
  state.dirty = flag;
  if (flag) {
    els.saveStatus.textContent = "Saving...";
    els.saveStatus.classList.add("dirty");
  } else {
    els.saveStatus.textContent = "Autosaved ✓";
    els.saveStatus.classList.remove("dirty");
  }
}

function scheduleAutosave(delayMs = 300) {
  setDirty(true);
  clearTimeout(state.autosaveTimer);
  state.autosaveTimer = setTimeout(() => {
    saveCurrentPuzzle();
  }, delayMs);
}

function computeConflicts(board) {
  const bad = new Set();
  for (let r = 0; r < 9; r++) {
    const seen = new Map();
    for (let c = 0; c < 9; c++) {
      const idx = r * 9 + c;
      const v = board[idx];
      if (!v) continue;
      if (seen.has(v)) {
        bad.add(idx);
        bad.add(seen.get(v));
      } else {
        seen.set(v, idx);
      }
    }
  }
  for (let c = 0; c < 9; c++) {
    const seen = new Map();
    for (let r = 0; r < 9; r++) {
      const idx = r * 9 + c;
      const v = board[idx];
      if (!v) continue;
      if (seen.has(v)) {
        bad.add(idx);
        bad.add(seen.get(v));
      } else {
        seen.set(v, idx);
      }
    }
  }
  for (let b = 0; b < 9; b++) {
    const br = Math.floor(b / 3) * 3;
    const bc = (b % 3) * 3;
    const seen = new Map();
    for (let dr = 0; dr < 3; dr++) {
      for (let dc = 0; dc < 3; dc++) {
        const idx = (br + dr) * 9 + (bc + dc);
        const v = board[idx];
        if (!v) continue;
        if (seen.has(v)) {
          bad.add(idx);
          bad.add(seen.get(v));
        } else {
          seen.set(v, idx);
        }
      }
    }
  }
  return bad;
}

function isSamePeer(a, b) {
  if (a === b) return false;
  const ar = Math.floor(a / 9), ac = a % 9;
  const br = Math.floor(b / 9), bc = b % 9;
  if (ar === br || ac === bc) return true;
  return Math.floor(ar / 3) === Math.floor(br / 3) && Math.floor(ac / 3) === Math.floor(bc / 3);
}

function renderPlayBoard() {
  state.conflicts = computeConflicts(state.current);
  const selVal = state.current[state.selectedIdx];
  const isSolved = state.current.every((v) => v >= 1 && v <= 9) && state.conflicts.size === 0;
  els.solvedStamp.classList.toggle("hidden", !isSolved);

  els.playBoard.innerHTML = "";
  for (let i = 0; i < 81; i++) {
    const r = Math.floor(i / 9);
    const c = i % 9;
    const cell = document.createElement("div");
    cell.className = "cell";
    cell.dataset.row = r;
    cell.dataset.col = c;
    cell.dataset.idx = i;

    const isClue = state.clues[i] !== 0;
    const val = state.current[i];

    if (isClue) cell.classList.add("clue");
    else if (val !== 0) cell.classList.add("player");

    if (i === state.selectedIdx) cell.classList.add("selected");
    else if (isSamePeer(i, state.selectedIdx)) cell.classList.add("peer");

    if (selVal !== 0 && val === selVal && i !== state.selectedIdx) {
      cell.classList.add("same-digit");
    }
    if (state.conflicts.has(i)) cell.classList.add("conflict");

    if (val !== 0) {
      cell.textContent = String(val);
    } else if (state.pencilMasks[i] !== 0) {
      const pg = document.createElement("div");
      pg.className = "pencil-grid";
      for (let d = 1; d <= 9; d++) {
        const sp = document.createElement("span");
        if ((state.pencilMasks[i] & (1 << (d - 1))) !== 0) {
          sp.textContent = String(d);
        }
        pg.appendChild(sp);
      }
      cell.appendChild(pg);
    }

    cell.addEventListener("click", () => {
      state.selectedIdx = i;
      renderPlayBoard();
      els.playBoard.focus();
    });
    els.playBoard.appendChild(cell);
  }
  renderNumpad();
}

function renderNumpad() {
  const counts = new Array(10).fill(0);
  for (const v of state.current) {
    if (v >= 1 && v <= 9) counts[v]++;
  }
  els.numpad.innerHTML = "";
  for (let d = 1; d <= 9; d++) {
    const rem = Math.max(0, 9 - counts[d]);
    const btn = document.createElement("button");
    btn.className = "num-btn" + (rem === 0 ? " done" : "");
    btn.innerHTML = `<span class="digit">${d}</span><span class="rem">${rem} left</span>`;
    btn.addEventListener("click", () => applyDigitInput(d));
    els.numpad.appendChild(btn);
  }
}

function pushUndo() {
  state.undoStack.push({
    clues: state.clues.slice(),
    current: state.current.slice(),
    pencilMasks: state.pencilMasks.slice(),
  });
  if (state.undoStack.length > 100) state.undoStack.shift();
  state.redoStack = [];
}

function applyDigitInput(digit, forcePencil = false) {
  const idx = state.selectedIdx;
  if (idx < 0 || idx >= 81) return;

  if (state.editCluesMode) {
    pushUndo();
    state.clues[idx] = digit;
    state.current[idx] = digit;
    state.pencilMasks[idx] = 0;
    renderPlayBoard();
    scheduleAutosave(250);
    return;
  }

  if (state.clues[idx] !== 0) return; // Fixed newspaper clue

  pushUndo();
  if (digit === 0) {
    state.current[idx] = 0;
    state.pencilMasks[idx] = 0;
  } else if (state.pencilMode || forcePencil) {
    state.current[idx] = 0;
    state.pencilMasks[idx] ^= 1 << (digit - 1);
  } else {
    state.current[idx] = state.current[idx] === digit ? 0 : digit;
    state.pencilMasks[idx] = 0;
    if (state.current[idx] !== 0) {
      const bit = ~(1 << (digit - 1));
      for (let j = 0; j < 81; j++) {
        if (isSamePeer(idx, j)) state.pencilMasks[j] &= bit;
      }
    }
  }
  renderPlayBoard();
  scheduleAutosave(250);
  checkCompletionBanner();
}

function checkCompletionBanner() {
  if (state.current.every((v) => v >= 1 && v <= 9) && state.conflicts.size === 0) {
    state.timerPaused = true;
    els.btnToggleTimer.textContent = "▶";
    els.solverStatus.textContent = "Puzzle Solved!";
    els.solverStatus.className = "solver-status ok";
    saveCurrentPuzzle();
  }
}

function renderSidebar() {
  const q = els.searchInput.value.trim().toLowerCase();
  const fDate = els.filterDate.value;
  const sort = els.sortOrder.value;

  let list = state.puzzles.filter((p) => {
    if (fDate && p.puzzle_date !== fDate) return false;
    if (q) {
      const hay = `${p.title} ${p.source} ${p.puzzle_date} ${p.puzzle_time} ${p.memo}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  if (sort === "oldest") {
    list.sort((a, b) => `${a.puzzle_date} ${a.puzzle_time}`.localeCompare(`${b.puzzle_date} ${b.puzzle_time}`));
  } else if (sort === "incomplete") {
    list.sort((a, b) => Number(a.completed) - Number(b.completed));
  }

  els.archiveCount.textContent = `${state.puzzles.length} edition${state.puzzles.length === 1 ? "" : "s"}`;
  els.puzzleList.innerHTML = "";

  if (list.length === 0) {
    const empty = document.createElement("div");
    empty.style.cssText = "text-align:center;color:#665f52;padding:24px 8px;font-size:12px;font-style:italic;";
    empty.textContent = state.puzzles.length === 0
      ? "Archive is empty. Drop or paste (Ctrl+V) a newspaper screenshot!"
      : "No saved editions match your search or date filter.";
    els.puzzleList.appendChild(empty);
    return;
  }

  for (const p of list) {
    const card = document.createElement("div");
    card.className = "puzzle-card" + (p.id === state.activePuzzleId ? " active" : "");

    if (p.thumbnail_b64) {
      const img = document.createElement("img");
      img.className = "card-thumb";
      img.src = p.thumbnail_b64;
      img.alt = p.title;
      card.appendChild(img);
    } else {
      const fb = document.createElement("div");
      fb.className = "card-thumb-fallback";
      for (let k = 0; k < 9; k++) fb.appendChild(document.createElement("span"));
      card.appendChild(fb);
    }

    const filled = p.current.filter((v) => v > 0).length;
    const info = document.createElement("div");
    info.className = "card-info";
    info.innerHTML = `
      <div class="card-title">${escapeHtml(p.title || "Newspaper Sudoku")}</div>
      <div class="card-source">${escapeHtml(p.source || "PDF Clipping")}</div>
      <div class="card-meta-row">
        <span class="dt-badge">${escapeHtml(p.puzzle_date)} · ${escapeHtml(p.puzzle_time)}</span>
        <span class="prog-badge ${p.completed ? "done" : ""}">${p.completed ? "SOLVED ✓" : `${filled}/81`}</span>
      </div>
    `;
    card.appendChild(info);

    const del = document.createElement("button");
    del.className = "card-del";
    del.title = "Delete puzzle";
    del.textContent = "✕";
    del.addEventListener("click", async (e) => {
      e.stopPropagation();
      await invoke("delete_puzzle", { id: p.id });
      if (state.activePuzzleId === p.id) {
        state.activePuzzleId = null;
        els.playStage.classList.add("hidden");
        els.emptyStage.classList.remove("hidden");
      }
      await refreshLibrary();
    });
    card.appendChild(del);

    card.addEventListener("click", () => loadPuzzleIntoPlay(p));
    els.puzzleList.appendChild(card);
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function refreshLibrary() {
  state.puzzles = await invoke("list_puzzles");
  renderSidebar();
}

function loadPuzzleIntoPlay(p) {
  clearTimeout(state.autosaveTimer);
  state.activePuzzleId = p.id;
  state.clues = p.clues.slice();
  state.current = p.current.slice();
  state.pencilMasks = p.pencil_masks.slice();
  state.elapsedSeconds = p.elapsed_seconds || 0;
  state.timerPaused = p.completed;
  state.undoStack = [];
  state.redoStack = [];
  state.editCluesMode = false;
  els.btnEditClues.classList.remove("active");

  els.metaTitle.value = p.title || "";
  els.metaSource.value = p.source || "";
  els.metaDate.value = p.puzzle_date || nowDateTimeLocal().date;
  els.metaTime.value = p.puzzle_time || nowDateTimeLocal().time;
  els.metaMemo.value = p.memo || "";
  els.timerDisplay.textContent = fmtDuration(state.elapsedSeconds);
  els.btnToggleTimer.textContent = state.timerPaused ? "▶" : "⏸";
  els.solverStatus.textContent = p.completed ? "Puzzle Solved!" : "Ready";
  els.solverStatus.className = "solver-status" + (p.completed ? " ok" : "");
  els.hintBanner.classList.add("hidden");

  els.emptyStage.classList.add("hidden");
  els.playStage.classList.remove("hidden");
  setDirty(false);
  renderPlayBoard();
  renderSidebar();
}

async function saveCurrentPuzzle(thumbnailOverride = null) {
  clearTimeout(state.autosaveTimer);
  if (!state.activePuzzleId && state.clues.every((v) => v === 0) && state.current.every((v) => v === 0)) {
    return;
  }
  if (els.playStage.classList.contains("hidden")) {
    return;
  }
  const completed = state.current.every((v) => v >= 1 && v <= 9) && computeConflicts(state.current).size === 0;
  const existing = state.puzzles.find((x) => x.id === state.activePuzzleId);
  const dt = nowDateTimeLocal();

  const saved = await invoke("save_puzzle", {
    puzzle: {
      id: state.activePuzzleId,
      title: els.metaTitle.value.trim() || "Newspaper Sudoku",
      source: els.metaSource.value.trim(),
      puzzle_date: els.metaDate.value || dt.date,
      puzzle_time: els.metaTime.value || dt.time,
      clues: state.clues,
      current: state.current,
      pencil_masks: state.pencilMasks,
      elapsed_seconds: state.elapsedSeconds,
      completed,
      memo: els.metaMemo.value,
      thumbnail_b64: thumbnailOverride ?? existing?.thumbnail_b64 ?? null,
    },
  });
  state.activePuzzleId = saved.id;
  setDirty(false);
  await refreshLibrary();
}

// ---- Screenshot Import & OCR Inspector ----

function loadDataUrlIntoInspector(dataUrl, filename = "clipboard-screenshot.png") {
  state.importImageB64 = dataUrl;
  state.importFilename = filename;
  state.importCorners = null;

  const img = new Image();
  img.onload = async () => {
    state.importImgObj = img;
    await runOcrAndOpenModal(null);
  };
  img.src = dataUrl;
}

function handleImageBlob(blob, filename = "screenshot.png") {
  const reader = new FileReader();
  reader.onload = () => loadDataUrlIntoInspector(reader.result, filename);
  reader.readAsDataURL(blob);
}

async function handleClipboardPaste() {
  const now = Date.now();
  if (now - state.lastPasteAt < 400) return;
  state.lastPasteAt = now;

  // 1. Try standard browser async clipboard API first if available
  try {
    if (navigator.clipboard && typeof navigator.clipboard.read === "function") {
      const items = await navigator.clipboard.read();
      for (const item of items) {
        const imgType = item.types.find((t) => t.startsWith("image/"));
        if (imgType) {
          const blob = await item.getType(imgType);
          handleImageBlob(blob, "clipboard-screenshot.png");
          return;
        }
      }
    }
  } catch {
    // WebKitGTK frequently rejects navigator.clipboard.read(); fall back to native OS clipboard
  }

  // 2. Native Rust OS clipboard (GTK Clipboard + Wayland wl-paste + X11 xclip)
  try {
    const dataUrl = await invoke("read_clipboard_image");
    loadDataUrlIntoInspector(dataUrl, "clipboard-screenshot.png");
  } catch (err) {
    showToast(String(err));
  }
}

async function runOcrAndOpenModal(manualCorners) {
  els.importModal.classList.remove("hidden");
  els.diagMethod.textContent = "Scanning...";
  els.diagClues.textContent = "...";
  els.diagSolvable.textContent = "...";
  els.importWarning.classList.add("hidden");

  try {
    const res = await invoke("ocr_screenshot", {
      imageB64: state.importImageB64,
      manualCorners,
      filename: state.importFilename,
    });
    state.importOcr = res;
    state.importBoard = res.board.slice();
    state.importCorners = res.corners.map((pt) => pt.slice());
    state.importSelectedIdx = 0;

    if (!manualCorners) {
      const dt = nowDateTimeLocal();
      els.impDate.value = res.suggested_date || dt.date;
      els.impTime.value = res.suggested_time || dt.time;
      const baseName = (state.importFilename || "").replace(/\.[^.]+$/, "");
      els.impTitle.value = baseName && baseName !== "screenshot" && baseName !== "clipboard-screenshot"
        ? baseName
        : "Newspaper Sudoku";
      els.impSource.value = "";
      els.impMemo.value = state.importFilename ? `Imported from ${state.importFilename}` : "";
    }

    drawCornerCanvas();
    els.rectifiedPreview.src = res.rectified_preview_b64;
    els.diagMethod.textContent = res.grid_method + (res.dark_mode_inverted ? " (dark-mode inverted)" : "");
    els.diagClues.textContent = `${res.clue_count} clues`;

    if (res.solution_count === 1) {
      els.diagSolvable.textContent = "Unique solution ✓";
      els.diagSolvable.style.color = "var(--accent-sage)";
    } else if (res.solution_count > 1) {
      els.diagSolvable.textContent = "Valid (multiple solutions)";
      els.diagSolvable.style.color = "var(--accent-amber)";
    } else {
      els.diagSolvable.textContent = "Conflict / Unsolvable — check highlighted cells";
      els.diagSolvable.style.color = "var(--accent-red)";
    }

    if (res.corrections && res.corrections.length > 0) {
      els.diagCorr.textContent = res.corrections
        .map((c) => `R${Math.floor(c.index / 9) + 1}C${(c.index % 9) + 1}: ${c.from_digit}→${c.to_digit}`)
        .join(", ");
    } else {
      els.diagCorr.textContent = "None needed";
    }

    renderOcrBoard();
    renderCellInspector();
  } catch (err) {
    els.importWarning.textContent = `OCR error: ${err}`;
    els.importWarning.classList.remove("hidden");
  }
}

function drawCornerCanvas() {
  const img = state.importImgObj;
  const canvas = els.cornerCanvas;
  if (!img || !state.importCorners) return;

  const maxW = 360;
  const maxH = 300;
  const scale = Math.min(maxW / img.width, maxH / img.height, 1.0);
  canvas.width = Math.max(120, Math.round(img.width * scale));
  canvas.height = Math.max(120, Math.round(img.height * scale));

  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

  const pts = state.importCorners.map(([nx, ny]) => [nx * canvas.width, ny * canvas.height]);
  ctx.strokeStyle = "#215c4a";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < 4; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  ctx.closePath();
  ctx.stroke();

  const labels = ["TL", "TR", "BR", "BL"];
  pts.forEach(([x, y], i) => {
    ctx.fillStyle = i === state.draggingCorner ? "#9f2d20" : "#215c4a";
    ctx.beginPath();
    ctx.arc(x, y, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.fillStyle = "#fff";
    ctx.font = "bold 8px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(labels[i], x, y);
  });
}

function renderOcrBoard() {
  const conflicts = computeConflicts(state.importBoard);
  const cellsMeta = state.importOcr?.cells || [];
  els.ocrBoard.innerHTML = "";

  for (let i = 0; i < 81; i++) {
    const r = Math.floor(i / 9);
    const c = i % 9;
    const cell = document.createElement("div");
    cell.className = "cell";
    cell.dataset.row = r;
    cell.dataset.col = c;
    const val = state.importBoard[i];
    if (val !== 0) {
      cell.classList.add("clue");
      cell.textContent = String(val);
    }
    const meta = cellsMeta[i];
    if (meta) {
      if (meta.auto_corrected) cell.classList.add("csp-fixed");
      else if (val !== 0 && meta.confidence < 0.85) cell.classList.add("low-conf");
      if (meta.prototype_boosted) cell.classList.add("proto-dot");
    }
    if (conflicts.has(i)) cell.classList.add("conflict");
    if (i === state.importSelectedIdx) cell.classList.add("selected");

    cell.addEventListener("click", () => {
      state.importSelectedIdx = i;
      renderOcrBoard();
      renderCellInspector();
      els.ocrBoard.focus();
    });
    els.ocrBoard.appendChild(cell);
  }
}

async function reverifyImportBoard() {
  const check = await invoke("verify_board", { board: state.importBoard });
  if (check.solution_count === 1) {
    els.diagSolvable.textContent = "Unique solution ✓";
    els.diagSolvable.style.color = "var(--accent-sage)";
  } else if (check.solution_count > 1) {
    els.diagSolvable.textContent = "Valid (multiple solutions)";
    els.diagSolvable.style.color = "var(--accent-amber)";
  } else {
    els.diagSolvable.textContent = "Conflict / Unsolvable — adjust digit";
    els.diagSolvable.style.color = "var(--accent-red)";
  }
  els.diagClues.textContent = `${check.clue_count} clues`;
}

function setImportCellDigit(idx, digit) {
  state.importBoard[idx] = digit;
  renderOcrBoard();
  renderCellInspector();
  reverifyImportBoard();
}

function renderCellInspector() {
  const idx = state.importSelectedIdx;
  const r = Math.floor(idx / 9) + 1;
  const c = (idx % 9) + 1;
  const meta = state.importOcr?.cells?.[idx];
  const cur = state.importBoard[idx];

  els.inspectorTitle.textContent = `Cell R${r}C${c} · Current: ${cur === 0 ? "Empty" : cur}`;
  els.probBars.innerHTML = "";

  if (meta && meta.probs && cur !== 0) {
    const ranked = meta.probs
      .map((p, d) => ({ digit: d + 1, p }))
      .sort((a, b) => b.p - a.p)
      .slice(0, 4);

    for (const item of ranked) {
      const row = document.createElement("div");
      row.className = "prob-row";
      const pct = Math.round(item.p * 100);
      row.innerHTML = `
        <strong style="width:14px">${item.digit}</strong>
        <div class="prob-track"><div class="prob-fill" style="width:${pct}%"></div></div>
        <span style="width:34px;text-align:right">${pct}%</span>
      `;
      row.addEventListener("click", () => setImportCellDigit(idx, item.digit));
      els.probBars.appendChild(row);
    }
  } else {
    const info = document.createElement("div");
    info.style.cssText = "font-size:11px;color:#6f685c;font-style:italic;";
    info.textContent = "Empty cell detected (click a digit below to insert a printed clue).";
    els.probBars.appendChild(info);
  }

  els.quickEditRow.innerHTML = "";
  for (let d = 0; d <= 9; d++) {
    const b = document.createElement("button");
    b.className = "btn btn-xs " + (cur === d ? "btn-primary" : "btn-ghost");
    b.textContent = d === 0 ? "Clear" : String(d);
    b.addEventListener("click", () => setImportCellDigit(idx, d));
    els.quickEditRow.appendChild(b);
  }
}

// Corner Canvas Pointer Dragging
els.cornerCanvas.addEventListener("mousedown", (e) => {
  if (!state.importCorners) return;
  const rect = els.cornerCanvas.getBoundingClientRect();
  const nx = (e.clientX - rect.left) / rect.width;
  const ny = (e.clientY - rect.top) / rect.height;
  let best = -1;
  let bestDist = 0.08;
  state.importCorners.forEach(([cx, cy], i) => {
    const dist = Math.hypot(cx - nx, cy - ny);
    if (dist < bestDist) {
      bestDist = dist;
      best = i;
    }
  });
  state.draggingCorner = best;
  drawCornerCanvas();
});

window.addEventListener("mousemove", (e) => {
  if (state.draggingCorner < 0 || !state.importCorners) return;
  const rect = els.cornerCanvas.getBoundingClientRect();
  const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
  state.importCorners[state.draggingCorner] = [nx, ny];
  drawCornerCanvas();
});

window.addEventListener("mouseup", () => {
  if (state.draggingCorner >= 0) {
    state.draggingCorner = -1;
    drawCornerCanvas();
  }
});

// ---- Event Bindings ----

document.getElementById("btnOpenImport").addEventListener("click", () => els.fileInput.click());
document.getElementById("btnChooseFileHero").addEventListener("click", () => els.fileInput.click());
document.getElementById("btnChooseAnother").addEventListener("click", () => els.fileInput.click());

document.getElementById("btnPasteSidebar").addEventListener("click", handleClipboardPaste);
document.getElementById("btnPasteHero").addEventListener("click", handleClipboardPaste);
document.getElementById("btnPasteModal").addEventListener("click", handleClipboardPaste);

document.getElementById("btnOpenSaveFolder").addEventListener("click", async () => {
  try {
    await invoke("open_save_folder");
  } catch (err) {
    showToast(String(err));
  }
});

els.fileInput.addEventListener("change", (e) => {
  const f = e.target.files?.[0];
  if (f) handleImageBlob(f, f.name);
  els.fileInput.value = "";
});

document.getElementById("btnNewBlank").addEventListener("click", async () => {
  const dt = nowDateTimeLocal();
  const created = await invoke("save_puzzle", {
    puzzle: {
      id: null,
      title: "Untitled Edition",
      source: "Manual Entry",
      puzzle_date: dt.date,
      puzzle_time: dt.time,
      clues: new Array(81).fill(0),
      current: new Array(81).fill(0),
      pencil_masks: new Array(81).fill(0),
      elapsed_seconds: 0,
      completed: false,
      memo: "",
      thumbnail_b64: null,
    },
  });
  await refreshLibrary();
  loadPuzzleIntoPlay(created);
  state.editCluesMode = true;
  els.btnEditClues.classList.add("active");
});

document.getElementById("btnCloseModal").addEventListener("click", () => {
  els.importModal.classList.add("hidden");
});

document.getElementById("btnResetCorners").addEventListener("click", () => runOcrAndOpenModal(null));
document.getElementById("btnRescanCorners").addEventListener("click", () => runOcrAndOpenModal(state.importCorners));

document.getElementById("btnImpNow").addEventListener("click", () => {
  const dt = nowDateTimeLocal();
  els.impDate.value = dt.date;
  els.impTime.value = dt.time;
});
document.getElementById("btnImpMorning").addEventListener("click", () => { els.impTime.value = "07:00"; });
document.getElementById("btnImpEvening").addEventListener("click", () => { els.impTime.value = "18:00"; });

document.getElementById("btnMetaNow").addEventListener("click", () => {
  const dt = nowDateTimeLocal();
  els.metaDate.value = dt.date;
  els.metaTime.value = dt.time;
  scheduleAutosave(150);
});

document.getElementById("btnConfirmImport").addEventListener("click", async () => {
  const dt = nowDateTimeLocal();
  const board = state.importBoard.slice();
  const created = await invoke("save_puzzle", {
    puzzle: {
      id: null,
      title: els.impTitle.value.trim() || "Newspaper Sudoku",
      source: els.impSource.value.trim() || "Newspaper PDF",
      puzzle_date: els.impDate.value || dt.date,
      puzzle_time: els.impTime.value || dt.time,
      clues: board,
      current: board.slice(),
      pencil_masks: new Array(81).fill(0),
      elapsed_seconds: 0,
      completed: false,
      memo: els.impMemo.value,
      thumbnail_b64: state.importOcr?.rectified_preview_b64 || null,
    },
  });
  els.importModal.classList.add("hidden");
  await refreshLibrary();
  loadPuzzleIntoPlay(created);
});

// Play Controls
els.btnModeNormal.addEventListener("click", () => {
  state.pencilMode = false;
  els.btnModeNormal.classList.add("active");
  els.btnModePencil.classList.remove("active");
});
els.btnModePencil.addEventListener("click", () => {
  state.pencilMode = true;
  els.btnModePencil.classList.add("active");
  els.btnModeNormal.classList.remove("active");
});

document.getElementById("btnErase").addEventListener("click", () => applyDigitInput(0));

document.getElementById("btnUndo").addEventListener("click", () => {
  const prev = state.undoStack.pop();
  if (!prev) return;
  state.redoStack.push({
    clues: state.clues.slice(),
    current: state.current.slice(),
    pencilMasks: state.pencilMasks.slice(),
  });
  state.clues = prev.clues;
  state.current = prev.current;
  state.pencilMasks = prev.pencilMasks;
  renderPlayBoard();
  scheduleAutosave(250);
});

document.getElementById("btnRedo").addEventListener("click", () => {
  const nxt = state.redoStack.pop();
  if (!nxt) return;
  state.undoStack.push({
    clues: state.clues.slice(),
    current: state.current.slice(),
    pencilMasks: state.pencilMasks.slice(),
  });
  state.clues = nxt.clues;
  state.current = nxt.current;
  state.pencilMasks = nxt.pencilMasks;
  renderPlayBoard();
  scheduleAutosave(250);
});

document.getElementById("btnAutoPencil").addEventListener("click", () => {
  pushUndo();
  for (let i = 0; i < 81; i++) {
    if (state.current[i] !== 0) {
      state.pencilMasks[i] = 0;
      continue;
    }
    let used = 0;
    for (let j = 0; j < 81; j++) {
      if (isSamePeer(i, j) && state.current[j] !== 0) {
        used |= 1 << (state.current[j] - 1);
      }
    }
    state.pencilMasks[i] = (~used) & 0x1ff;
  }
  renderPlayBoard();
  scheduleAutosave(250);
});

document.getElementById("btnHint").addEventListener("click", async () => {
  const hint = await invoke("get_hint", { current: state.current });
  if (!hint) {
    els.solverStatus.textContent = "Cannot compute hint — resolve conflicts first.";
    els.solverStatus.className = "solver-status err";
    return;
  }
  state.selectedIdx = hint.index;
  pushUndo();
  state.current[hint.index] = hint.digit;
  state.pencilMasks[hint.index] = 0;
  els.hintText.textContent = hint.reason;
  els.hintBanner.classList.remove("hidden");
  renderPlayBoard();
  scheduleAutosave(250);
  checkCompletionBanner();
});

document.getElementById("btnCloseHint").addEventListener("click", () => {
  els.hintBanner.classList.add("hidden");
});

document.getElementById("btnCheck").addEventListener("click", async () => {
  const check = await invoke("verify_board", { board: state.current });
  if (check.conflicts.length > 0) {
    els.solverStatus.textContent = `${check.conflicts.length} conflicting cell(s) highlighted in red.`;
    els.solverStatus.className = "solver-status err";
  } else if (check.solution_count === 1) {
    els.solverStatus.textContent = "Board is consistent with a unique solution ✓";
    els.solverStatus.className = "solver-status ok";
  } else if (check.solution_count > 1) {
    els.solverStatus.textContent = "No conflicts, but multiple solutions exist.";
    els.solverStatus.className = "solver-status";
  } else {
    els.solverStatus.textContent = "Current entries lead to an unsolvable state!";
    els.solverStatus.className = "solver-status err";
  }
});

document.getElementById("btnSolve").addEventListener("click", async () => {
  try {
    const solved = await invoke("solve_board", { board: state.current });
    pushUndo();
    state.current = solved;
    state.pencilMasks.fill(0);
    renderPlayBoard();
    scheduleAutosave(150);
    checkCompletionBanner();
  } catch (err) {
    els.solverStatus.textContent = String(err);
    els.solverStatus.className = "solver-status err";
  }
});

els.btnEditClues.addEventListener("click", () => {
  state.editCluesMode = !state.editCluesMode;
  els.btnEditClues.classList.toggle("active", state.editCluesMode);
  els.solverStatus.textContent = state.editCluesMode
    ? "Editing printed clues — click again when done."
    : "Ready";
});

document.getElementById("btnSaveNow").addEventListener("click", () => saveCurrentPuzzle());

[els.metaTitle, els.metaSource, els.metaDate, els.metaTime, els.metaMemo].forEach((inp) => {
  inp.addEventListener("input", () => scheduleAutosave(400));
  inp.addEventListener("change", () => saveCurrentPuzzle());
});

els.btnToggleTimer.addEventListener("click", () => {
  state.timerPaused = !state.timerPaused;
  els.btnToggleTimer.textContent = state.timerPaused ? "▶" : "⏸";
  saveCurrentPuzzle();
});

setInterval(() => {
  if (!els.playStage.classList.contains("hidden") && !state.timerPaused) {
    state.elapsedSeconds++;
    els.timerDisplay.textContent = fmtDuration(state.elapsedSeconds);
    if (state.elapsedSeconds % 10 === 0) {
      saveCurrentPuzzle();
    }
  }
}, 1000);

window.addEventListener("beforeunload", () => {
  if (state.dirty) {
    saveCurrentPuzzle();
  }
});

// Search & Filters
[els.searchInput, els.filterDate, els.sortOrder].forEach((el) => {
  el.addEventListener("input", renderSidebar);
  el.addEventListener("change", renderSidebar);
});

// Keyboard navigation + reliable Ctrl+V everywhere outside text inputs
window.addEventListener("keydown", (e) => {
  const inTextInput =
    document.activeElement &&
    (["TEXTAREA", "SELECT"].includes(document.activeElement.tagName) ||
      (document.activeElement.tagName === "INPUT" &&
        ["text", "search", "date", "time"].includes(document.activeElement.type)));

  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "v" && !inTextInput) {
    e.preventDefault();
    handleClipboardPaste();
    return;
  }

  if (inTextInput) return;

  // OCR Modal active
  if (!els.importModal.classList.contains("hidden")) {
    if (e.key >= "1" && e.key <= "9") {
      setImportCellDigit(state.importSelectedIdx, Number(e.key));
    } else if (e.key === "0" || e.key === "Backspace" || e.key === "Delete") {
      setImportCellDigit(state.importSelectedIdx, 0);
    } else if (e.key === "ArrowRight") {
      state.importSelectedIdx = Math.min(80, state.importSelectedIdx + 1);
      renderOcrBoard();
      renderCellInspector();
    } else if (e.key === "ArrowLeft") {
      state.importSelectedIdx = Math.max(0, state.importSelectedIdx - 1);
      renderOcrBoard();
      renderCellInspector();
    } else if (e.key === "ArrowDown") {
      state.importSelectedIdx = Math.min(80, state.importSelectedIdx + 9);
      renderOcrBoard();
      renderCellInspector();
    } else if (e.key === "ArrowUp") {
      state.importSelectedIdx = Math.max(0, state.importSelectedIdx - 9);
      renderOcrBoard();
      renderCellInspector();
    }
    return;
  }

  if (els.playStage.classList.contains("hidden")) return;

  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
    e.preventDefault();
    document.getElementById("btnUndo").click();
    return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
    e.preventDefault();
    document.getElementById("btnRedo").click();
    return;
  }

  if (e.key.toLowerCase() === "n") {
    if (state.pencilMode) els.btnModeNormal.click();
    else els.btnModePencil.click();
    return;
  }
  if (e.key >= "1" && e.key <= "9") {
    applyDigitInput(Number(e.key), e.shiftKey);
  } else if (e.key === "0" || e.key === "Backspace" || e.key === "Delete") {
    applyDigitInput(0);
  } else if (e.key === "ArrowRight" || e.key.toLowerCase() === "d") {
    state.selectedIdx = (state.selectedIdx + 1) % 81;
    renderPlayBoard();
  } else if (e.key === "ArrowLeft" || e.key.toLowerCase() === "a") {
    state.selectedIdx = (state.selectedIdx + 80) % 81;
    renderPlayBoard();
  } else if (e.key === "ArrowDown" || e.key.toLowerCase() === "s") {
    state.selectedIdx = (state.selectedIdx + 9) % 81;
    renderPlayBoard();
  } else if (e.key === "ArrowUp" || e.key.toLowerCase() === "w") {
    state.selectedIdx = (state.selectedIdx + 72) % 81;
    renderPlayBoard();
  }
});

// Fallback DOM Paste event (if WebView delivers clipboardData directly)
window.addEventListener("paste", (e) => {
  const items = e.clipboardData?.items;
  if (!items) return;
  for (const item of items) {
    if (item.type.startsWith("image/")) {
      const blob = item.getAsFile();
      if (blob) {
        e.preventDefault();
        state.lastPasteAt = Date.now();
        handleImageBlob(blob, "clipboard-screenshot.png");
      }
      return;
    }
  }
});

// Global Drag & Drop
let dragDepth = 0;
window.addEventListener("dragenter", (e) => {
  e.preventDefault();
  dragDepth++;
  els.dragOverlay.classList.remove("hidden");
});
window.addEventListener("dragleave", (e) => {
  e.preventDefault();
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) els.dragOverlay.classList.add("hidden");
});
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0;
  els.dragOverlay.classList.add("hidden");
  const file = e.dataTransfer?.files?.[0];
  if (file && file.type.startsWith("image/")) {
    handleImageBlob(file, file.name);
  }
});

// Init
(async function init() {
  const today = new Date();
  els.mastheadToday.textContent = today
    .toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric", year: "numeric" })
    .toUpperCase();
  try {
    const loc = await invoke("get_save_location");
    els.saveLocPath.textContent = loc;
    els.saveLocPath.title = loc;
  } catch {
    els.saveLocPath.textContent = "AppData/puzzles.json";
  }
  await refreshLibrary();
})();
