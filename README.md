# Newsprint Sudoku

> **Newspaper PDF Screenshot Sudoku Importer, Smart OCR Engine & Puzzle Studio — built with Tauri v2 + Rust.**

Throw in a screenshot from a newspaper PDF (drag & drop, paste from clipboard with `Ctrl+V`, or pick a file), automatically extract and verify the 9×9 puzzle with a custom zero-dependency Rust OCR pipeline, label it with date, time, and newspaper edition metadata, and play or solve it offline.

---

## Why This OCR Pipeline Is Different

General-purpose OCR tools (like raw Tesseract) struggle on single isolated digits inside 9×9 grid lines, shaded 3×3 newspaper boxes, serif/sans-serif font variations, and slightly skewed PDF scans. **Newsprint Sudoku** uses a domain-specific **4-stage Rust vision + constraint-solving pipeline** with zero external runtime binaries:

```text
Screenshot (PNG/JPEG/WebP, Light or Dark Mode)
   │
   ▼
1. Polarity Auto-Detect + 2D Integral Adaptive Thresholding
   │
   ▼
2. Dual Grid Detection & 3×3 Homography Perspective Warp (648×648)
   ├── Primary: Connected-component quad + robust edge-line intersection
   └── Fallback: 2D integral saturated-gradient 9×9 periodicity lattice
   │
   ▼
3. Border-Stripping Cell Extraction & Aspect-Preserved 28×28 Normalization
   │
   ▼
4. Three-Layer Digit Recognition & Error Correction
   ├── Stage A: Embedded Multi-Font CNN (226 KB weights, 99.81% unseen-font val acc)
   ├── Stage B: Intra-Puzzle Font Prototype Boost (cosine template matching within same puzzle)
   └── Stage C: Sudoku CSP Belief-Guided Disambiguation (1–3 cell log-prob repair to unique solution)
```

### Clever Techniques Built In
- **Handles tricky newspaper layouts**: Works on screenshots containing mastheads, dates, surrounding article text, alternating grey-shaded 3×3 boxes (NYT / Guardian style), borderless grids, 3°+ scan skew, and dark-mode PDF viewers.
- **Same-font self-boosting**: Every clue in a single newspaper puzzle shares the same typeface. High-confidence CNN predictions (`>= 0.88`) form per-digit L2-normalized templates for *that specific screenshot*, boosting ambiguous cells via cosine similarity.
- **Sudoku rules as an error-correcting code**: If top-1 OCR predictions yield a duplicate or an unsolvable board, the MRV bitmask solver (`disambiguate_ocr_board`) searches minimum log-probability 1-, 2-, and 3-cell substitutions to restore a uniquely solvable puzzle and logs every repair in the inspector.
- **Interactive OCR Inspector**: Drag the 4 corner handles on the original screenshot to re-scan if needed, inspect top-4 CNN + prototype candidate probabilities per cell, and override any digit in one click.

---

## Features

- **Zero-Friction Screenshot Import**:
  - Global **Drag & Drop** anywhere in the window
  - Native **Clipboard Paste (`Ctrl+V`)** (backed by GTK3 / Wayland `wl-paste` / X11 `xclip` + browser clipboard fallback, plus **Paste (Ctrl+V)** button)
  - **File Picker** for PNG, JPEG, WebP, BMP, etc.
- **Instant Autosave & Local Archive**:
  - Changes to digits, pencil marks, clues, and metadata autosave immediately (~250–400ms debounce)
  - Saved locally in `puzzles.json` inside your OS app data folder (on Linux: `~/.local/share/com.newsprint.sudoku/puzzles.json`), with an in-app **Open Folder** button in the sidebar footer
- **Date, Time & Edition Archive**:
  - Auto-parses dates and times from screenshot filenames (e.g. `Screenshot 2026-12-18 at 13.20.44.png`, `NYT_20261105_07-45.jpg`)
  - Editable **Date (`YYYY-MM-DD`)**, **Time (`HH:MM`)** with quick presets (`Now`, `Morning 07:00`, `Evening 18:00`), **Title**, **Newspaper / PDF Source**, and **Edition Notes**
  - Searchable, date-filterable, sortable archive sidebar with rectified grid thumbnails and progress tracking
- **Playable Sudoku Desk**:
  - Bold newspaper clues vs. player entries, conflict highlighting, same-digit & peer highlighting
  - **Pencil Marks** (`N` or `Shift+1..9`), **Auto Candidates**, **Undo / Redo** (`Ctrl+Z` / `Ctrl+Y`), and play timer
  - **Smart Logical Hints** (Naked Singles, Hidden Singles, and solver fallback with plain-English explanations)
  - **Uniqueness Check**, **Reveal Solution**, and **Edit Fixed Clues** mode

---

## Project Structure

```text
sudokuproj/
├── src/                        # Frontend (HTML / CSS / ES6, served by Tauri withGlobalTauri)
│   ├── index.html              # App layout, Play Desk, OCR Inspector modal
│   ├── styles.css              # Editorial newsprint theme
│   └── app.js                  # Board, drag/drop/paste, corner canvas, archive UI
├── src-tauri/                  # Rust + Tauri v2 backend
│   ├── Cargo.toml              # tauri 2, image 0.25, serde, chrono, base64
│   ├── tauri.conf.json         # Window, CSP, bundle config
│   ├── capabilities/           # Tauri v2 default window permissions
│   ├── icons/                  # Desktop app icons
│   ├── tests/fixtures/         # 5 synthetic newspaper test screenshots (serif, skewed, shaded, borderless, dark)
│   └── src/
│       ├── lib.rs              # Tauri commands (ocr_screenshot, verify_board, solve_board, get_hint, CRUD)
│       ├── main.rs             # Binary entrypoint
│       ├── ocr.rs              # Thresholding, quad/projection grid finder, homography warp, CNN + prototype OCR
│       ├── solver.rs           # MRV bitmask Sudoku solver, logical hints, CSP belief disambiguator
│       ├── library.rs          # Atomic JSON persistence in app data directory
│       └── digit_cnn.bin       # Trained 2-layer ConvNet weights (226,596 bytes, little-endian f32)
└── scripts/
    └── train_digit_cnn.py      # Pure-NumPy multi-font CNN trainer (241 system fonts, 82/18 unseen-font split)
```

---

## Keyboard Shortcuts

| Context | Key | Action |
|---|---|---|
| Anywhere | `Ctrl+V` | Paste screenshot from clipboard & run OCR |
| Play Board | `Arrow keys` / `WASD` | Move cell selection |
| Play Board | `1`–`9` | Enter digit (or toggle pencil mark if Pencil Mode active) |
| Play Board | `Shift+1`–`9` | Toggle pencil mark directly |
| Play Board | `N` | Toggle Pencil Marks mode |
| Play Board | `0` / `Backspace` / `Delete` | Clear cell |
| Play Board | `Ctrl+Z` / `Ctrl+Y` | Undo / Redo |

---

## Getting Started

### Prerequisites

- **Rust** (`cargo`, `rustc`) and **Tauri CLI v2** (`cargo install tauri-cli --version ^2`)
- **Linux system libraries** (Tauri v2): `webkit2gtk-4.1`, `gtk+-3.0`, `libsoup-3.0`, `javascriptcoregtk-4.1`

### Run in Development

```bash
cd src-tauri
cargo tauri dev
```

### Build Release Binary / Bundle

```bash
cd src-tauri
cargo tauri build
```

### Run Unit & Newspaper OCR Tests

Tests run completely offline against the 5 bundled newspaper fixtures in `src-tauri/tests/fixtures/` (newspaper serif with article text, 3.2° skewed+noisy scan, shaded 3×3 boxes, borderless shaded grid, and dark-mode screenshot):

```bash
cd src-tauri
cargo test
```

### Retraining the Digit CNN (Optional)

The embedded `src-tauri/src/digit_cnn.bin` model was trained on 18,000 synthetic printed digits across 197 fonts and validated on 44 unseen fonts (**99.81%** unseen-font accuracy). To retrain with Python (`numpy`, `pillow`, `scipy`):

```bash
python3 scripts/train_digit_cnn.py
```

### Automated Cross-Platform Releases

Pushing a commit to `main` or `master` whose commit message contains `[RELEASE]` (or `[RELEASE v1.0.0]`) triggers [.github/workflows/release.yml](.github/workflows/release.yml), which runs `cargo test`, builds **Windows (`.exe` / `.msi`)**, **Linux (`.AppImage` / `.deb` / `.rpm` / binary)**, and **macOS Universal (`.dmg` / `.app.tar.gz` / binary)**, and publishes a GitHub Release automatically.

### Screenshots
<img width="1920" height="1080" alt="Screenshot_20261218_134609" src="https://github.com/user-attachments/assets/a95211b5-84fb-4222-92c9-00bbeed41622" />

<img width="1920" height="1080" alt="Screenshot_20261218_134711" src="https://github.com/user-attachments/assets/5e144c92-09a8-422d-b8eb-7ad027d0000e" />


