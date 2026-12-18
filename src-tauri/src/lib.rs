mod library;
mod ocr;
mod solver;

use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use chrono::Local;
use library::{NewPuzzleInput, SavedPuzzle};
use ocr::OcrResult;
use serde::{Deserialize, Serialize};
use solver::HintResult;
use tauri::AppHandle;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoardCheck {
    pub conflicts: Vec<usize>,
    pub solution_count: usize,
    pub is_valid: bool,
    pub clue_count: usize,
}

fn to_board_arr(v: &[u8]) -> Result<[u8; 81], String> {
    if v.len() != 81 {
        return Err(format!("Expected 81 cells, got {}", v.len()));
    }
    let mut arr = [0u8; 81];
    arr.copy_from_slice(v);
    Ok(arr)
}

#[tauri::command]
fn ocr_screenshot(
    image_b64: String,
    manual_corners: Option<[[f32; 2]; 4]>,
    filename: Option<String>,
) -> Result<OcrResult, String> {
    // Accept either raw base64 or data URL ("data:image/...;base64,...")
    let payload = match image_b64.split_once(",") {
        Some((_, rhs)) => rhs,
        None => image_b64.as_str(),
    };
    let bytes = B64
        .decode(payload.trim())
        .map_err(|e| format!("Invalid base64 image payload: {e}"))?;
    ocr::recognize_sudoku_bytes(&bytes, manual_corners, filename.as_deref())
}

#[tauri::command]
fn verify_board(board: Vec<u8>) -> Result<BoardCheck, String> {
    let arr = to_board_arr(&board)?;
    let conflicts = solver::find_conflicts(&arr);
    let solution_count = if conflicts.is_empty() {
        solver::count_solutions(&arr, 2)
    } else {
        0
    };
    let clue_count = arr.iter().filter(|&&x| x != 0).count();
    Ok(BoardCheck {
        is_valid: conflicts.is_empty() && solution_count >= 1,
        conflicts,
        solution_count,
        clue_count,
    })
}

#[tauri::command]
fn solve_board(board: Vec<u8>) -> Result<Vec<u8>, String> {
    let arr = to_board_arr(&board)?;
    let solved = solver::solve(&arr).ok_or_else(|| "Puzzle has no valid solution".to_string())?;
    Ok(solved.to_vec())
}

#[tauri::command]
fn get_hint(current: Vec<u8>) -> Result<Option<HintResult>, String> {
    let arr = to_board_arr(&current)?;
    Ok(solver::get_hint(&arr))
}

#[tauri::command]
fn list_puzzles(app: AppHandle) -> Result<Vec<SavedPuzzle>, String> {
    library::load_all(&app)
}

#[tauri::command]
fn save_puzzle(app: AppHandle, puzzle: NewPuzzleInput) -> Result<SavedPuzzle, String> {
    library::save_puzzle(&app, puzzle)
}

#[tauri::command]
fn delete_puzzle(app: AppHandle, id: String) -> Result<(), String> {
    library::delete_puzzle(&app, &id)
}

#[tauri::command]
fn get_current_datetime() -> (String, String) {
    let now = Local::now();
    (
        now.format("%Y-%m-%d").to_string(),
        now.format("%H:%M").to_string(),
    )
}

#[tauri::command]
fn get_save_location(app: AppHandle) -> Result<String, String> {
    library::get_store_path_string(&app)
}

#[tauri::command]
fn open_save_folder(app: AppHandle) -> Result<String, String> {
    let file_path = library::get_store_path_string(&app)?;
    let dir = std::path::Path::new(&file_path)
        .parent()
        .ok_or_else(|| "Invalid save directory".to_string())?;
    #[cfg(target_os = "linux")]
    let _ = std::process::Command::new("xdg-open").arg(dir).spawn();
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(dir).spawn();
    #[cfg(target_os = "windows")]
    let _ = std::process::Command::new("explorer").arg(dir).spawn();
    Ok(file_path)
}

#[tauri::command]
fn read_clipboard_image(app: AppHandle) -> Result<String, String> {
    #[cfg(target_os = "linux")]
    {
        use std::sync::mpsc;
        let (tx, rx) = mpsc::channel::<Result<Vec<u8>, String>>();
        let app_res = app.run_on_main_thread(move || {
            let cb = gtk::Clipboard::get(&gtk::gdk::SELECTION_CLIPBOARD);
            if let Some(pix) = cb.wait_for_image() {
                match pix.save_to_bufferv("png", &[]) {
                    Ok(bytes) => {
                        let _ = tx.send(Ok(bytes));
                        return;
                    }
                    Err(e) => {
                        let _ = tx.send(Err(format!("Clipboard image encode failed: {e}")));
                        return;
                    }
                }
            }
            for uri in cb.wait_for_uris() {
                let s = uri.as_str();
                if let Some(path) = s.strip_prefix("file://") {
                    let decoded = path.replace("%20", " ");
                    if let Ok(bytes) = std::fs::read(&decoded) {
                        if image::guess_format(&bytes).is_ok() {
                            let _ = tx.send(Ok(bytes));
                            return;
                        }
                    }
                }
            }
            let _ = tx.send(Err("No image in GTK clipboard".into()));
        });

        if app_res.is_ok() {
            if let Ok(Ok(bytes)) = rx.recv_timeout(std::time::Duration::from_millis(1200)) {
                return Ok(format!("data:image/png;base64,{}", B64.encode(bytes)));
            }
        }

        // Wayland wl-paste fallback
        for mime in ["image/png", "image/jpeg", "image/webp", "image/bmp"] {
            if let Ok(out) = std::process::Command::new("wl-paste")
                .args(["--no-newline", "--type", mime])
                .output()
            {
                if out.status.success() && !out.stdout.is_empty() {
                    return Ok(format!("data:{mime};base64,{}", B64.encode(out.stdout)));
                }
            }
        }
        // X11 xclip fallback
        if let Ok(out) = std::process::Command::new("xclip")
            .args(["-selection", "clipboard", "-t", "image/png", "-o"])
            .output()
        {
            if out.status.success() && !out.stdout.is_empty() {
                return Ok(format!("data:image/png;base64,{}", B64.encode(out.stdout)));
            }
        }
        return Err("No image found on clipboard. Copy or screenshot an image first.".into());
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = app;
        Err("Use browser paste or file picker on this OS.".into())
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            ocr_screenshot,
            verify_board,
            solve_board,
            get_hint,
            list_puzzles,
            save_puzzle,
            delete_puzzle,
            get_current_datetime,
            get_save_location,
            open_save_folder,
            read_clipboard_image
        ])
        .run(tauri::generate_context!())
        .expect("error while running Newsprint Sudoku");
}
