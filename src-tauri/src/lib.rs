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
            get_current_datetime
        ])
        .run(tauri::generate_context!())
        .expect("error while running Newsprint Sudoku");
}
