use chrono::Local;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use tauri::{AppHandle, Manager};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedPuzzle {
    pub id: String,
    pub title: String,
    pub source: String,
    pub puzzle_date: String, // YYYY-MM-DD
    pub puzzle_time: String, // HH:MM
    pub captured_at: String,
    pub updated_at: String,
    pub clues: Vec<u8>,
    pub current: Vec<u8>,
    pub pencil_masks: Vec<u16>,
    pub elapsed_seconds: u64,
    pub completed: bool,
    pub memo: String,
    pub thumbnail_b64: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewPuzzleInput {
    pub id: Option<String>,
    pub title: String,
    pub source: String,
    pub puzzle_date: String,
    pub puzzle_time: String,
    pub clues: Vec<u8>,
    pub current: Vec<u8>,
    pub pencil_masks: Vec<u16>,
    pub elapsed_seconds: u64,
    pub completed: bool,
    pub memo: String,
    pub thumbnail_b64: Option<String>,
}

fn store_path(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("Failed to resolve app data dir: {e}"))?;
    fs::create_dir_all(&dir).map_err(|e| format!("Failed to create app data dir: {e}"))?;
    Ok(dir.join("puzzles.json"))
}

pub fn get_store_path_string(app: &AppHandle) -> Result<String, String> {
    Ok(store_path(app)?.to_string_lossy().into_owned())
}

pub fn load_all(app: &AppHandle) -> Result<Vec<SavedPuzzle>, String> {
    let path = store_path(app)?;
    if !path.exists() {
        return Ok(Vec::new());
    }
    let raw = fs::read_to_string(&path).map_err(|e| format!("Failed to read library: {e}"))?;
    let mut items: Vec<SavedPuzzle> =
        serde_json::from_str(&raw).map_err(|e| format!("Failed to parse library: {e}"))?;
    // Sort newest puzzle_date + puzzle_time first
    items.sort_by(|a, b| {
        (b.puzzle_date.as_str(), b.puzzle_time.as_str(), b.updated_at.as_str())
            .cmp(&(a.puzzle_date.as_str(), a.puzzle_time.as_str(), a.updated_at.as_str()))
    });
    Ok(items)
}

fn write_all(app: &AppHandle, items: &[SavedPuzzle]) -> Result<(), String> {
    let path = store_path(app)?;
    let tmp = path.with_extension("json.tmp");
    let json =
        serde_json::to_string_pretty(items).map_err(|e| format!("Serialize error: {e}"))?;
    fs::write(&tmp, json).map_err(|e| format!("Write error: {e}"))?;
    fs::rename(&tmp, &path).map_err(|e| format!("Rename error: {e}"))?;
    Ok(())
}

pub fn save_puzzle(app: &AppHandle, input: NewPuzzleInput) -> Result<SavedPuzzle, String> {
    if input.clues.len() != 81 || input.current.len() != 81 || input.pencil_masks.len() != 81 {
        return Err("Invalid board dimensions (expected 81 cells)".into());
    }
    let mut items = load_all(app)?;
    let now = Local::now().to_rfc3339();

    if let Some(existing_id) = input.id.as_ref().filter(|s| !s.is_empty()) {
        if let Some(pos) = items.iter().position(|p| &p.id == existing_id) {
            let mut updated = items[pos].clone();
            updated.title = input.title;
            updated.source = input.source;
            updated.puzzle_date = input.puzzle_date;
            updated.puzzle_time = input.puzzle_time;
            updated.updated_at = now;
            updated.clues = input.clues;
            updated.current = input.current;
            updated.pencil_masks = input.pencil_masks;
            updated.elapsed_seconds = input.elapsed_seconds;
            updated.completed = input.completed;
            updated.memo = input.memo;
            if input.thumbnail_b64.is_some() {
                updated.thumbnail_b64 = input.thumbnail_b64;
            }
            items[pos] = updated.clone();
            write_all(app, &items)?;
            return Ok(updated);
        }
    }

    let id = format!(
        "sud-{}-{}",
        Local::now().timestamp_millis(),
        items.len() + 1
    );
    let created = SavedPuzzle {
        id,
        title: if input.title.trim().is_empty() {
            "Newspaper Sudoku".into()
        } else {
            input.title
        },
        source: input.source,
        puzzle_date: input.puzzle_date,
        puzzle_time: input.puzzle_time,
        captured_at: now.clone(),
        updated_at: now,
        clues: input.clues,
        current: input.current,
        pencil_masks: input.pencil_masks,
        elapsed_seconds: input.elapsed_seconds,
        completed: input.completed,
        memo: input.memo,
        thumbnail_b64: input.thumbnail_b64,
    };
    items.insert(0, created.clone());
    write_all(app, &items)?;
    Ok(created)
}

pub fn delete_puzzle(app: &AppHandle, id: &str) -> Result<(), String> {
    let mut items = load_all(app)?;
    items.retain(|p| p.id != id);
    write_all(app, &items)?;
    Ok(())
}
