use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrCorrection {
    pub index: usize,
    pub from_digit: u8,
    pub to_digit: u8,
    pub confidence_from: f32,
    pub confidence_to: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HintResult {
    pub index: usize,
    pub digit: u8,
    pub reason: String,
}

#[inline]
pub fn box_of(r: usize, c: usize) -> usize {
    (r / 3) * 3 + (c / 3)
}

/// Returns indices of cells that violate row/col/box uniqueness.
pub fn find_conflicts(board: &[u8; 81]) -> Vec<usize> {
    let mut bad = [false; 81];
    // Rows
    for r in 0..9 {
        let mut seen = [usize::MAX; 10];
        for c in 0..9 {
            let idx = r * 9 + c;
            let v = board[idx] as usize;
            if v >= 1 && v <= 9 {
                if seen[v] != usize::MAX {
                    bad[idx] = true;
                    bad[seen[v]] = true;
                } else {
                    seen[v] = idx;
                }
            }
        }
    }
    // Cols
    for c in 0..9 {
        let mut seen = [usize::MAX; 10];
        for r in 0..9 {
            let idx = r * 9 + c;
            let v = board[idx] as usize;
            if v >= 1 && v <= 9 {
                if seen[v] != usize::MAX {
                    bad[idx] = true;
                    bad[seen[v]] = true;
                } else {
                    seen[v] = idx;
                }
            }
        }
    }
    // Boxes
    for b in 0..9 {
        let br = (b / 3) * 3;
        let bc = (b % 3) * 3;
        let mut seen = [usize::MAX; 10];
        for dr in 0..3 {
            for dc in 0..3 {
                let idx = (br + dr) * 9 + (bc + dc);
                let v = board[idx] as usize;
                if v >= 1 && v <= 9 {
                    if seen[v] != usize::MAX {
                        bad[idx] = true;
                        bad[seen[v]] = true;
                    } else {
                        seen[v] = idx;
                    }
                }
            }
        }
    }
    (0..81).filter(|&i| bad[i]).collect()
}

pub fn has_conflicts(board: &[u8; 81]) -> bool {
    let mut rows = [0u16; 9];
    let mut cols = [0u16; 9];
    let mut boxes = [0u16; 9];
    for idx in 0..81 {
        let v = board[idx];
        if v == 0 {
            continue;
        }
        if v > 9 {
            return true;
        }
        let bit = 1u16 << (v - 1);
        let r = idx / 9;
        let c = idx % 9;
        let b = box_of(r, c);
        if (rows[r] & bit) != 0 || (cols[c] & bit) != 0 || (boxes[b] & bit) != 0 {
            return true;
        }
        rows[r] |= bit;
        cols[c] |= bit;
        boxes[b] |= bit;
    }
    false
}

struct FastSolver {
    board: [u8; 81],
    rows: [u16; 9],
    cols: [u16; 9],
    boxes: [u16; 9],
    solutions: usize,
    limit: usize,
    first_solution: Option<[u8; 81]>,
}

impl FastSolver {
    fn from_board(board: &[u8; 81], limit: usize) -> Option<Self> {
        let mut rows = [0u16; 9];
        let mut cols = [0u16; 9];
        let mut boxes = [0u16; 9];
        for idx in 0..81 {
            let v = board[idx];
            if v == 0 {
                continue;
            }
            if v > 9 {
                return None;
            }
            let bit = 1u16 << (v - 1);
            let r = idx / 9;
            let c = idx % 9;
            let b = box_of(r, c);
            if (rows[r] & bit) != 0 || (cols[c] & bit) != 0 || (boxes[b] & bit) != 0 {
                return None;
            }
            rows[r] |= bit;
            cols[c] |= bit;
            boxes[b] |= bit;
        }
        Some(Self {
            board: *board,
            rows,
            cols,
            boxes,
            solutions: 0,
            limit,
            first_solution: None,
        })
    }

    fn search(&mut self) {
        if self.solutions >= self.limit {
            return;
        }
        // MRV: pick empty cell with fewest valid candidates
        let mut best_idx = usize::MAX;
        let mut best_mask = 0u16;
        let mut best_count = 10u32;

        for idx in 0..81 {
            if self.board[idx] != 0 {
                continue;
            }
            let r = idx / 9;
            let c = idx % 9;
            let b = box_of(r, c);
            let used = self.rows[r] | self.cols[c] | self.boxes[b];
            let cand = (!used) & 0x1FF;
            let cnt = cand.count_ones();
            if cnt == 0 {
                return;
            }
            if cnt < best_count {
                best_count = cnt;
                best_idx = idx;
                best_mask = cand;
                if cnt == 1 {
                    break;
                }
            }
        }

        if best_idx == usize::MAX {
            self.solutions += 1;
            if self.first_solution.is_none() {
                self.first_solution = Some(self.board);
            }
            return;
        }

        let r = best_idx / 9;
        let c = best_idx % 9;
        let b = box_of(r, c);
        let mut mask = best_mask;
        while mask != 0 {
            let bit = mask & mask.wrapping_neg();
            mask ^= bit;
            let digit = (bit.trailing_zeros() as u8) + 1;

            self.board[best_idx] = digit;
            self.rows[r] |= bit;
            self.cols[c] |= bit;
            self.boxes[b] |= bit;

            self.search();

            self.rows[r] &= !bit;
            self.cols[c] &= !bit;
            self.boxes[b] &= !bit;
            self.board[best_idx] = 0;

            if self.solutions >= self.limit {
                return;
            }
        }
    }
}

pub fn solve(board: &[u8; 81]) -> Option<[u8; 81]> {
    let mut s = FastSolver::from_board(board, 1)?;
    s.search();
    s.first_solution
}

pub fn count_solutions(board: &[u8; 81], limit: usize) -> usize {
    let Some(mut s) = FastSolver::from_board(board, limit) else {
        return 0;
    };
    s.search();
    s.solutions
}

/// Computes a human-friendly next hint (Naked Single -> Hidden Single -> Solver fallback).
pub fn get_hint(current: &[u8; 81]) -> Option<HintResult> {
    if has_conflicts(current) {
        return None;
    }
    let solved = solve(current)?;

    // Build candidate masks for each empty cell
    let mut cands = [0u16; 81];
    let mut rows = [0u16; 9];
    let mut cols = [0u16; 9];
    let mut boxes = [0u16; 9];
    for idx in 0..81 {
        let v = current[idx];
        if v >= 1 && v <= 9 {
            let bit = 1u16 << (v - 1);
            let r = idx / 9;
            let c = idx % 9;
            rows[r] |= bit;
            cols[c] |= bit;
            boxes[box_of(r, c)] |= bit;
        }
    }
    for idx in 0..81 {
        if current[idx] == 0 {
            let r = idx / 9;
            let c = idx % 9;
            let used = rows[r] | cols[c] | boxes[box_of(r, c)];
            cands[idx] = (!used) & 0x1FF;
            if cands[idx].count_ones() == 1 {
                let d = (cands[idx].trailing_zeros() as u8) + 1;
                return Some(HintResult {
                    index: idx,
                    digit: d,
                    reason: format!(
                        "Naked single at R{}C{}: {} is the only legal digit",
                        r + 1,
                        c + 1,
                        d
                    ),
                });
            }
        }
    }

    // Hidden singles in rows, cols, boxes
    for d in 1u8..=9 {
        let bit = 1u16 << (d - 1);
        for r in 0..9 {
            let mut places = Vec::new();
            for c in 0..9 {
                let idx = r * 9 + c;
                if current[idx] == 0 && (cands[idx] & bit) != 0 {
                    places.push(idx);
                }
            }
            if places.len() == 1 {
                let idx = places[0];
                return Some(HintResult {
                    index: idx,
                    digit: d,
                    reason: format!(
                        "Hidden single in Row {}: {} only fits at R{}C{}",
                        r + 1,
                        d,
                        r + 1,
                        (idx % 9) + 1
                    ),
                });
            }
        }
        for c in 0..9 {
            let mut places = Vec::new();
            for r in 0..9 {
                let idx = r * 9 + c;
                if current[idx] == 0 && (cands[idx] & bit) != 0 {
                    places.push(idx);
                }
            }
            if places.len() == 1 {
                let idx = places[0];
                return Some(HintResult {
                    index: idx,
                    digit: d,
                    reason: format!(
                        "Hidden single in Column {}: {} only fits at R{}C{}",
                        c + 1,
                        d,
                        (idx / 9) + 1,
                        c + 1
                    ),
                });
            }
        }
        for b in 0..9 {
            let br = (b / 3) * 3;
            let bc = (b % 3) * 3;
            let mut places = Vec::new();
            for dr in 0..3 {
                for dc in 0..3 {
                    let idx = (br + dr) * 9 + (bc + dc);
                    if current[idx] == 0 && (cands[idx] & bit) != 0 {
                        places.push(idx);
                    }
                }
            }
            if places.len() == 1 {
                let idx = places[0];
                return Some(HintResult {
                    index: idx,
                    digit: d,
                    reason: format!(
                        "Hidden single in Box {}: {} only fits at R{}C{}",
                        b + 1,
                        d,
                        (idx / 9) + 1,
                        (idx % 9) + 1
                    ),
                });
            }
        }
    }

    // Fallback: pick cell with fewest candidates from solved grid
    let mut best_idx = 0;
    let mut best_cnt = 10u32;
    for idx in 0..81 {
        if current[idx] == 0 {
            let cnt = cands[idx].count_ones();
            if cnt < best_cnt {
                best_cnt = cnt;
                best_idx = idx;
            }
        }
    }
    Some(HintResult {
        index: best_idx,
        digit: solved[best_idx],
        reason: format!(
            "Deduction step at R{}C{}: value is {}",
            (best_idx / 9) + 1,
            (best_idx % 9) + 1,
            solved[best_idx]
        ),
    })
}

/// Clever belief-guided OCR error correction using Sudoku solvability!
/// Takes per-cell empty flag and 9-class probabilities (digits 1..9).
/// If raw argmax board has conflicts or 0 solutions, searches lowest-cost
/// 1-, 2-, and 3-cell probability substitutions to find a uniquely solvable board.
pub fn disambiguate_ocr_board(
    is_filled: &[bool; 81],
    probs: &[[f32; 9]; 81],
) -> ([u8; 81], Vec<OcrCorrection>, usize) {
    let mut raw = [0u8; 81];
    let mut top1_p = [0.0f32; 81];

    for i in 0..81 {
        if !is_filled[i] {
            continue;
        }
        let mut best_d = 0usize;
        let mut best_p = -1.0f32;
        for d in 0..9 {
            if probs[i][d] > best_p {
                best_p = probs[i][d];
                best_d = d;
            }
        }
        raw[i] = (best_d + 1) as u8;
        top1_p[i] = best_p.max(1e-4);
    }

    let raw_cnt = count_solutions(&raw, 2);
    if raw_cnt == 1 {
        return (raw, Vec::new(), 1);
    }
    // If raw has multiple solutions (e.g. a very sparse or incomplete crop) and 0 conflicts,
    // still check if a single low-confidence fix restores uniqueness? No, multiple solutions
    // without conflicts usually just means a puzzle with fewer clues or missing cell; keep raw if cnt >= 1!
    if raw_cnt >= 1 {
        return (raw, Vec::new(), raw_cnt);
    }

    // Raw board is invalid (conflicts or 0 solutions)!
    // Build candidate alternative substitutions sorted by log-likelihood penalty.
    let conflicts = find_conflicts(&raw);
    let mut in_conflict = [false; 81];
    for idx in conflicts {
        in_conflict[idx] = true;
    }

    #[derive(Clone)]
    struct Alt {
        idx: usize,
        digit: u8,
        cost: f32,
        prob: f32,
    }

    let mut alts: Vec<Alt> = Vec::new();
    for i in 0..81 {
        if !is_filled[i] {
            continue;
        }
        let cur = raw[i];
        let p_cur = top1_p[i];
        for d in 0..9 {
            let dig = (d + 1) as u8;
            if dig == cur {
                continue;
            }
            let p_alt = probs[i][d];
            if p_alt < 0.008 && !in_conflict[i] {
                continue;
            }
            let mut cost = (p_cur / p_alt.max(1e-5)).ln();
            // Slightly prioritize cells directly involved in a conflict
            if in_conflict[i] {
                cost *= 0.72;
            }
            alts.push(Alt {
                idx: i,
                digit: dig,
                cost,
                prob: p_alt,
            });
        }
    }
    alts.sort_by(|a, b| a.cost.partial_cmp(&b.cost).unwrap_or(std::cmp::Ordering::Equal));
    if alts.len() > 48 {
        alts.truncate(48);
    }

    let mut best_unique: Option<(f32, [u8; 81], Vec<OcrCorrection>)> = None;
    let mut best_any: Option<(f32, [u8; 81], Vec<OcrCorrection>, usize)> = None;

    let make_corr = |a: &Alt| OcrCorrection {
        index: a.idx,
        from_digit: raw[a.idx],
        to_digit: a.digit,
        confidence_from: top1_p[a.idx],
        confidence_to: a.prob,
    };

    // 1-cell changes
    for a in &alts {
        let mut cand = raw;
        cand[a.idx] = a.digit;
        if has_conflicts(&cand) {
            continue;
        }
        let cnt = count_solutions(&cand, 2);
        if cnt == 1 {
            return (cand, vec![make_corr(a)], 1);
        } else if cnt >= 1 && best_any.is_none() {
            best_any = Some((a.cost, cand, vec![make_corr(a)], cnt));
        }
    }

    // 2-cell changes (top 28 alternatives -> <= 378 pairs)
    let lim2 = alts.len().min(28);
    for i in 0..lim2 {
        for j in (i + 1)..lim2 {
            if alts[i].idx == alts[j].idx {
                continue;
            }
            let cost = alts[i].cost + alts[j].cost;
            if let Some((bc, _, _)) = &best_unique {
                if cost >= *bc {
                    continue;
                }
            }
            let mut cand = raw;
            cand[alts[i].idx] = alts[i].digit;
            cand[alts[j].idx] = alts[j].digit;
            if has_conflicts(&cand) {
                continue;
            }
            let cnt = count_solutions(&cand, 2);
            if cnt == 1 {
                best_unique = Some((cost, cand, vec![make_corr(&alts[i]), make_corr(&alts[j])]));
            } else if cnt >= 1 {
                if best_any.as_ref().map_or(true, |(bc, _, _, _)| cost < *bc) {
                    best_any = Some((cost, cand, vec![make_corr(&alts[i]), make_corr(&alts[j])], cnt));
                }
            }
        }
    }

    if let Some((_, b, corrs)) = best_unique {
        return (b, corrs, 1);
    }

    // 3-cell changes (top 14 alternatives -> <= 364 triples)
    let lim3 = alts.len().min(14);
    for i in 0..lim3 {
        for j in (i + 1)..lim3 {
            if alts[i].idx == alts[j].idx {
                continue;
            }
            for k in (j + 1)..lim3 {
                if alts[k].idx == alts[i].idx || alts[k].idx == alts[j].idx {
                    continue;
                }
                let cost = alts[i].cost + alts[j].cost + alts[k].cost;
                if let Some((bc, _, _)) = &best_unique {
                    if cost >= *bc {
                        continue;
                    }
                }
                let mut cand = raw;
                cand[alts[i].idx] = alts[i].digit;
                cand[alts[j].idx] = alts[j].digit;
                cand[alts[k].idx] = alts[k].digit;
                if has_conflicts(&cand) {
                    continue;
                }
                let cnt = count_solutions(&cand, 2);
                if cnt == 1 {
                    best_unique = Some((
                        cost,
                        cand,
                        vec![make_corr(&alts[i]), make_corr(&alts[j]), make_corr(&alts[k])],
                    ));
                } else if cnt >= 1 && best_any.as_ref().map_or(true, |(bc, _, _, _)| cost < *bc) {
                    best_any = Some((
                        cost,
                        cand,
                        vec![make_corr(&alts[i]), make_corr(&alts[j]), make_corr(&alts[k])],
                        cnt,
                    ));
                }
            }
        }
    }

    if let Some((_, b, corrs)) = best_unique {
        return (b, corrs, 1);
    }
    if let Some((_, b, corrs, cnt)) = best_any {
        return (b, corrs, cnt);
    }

    (raw, Vec::new(), 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_classic_puzzle_and_counts_unique() {
        let puzzle: [u8; 81] = [
            5,3,0, 0,7,0, 0,0,0,
            6,0,0, 1,9,5, 0,0,0,
            0,9,8, 0,0,0, 0,6,0,
            8,0,0, 0,6,0, 0,0,3,
            4,0,0, 8,0,3, 0,0,1,
            7,0,0, 0,2,0, 0,0,6,
            0,6,0, 0,0,0, 2,8,0,
            0,0,0, 4,1,9, 0,0,5,
            0,0,0, 0,8,0, 0,7,9,
        ];
        assert_eq!(count_solutions(&puzzle, 2), 1);
        let sol = solve(&puzzle).expect("should solve");
        assert!(find_conflicts(&sol).is_empty());
        assert!(sol.iter().all(|&v| (1..=9).contains(&v)));
    }

    #[test]
    fn disambiguates_corrupted_ocr_cell_via_csp() {
        let true_puzzle: [u8; 81] = [
            5,3,0, 0,7,0, 0,0,0,
            6,0,0, 1,9,5, 0,0,0,
            0,9,8, 0,0,0, 0,6,0,
            8,0,0, 0,6,0, 0,0,3,
            4,0,0, 8,0,3, 0,0,1,
            7,0,0, 0,2,0, 0,0,6,
            0,6,0, 0,0,0, 2,8,0,
            0,0,0, 4,1,9, 0,0,5,
            0,0,0, 0,8,0, 0,7,9,
        ];
        let mut is_filled = [false; 81];
        let mut probs = [[0.001f32; 9]; 81];
        for i in 0..81 {
            if true_puzzle[i] != 0 {
                is_filled[i] = true;
                probs[i][(true_puzzle[i] - 1) as usize] = 0.98;
            }
        }
        // Corrupt cell 0 (true 5 -> OCR thinks 6 with 0.55 vs 5 with 0.40) and cell 26 (true 3 -> OCR thinks 8 with 0.52 vs 3 with 0.44)
        probs[0] = [0.01; 9];
        probs[0][5] = 0.55; // 6
        probs[0][4] = 0.40; // 5
        probs[35] = [0.01; 9];
        probs[35][7] = 0.52; // 8
        probs[35][2] = 0.44; // 3

        let (repaired, corrs, cnt) = disambiguate_ocr_board(&is_filled, &probs);
        assert_eq!(cnt, 1);
        assert_eq!(repaired, true_puzzle);
        assert_eq!(corrs.len(), 2);
    }
}

