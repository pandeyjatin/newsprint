use crate::solver::{self, OcrCorrection};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use image::{imageops::FilterType, DynamicImage, GenericImageView, GrayImage, Luma};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const WARP_SIZE: usize = 648; // 9 * 72 px per cell
const CELL_SIZE: usize = 72;

static CNN_BYTES: &[u8] = include_bytes!("digit_cnn.bin");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CellOcr {
    pub index: usize,
    pub digit: u8,          // 0 = empty, 1..=9 = digit
    pub raw_digit: u8,      // before CSP disambiguation
    pub confidence: f32,    // 0..1
    pub probs: Vec<f32>,    // length 9 for digits 1..=9
    pub auto_corrected: bool,
    pub prototype_boosted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrResult {
    pub board: Vec<u8>, // 81 entries
    pub cells: Vec<CellOcr>,
    pub corners: [[f32; 2]; 4], // normalized [TL, TR, BR, BL]
    pub grid_method: String,
    pub grid_confidence: f32,
    pub solution_count: usize,
    pub corrections: Vec<OcrCorrection>,
    pub rectified_preview_b64: String,
    pub suggested_date: Option<String>,
    pub suggested_time: Option<String>,
    pub clue_count: usize,
    pub dark_mode_inverted: bool,
}

struct DigitCnn {
    w1: Vec<f32>, // 16 * 9
    b1: Vec<f32>, // 16
    w2: Vec<f32>, // 32 * 144
    b2: Vec<f32>, // 32
    w3: Vec<f32>, // 800 * 64
    b3: Vec<f32>, // 64
    w4: Vec<f32>, // 64 * 9
    b4: Vec<f32>, // 9
}

impl DigitCnn {
    fn load() -> Self {
        let mut offset = 0usize;
        let mut read_vec = |len: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                let b = [
                    CNN_BYTES[offset],
                    CNN_BYTES[offset + 1],
                    CNN_BYTES[offset + 2],
                    CNN_BYTES[offset + 3],
                ];
                offset += 4;
                out.push(f32::from_le_bytes(b));
            }
            out
        };
        let w1 = read_vec(16 * 9);
        let b1 = read_vec(16);
        let w2 = read_vec(32 * 144);
        let b2 = read_vec(32);
        let w3 = read_vec(800 * 64);
        let b3 = read_vec(64);
        let w4 = read_vec(64 * 9);
        let b4 = read_vec(9);
        Self {
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
            w4,
            b4,
        }
    }

    fn predict(&self, input_28x28: &[f32; 784]) -> [f32; 9] {
        // Conv1: 1x28x28 -> 16x26x26 + ReLU
        let mut c1 = [0.0f32; 16 * 26 * 26];
        for f in 0..16 {
            let wf = &self.w1[f * 9..(f + 1) * 9];
            let bf = self.b1[f];
            for y in 0..26 {
                for x in 0..26 {
                    let mut acc = bf;
                    for ky in 0..3 {
                        let row = (y + ky) * 28 + x;
                        for kx in 0..3 {
                            acc += input_28x28[row + kx] * wf[ky * 3 + kx];
                        }
                    }
                    c1[f * 676 + y * 26 + x] = acc.max(0.0);
                }
            }
        }

        // MaxPool 2x2: 16x26x26 -> 16x13x13
        let mut p1 = [0.0f32; 16 * 13 * 13];
        for f in 0..16 {
            let src = &c1[f * 676..(f + 1) * 676];
            let dst = &mut p1[f * 169..(f + 1) * 169];
            for y in 0..13 {
                for x in 0..13 {
                    let y2 = y * 2;
                    let x2 = x * 2;
                    let m = src[y2 * 26 + x2]
                        .max(src[y2 * 26 + x2 + 1])
                        .max(src[(y2 + 1) * 26 + x2])
                        .max(src[(y2 + 1) * 26 + x2 + 1]);
                    dst[y * 13 + x] = m;
                }
            }
        }

        // Conv2: 16x13x13 -> 32x11x11 + ReLU
        let mut c2 = [0.0f32; 32 * 11 * 11];
        for f in 0..32 {
            let wf = &self.w2[f * 144..(f + 1) * 144];
            let bf = self.b2[f];
            for y in 0..11 {
                for x in 0..11 {
                    let mut acc = bf;
                    for c in 0..16 {
                        let p1c = &p1[c * 169..(c + 1) * 169];
                        let wfc = &wf[c * 9..(c + 1) * 9];
                        for ky in 0..3 {
                            let row = (y + ky) * 13 + x;
                            for kx in 0..3 {
                                acc += p1c[row + kx] * wfc[ky * 3 + kx];
                            }
                        }
                    }
                    c2[f * 121 + y * 11 + x] = acc.max(0.0);
                }
            }
        }

        // MaxPool 2x2 (floor 11 -> 5): 32x11x11 -> 32x5x5 = 800
        let mut flat = [0.0f32; 800];
        for f in 0..32 {
            let src = &c2[f * 121..(f + 1) * 121];
            let dst = &mut flat[f * 25..(f + 1) * 25];
            for y in 0..5 {
                for x in 0..5 {
                    let y2 = y * 2;
                    let x2 = x * 2;
                    let m = src[y2 * 11 + x2]
                        .max(src[y2 * 11 + x2 + 1])
                        .max(src[(y2 + 1) * 11 + x2])
                        .max(src[(y2 + 1) * 11 + x2 + 1]);
                    dst[y * 5 + x] = m;
                }
            }
        }

        // Dense1: 800 -> 64 + ReLU
        let mut h1 = [0.0f32; 64];
        for j in 0..64 {
            let mut acc = self.b3[j];
            for i in 0..800 {
                acc += flat[i] * self.w3[i * 64 + j];
            }
            h1[j] = acc.max(0.0);
        }

        // Dense2: 64 -> 9 + Softmax
        let mut logits = [0.0f32; 9];
        let mut max_l = f32::NEG_INFINITY;
        for d in 0..9 {
            let mut acc = self.b4[d];
            for j in 0..64 {
                acc += h1[j] * self.w4[j * 9 + d];
            }
            logits[d] = acc;
            if acc > max_l {
                max_l = acc;
            }
        }

        let mut probs = [0.0f32; 9];
        let mut sum_e = 0.0f32;
        for d in 0..9 {
            let e = (logits[d] - max_l).exp();
            probs[d] = e;
            sum_e += e;
        }
        for d in 0..9 {
            probs[d] /= sum_e.max(1e-8);
        }
        probs
    }
}

fn prepare_grayscale(img: &DynamicImage) -> (Vec<f32>, usize, usize, bool) {
    let (orig_w, orig_h) = img.dimensions();
    let max_dim = orig_w.max(orig_h);
    let resized = if max_dim > 1600 {
        let scale = 1600.0 / max_dim as f32;
        let nw = ((orig_w as f32 * scale).round() as u32).max(1);
        let nh = ((orig_h as f32 * scale).round() as u32).max(1);
        img.resize_exact(nw, nh, FilterType::Triangle)
    } else {
        img.clone()
    };

    let gray = resized.to_luma8();
    let w = gray.width() as usize;
    let h = gray.height() as usize;
    let raw = gray.as_raw();

    // Check polarity using 75th percentile brightness
    let mut hist = [0u32; 256];
    for &p in raw {
        hist[p as usize] += 1;
    }
    let target = (raw.len() * 3) / 4;
    let mut cum = 0usize;
    let mut p75 = 255u8;
    for (v, &c) in hist.iter().enumerate() {
        cum += c as usize;
        if cum >= target {
            p75 = v as u8;
            break;
        }
    }
    let dark_mode = p75 < 120;
    let luma: Vec<f32> = raw
        .iter()
        .map(|&v| if dark_mode { 255.0 - v as f32 } else { v as f32 })
        .collect();
    (luma, w, h, dark_mode)
}

fn adaptive_threshold(luma: &[f32], w: usize, h: usize) -> Vec<bool> {
    // 2D integral image of size (h+1) x (w+1)
    let iw = w + 1;
    let mut integ = vec![0.0f64; iw * (h + 1)];
    for y in 0..h {
        let mut row_sum = 0.0f64;
        for x in 0..w {
            row_sum += luma[y * w + x] as f64;
            integ[(y + 1) * iw + (x + 1)] = integ[y * iw + (x + 1)] + row_sum;
        }
    }

    let rad = (w.min(h) / 28).clamp(10, 32);
    let mut bin = vec![false; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(rad);
        let y1 = (y + rad + 1).min(h);
        for x in 0..w {
            let x0 = x.saturating_sub(rad);
            let x1 = (x + rad + 1).min(w);
            let area = ((y1 - y0) * (x1 - x0)) as f64;
            let sum = integ[y1 * iw + x1] - integ[y0 * iw + x1] - integ[y1 * iw + x0]
                + integ[y0 * iw + x0];
            let mean = (sum / area) as f32;
            let v = luma[y * w + x];
            bin[y * w + x] = v < mean * 0.87 - 4.0 || (mean - v) > 22.0;
        }
    }
    bin
}

fn dilate_3x3(bin: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            if !bin[y * w + x] {
                continue;
            }
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    out[yy * w + xx] = true;
                }
            }
        }
    }
    out
}

/// Fit line a*x + b*y + c = 0 (with |a|+|b| normalized) using robust median slope over points.
fn fit_line_horizontal(pts: &[(f32, f32)]) -> (f32, f32) {
    // y = m*x + b
    if pts.len() < 4 {
        let my = pts.iter().map(|p| p.1).sum::<f32>() / (pts.len().max(1) as f32);
        return (0.0, my);
    }
    let mut sorted = pts.to_vec();
    sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    let q = (n / 4).max(1);
    let left = &sorted[..q];
    let right = &sorted[n - q..];
    let median_pt = |sl: &[(f32, f32)]| -> (f32, f32) {
        let mut xs: Vec<f32> = sl.iter().map(|p| p.0).collect();
        let mut ys: Vec<f32> = sl.iter().map(|p| p.1).collect();
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (xs[xs.len() / 2], ys[ys.len() / 2])
    };
    let (x1, y1) = median_pt(left);
    let (x2, y2) = median_pt(right);
    let dx = x2 - x1;
    let m = if dx.abs() > 10.0 {
        ((y2 - y1) / dx).clamp(-0.35, 0.35)
    } else {
        0.0
    };
    let mut bs: Vec<f32> = sorted.iter().map(|&(x, y)| y - m * x).collect();
    bs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (m, bs[bs.len() / 2])
}

fn fit_line_vertical(pts: &[(f32, f32)]) -> (f32, f32) {
    // x = m*y + b
    let swapped: Vec<(f32, f32)> = pts.iter().map(|&(x, y)| (y, x)).collect();
    fit_line_horizontal(&swapped)
}

fn intersect_hv(h_line: (f32, f32), v_line: (f32, f32)) -> [f32; 2] {
    // y = mh*x + bh, x = mv*y + bv => x = mv*(mh*x + bh) + bv => x*(1 - mv*mh) = mv*bh + bv
    let (mh, bh) = h_line;
    let (mv, bv) = v_line;
    let denom = 1.0 - mv * mh;
    if denom.abs() < 1e-4 {
        return [bv, bh];
    }
    let x = (mv * bh + bv) / denom;
    let y = mh * x + bh;
    [x, y]
}

/// Computes 3x3 homography mapping destination (0..WARP_SIZE, 0..WARP_SIZE) -> source quad [TL, TR, BR, BL]
fn compute_homography(dst_sz: f32, quad: &[[f32; 2]; 4]) -> [f64; 9] {
    // Solve 8x8 linear system for H mapping (u, v) -> (x, y)
    let src = [
        [0.0f64, 0.0],
        [dst_sz as f64, 0.0],
        [dst_sz as f64, dst_sz as f64],
        [0.0, dst_sz as f64],
    ];
    let mut a = [[0.0f64; 9]; 8];
    for i in 0..4 {
        let u = src[i][0];
        let v = src[i][1];
        let x = quad[i][0] as f64;
        let y = quad[i][1] as f64;
        a[2 * i] = [u, v, 1.0, 0.0, 0.0, 0.0, -u * x, -v * x, x];
        a[2 * i + 1] = [0.0, 0.0, 0.0, u, v, 1.0, -u * y, -v * y, y];
    }
    // Gaussian elimination with partial pivoting
    for col in 0..8 {
        let mut piv = col;
        for row in (col + 1)..8 {
            if a[row][col].abs() > a[piv][col].abs() {
                piv = row;
            }
        }
        a.swap(col, piv);
        let div = a[col][col];
        if div.abs() < 1e-12 {
            continue;
        }
        for k in col..9 {
            a[col][k] /= div;
        }
        for row in 0..8 {
            if row == col {
                continue;
            }
            let f = a[row][col];
            for k in col..9 {
                a[row][k] -= f * a[col][k];
            }
        }
    }
    [
        a[0][8], a[1][8], a[2][8], a[3][8], a[4][8], a[5][8], a[6][8], a[7][8], 1.0,
    ]
}

fn warp_patch(luma: &[f32], w: usize, h: usize, quad: &[[f32; 2]; 4], out_sz: usize) -> Vec<f32> {
    let hm = compute_homography(out_sz as f32, quad);
    let mut out = vec![255.0f32; out_sz * out_sz];
    let wf = (w - 1) as f32;
    let hf = (h - 1) as f32;
    for v in 0..out_sz {
        let vf = v as f64 + 0.5;
        for u in 0..out_sz {
            let uf = u as f64 + 0.5;
            let denom = hm[6] * uf + hm[7] * vf + hm[8];
            if denom.abs() < 1e-8 {
                continue;
            }
            let sx = ((hm[0] * uf + hm[1] * vf + hm[2]) / denom) as f32;
            let sy = ((hm[3] * uf + hm[4] * vf + hm[5]) / denom) as f32;
            let x = sx.clamp(0.0, wf);
            let y = sy.clamp(0.0, hf);
            let x0 = (x.floor() as usize).min(w - 1);
            let y0 = (y.floor() as usize).min(h - 1);
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let fx = x - x0 as f32;
            let fy = y - y0 as f32;
            let v00 = luma[y0 * w + x0];
            let v10 = luma[y0 * w + x1];
            let v01 = luma[y1 * w + x0];
            let v11 = luma[y1 * w + x1];
            let val = v00 * (1.0 - fx) * (1.0 - fy)
                + v10 * fx * (1.0 - fy)
                + v01 * (1.0 - fx) * fy
                + v11 * fx * fy;
            out[v * out_sz + u] = val;
        }
    }
    out
}

/// Scores how strongly a warped 270x270 (30px/cell) square exhibits a 9x9 Sudoku grid lattice.
fn score_9x9_grid(patch: &[f32], sz: usize) -> f32 {
    let cell = sz as f32 / 9.0;
    let mut row_dark = vec![0.0f32; sz];
    let mut col_dark = vec![0.0f32; sz];
    // Measure line darkness + edge contrast
    let mean = patch.iter().sum::<f32>() / (patch.len() as f32);
    for y in 0..sz {
        let mut rs = 0.0f32;
        for x in 0..sz {
            let v = patch[y * sz + x];
            let d = (mean - v).max(0.0) / 255.0;
            rs += d;
            col_dark[x] += d;
        }
        row_dark[y] = rs / sz as f32;
    }
    for x in 0..sz {
        col_dark[x] /= sz as f32;
    }

    let axis_score = |prof: &[f32]| -> f32 {
        let mut line_peaks = 0.0f32;
        let mut mid_vals = 0.0f32;
        for k in 0..=9 {
            let center = (k as f32 * cell).round() as isize;
            let mut best = 0.0f32;
            for d in -3isize..=3 {
                let idx = (center + d).clamp(0, (sz - 1) as isize) as usize;
                if prof[idx] > best {
                    best = prof[idx];
                }
            }
            line_peaks += best;
        }
        for k in 0..9 {
            let mid = ((k as f32 + 0.5) * cell).round() as usize;
            mid_vals += prof[mid.min(sz - 1)];
        }
        (line_peaks / 10.0) - (mid_vals / 9.0) * 0.7
    };

    (axis_score(&row_dark) + axis_score(&col_dark)) * 0.5
}

fn find_quad_from_components(bin: &[bool], luma: &[f32], w: usize, h: usize) -> Option<([[f32; 2]; 4], f32)> {
    let mut visited = vec![false; w * h];
    let min_dim = (w.min(h) as f32 * 0.22) as usize;
    let mut candidates: Vec<(f32, f32, [[f32; 2]; 4])> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::new();

    for sy in 0..h {
        for sx in 0..w {
            let start = sy * w + sx;
            if !bin[start] || visited[start] {
                continue;
            }
            visited[start] = true;
            queue.push_back(start);
            let mut pts: Vec<(usize, usize)> = Vec::new();
            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;

            while let Some(idx) = queue.pop_front() {
                let y = idx / w;
                let x = idx % w;
                pts.push((x, y));
                if x < min_x { min_x = x; }
                if x > max_x { max_x = x; }
                if y < min_y { min_y = y; }
                if y > max_y { max_y = y; }

                let y0 = y.saturating_sub(1);
                let y1 = (y + 1).min(h - 1);
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                for yy in y0..=y1 {
                    for xx in x0..=x1 {
                        let nidx = yy * w + xx;
                        if bin[nidx] && !visited[nidx] {
                            visited[nidx] = true;
                            queue.push_back(nidx);
                        }
                    }
                }
            }

            let bw = max_x - min_x + 1;
            let bh = max_y - min_y + 1;
            if bw < min_dim || bh < min_dim {
                continue;
            }
            let aspect = bw as f32 / bh as f32;
            if aspect < 0.68 || aspect > 1.48 {
                continue;
            }
            let fill = pts.len() as f32 / (bw * bh) as f32;
            if fill < 0.02 || fill > 0.55 {
                continue;
            }

            // Coarse corners via extreme sums
            let mut tl = (0.0f32, 0.0f32);
            let mut br = (0.0f32, 0.0f32);
            let mut tr = (0.0f32, 0.0f32);
            let mut bl = (0.0f32, 0.0f32);
            let mut min_sum = f32::INFINITY;
            let mut max_sum = f32::NEG_INFINITY;
            let mut max_diff = f32::NEG_INFINITY;
            let mut min_diff = f32::INFINITY;

            for &(px, py) in &pts {
                let x = px as f32;
                let y = py as f32;
                let s = x + y;
                let d = x - y;
                if s < min_sum { min_sum = s; tl = (x, y); }
                if s > max_sum { max_sum = s; br = (x, y); }
                if d > max_diff { max_diff = d; tr = (x, y); }
                if d < min_diff { min_diff = d; bl = (x, y); }
            }

            // Refine 4 outer border lines by sampling outermost pixels in strips
            let bins = 48usize;
            let mut top_pts = Vec::new();
            let mut bot_pts = Vec::new();
            let mut left_pts = Vec::new();
            let mut right_pts = Vec::new();

            // Project each pixel along coarse top/bot/left/right edge bands
            let band = (bw.min(bh) as f32 * 0.06).max(6.0);
            let mut top_min = vec![f32::INFINITY; bins];
            let mut bot_max = vec![f32::NEG_INFINITY; bins];
            let mut left_min = vec![f32::INFINITY; bins];
            let mut right_max = vec![f32::NEG_INFINITY; bins];
            let mut top_xy = vec![(0.0f32, 0.0f32); bins];
            let mut bot_xy = vec![(0.0f32, 0.0f32); bins];
            let mut left_xy = vec![(0.0f32, 0.0f32); bins];
            let mut right_xy = vec![(0.0f32, 0.0f32); bins];

            for &(px, py) in &pts {
                let x = px as f32;
                let y = py as f32;
                let u = ((x - min_x as f32) / bw as f32).clamp(0.0, 0.999);
                let v = ((y - min_y as f32) / bh as f32).clamp(0.0, 0.999);
                let bx = (u * bins as f32) as usize;
                let by = (v * bins as f32) as usize;

                // Expected top y along TL->TR
                let y_top_est = tl.1 + (tr.1 - tl.1) * u;
                if (y - y_top_est).abs() < band && y < top_min[bx] {
                    top_min[bx] = y;
                    top_xy[bx] = (x, y);
                }
                let y_bot_est = bl.1 + (br.1 - bl.1) * u;
                if (y - y_bot_est).abs() < band && y > bot_max[bx] {
                    bot_max[bx] = y;
                    bot_xy[bx] = (x, y);
                }
                let x_left_est = tl.0 + (bl.0 - tl.0) * v;
                if (x - x_left_est).abs() < band && x < left_min[by] {
                    left_min[by] = x;
                    left_xy[by] = (x, y);
                }
                let x_right_est = tr.0 + (br.0 - tr.0) * v;
                if (x - x_right_est).abs() < band && x > right_max[by] {
                    right_max[by] = x;
                    right_xy[by] = (x, y);
                }
            }

            for i in 2..(bins - 2) {
                if top_min[i].is_finite() { top_pts.push(top_xy[i]); }
                if bot_max[i].is_finite() { bot_pts.push(bot_xy[i]); }
                if left_min[i].is_finite() { left_pts.push(left_xy[i]); }
                if right_max[i].is_finite() { right_pts.push(right_xy[i]); }
            }

            let quad = if top_pts.len() >= 8
                && bot_pts.len() >= 8
                && left_pts.len() >= 8
                && right_pts.len() >= 8
            {
                let top_l = fit_line_horizontal(&top_pts);
                let bot_l = fit_line_horizontal(&bot_pts);
                let left_l = fit_line_vertical(&left_pts);
                let right_l = fit_line_vertical(&right_pts);
                [
                    intersect_hv(top_l, left_l),
                    intersect_hv(top_l, right_l),
                    intersect_hv(bot_l, right_l),
                    intersect_hv(bot_l, left_l),
                ]
            } else {
                [
                    [tl.0, tl.1],
                    [tr.0, tr.1],
                    [br.0, br.1],
                    [bl.0, bl.1],
                ]
            };

            let patch = warp_patch(luma, w, h, &quad, 270);
            let grid_s = score_9x9_grid(&patch, 270);
            let area_ratio = ((bw * bh) as f32 / (w * h) as f32).sqrt();
            let sel_score = grid_s * (0.65 + 0.35 * area_ratio);
            candidates.push((sel_score, grid_s, quad));
        }
    }

    candidates.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    candidates.into_iter().next().map(|(_, gs, q)| (q, gs))
}

/// Fallback 1D periodic gradient/darkness lattice finder (handles borderless / shaded 3x3 Sudoku!).
fn find_grid_by_projection(luma: &[f32], w: usize, h: usize) -> ([[f32; 2]; 4], f32) {
    // 2D integral images of saturated |gx| and |gy| (capped at 32 so continuous faint grid lines
    // outscore short high-contrast digit strokes!).
    let iw = w + 1;
    let mut igx = vec![0.0f32; iw * (h + 1)];
    let mut igy = vec![0.0f32; iw * (h + 1)];
    for y in 0..h {
        let mut sx = 0.0f32;
        let mut sy = 0.0f32;
        for x in 0..w {
            let gx = if x > 0 && x + 1 < w {
                let d = (luma[y * w + x + 1] - luma[y * w + x - 1]).abs();
                if d > 14.0 { d.min(35.0) } else { 0.0 }
            } else {
                0.0
            };
            let gy = if y > 0 && y + 1 < h {
                let d = (luma[(y + 1) * w + x] - luma[(y - 1) * w + x]).abs();
                if d > 14.0 { d.min(35.0) } else { 0.0 }
            } else {
                0.0
            };
            sx += gx;
            sy += gy;
            igx[(y + 1) * iw + (x + 1)] = igx[y * iw + (x + 1)] + sx;
            igy[(y + 1) * iw + (x + 1)] = igy[y * iw + (x + 1)] + sy;
        }
    }

    let box_sum = |integ: &[f32], x0: usize, y0: usize, x1: usize, y1: usize| -> f32 {
        let x0 = x0.min(w);
        let x1 = x1.min(w);
        let y0 = y0.min(h);
        let y1 = y1.min(h);
        if x1 <= x0 || y1 <= y0 {
            return 0.0;
        }
        integ[y1 * iw + x1] - integ[y0 * iw + x1] - integ[y1 * iw + x0] + integ[y0 * iw + x0]
    };

    let score_square = |x0: usize, y0: usize, s: usize, half_w: usize| -> f32 {
        let cell = s as f32 / 9.0;
        let mut v_score = 0.0f32;
        let mut h_score = 0.0f32;
        for k in 0..=9 {
            let vx = (x0 as f32 + k as f32 * cell).round() as usize;
            let hy = (y0 as f32 + k as f32 * cell).round() as usize;
            let ve = (box_sum(&igx, vx.saturating_sub(half_w), y0, vx + half_w + 1, y0 + s) / (s as f32)).max(0.0);
            let he = (box_sum(&igy, x0, hy.saturating_sub(half_w), x0 + s, hy + half_w + 1) / (s as f32)).max(0.0);
            // Concave sqrt reward so 8 complete internal lines strictly beat 7 complete + 1 stronger edge.
            let wgt = if k == 0 || k == 9 { 0.65 } else { 1.0 };
            v_score += wgt * ve.sqrt();
            h_score += wgt * he.sqrt();
        }
        // Small bonus for outer ring containing ink/digits rather than blank margin
        let margin = (cell * 0.2).max(2.0) as usize;
        let outer_ink = (box_sum(&igx, x0 + margin, y0 + margin, x0 + s - margin, y0 + cell as usize)
            + box_sum(&igx, x0 + margin, y0 + s - cell as usize, x0 + s - margin, y0 + s - margin)
            + box_sum(&igx, x0 + margin, y0 + margin, x0 + cell as usize, y0 + s - margin)
            + box_sum(&igx, x0 + s - cell as usize, y0 + margin, x0 + s - margin, y0 + s - margin))
            / ((s * s) as f32).max(1.0);
        let size_prior = 0.85 + 0.15 * (s as f32 / w.min(h) as f32);
        (v_score + h_score + 0.35 * outer_ink.sqrt()) * size_prior
    };

    let min_s = (w.min(h) as f32 * 0.38) as usize;
    let max_s = w.min(h) - 2;
    let mut best_score = f32::NEG_INFINITY;
    let mut best_box = (0usize, 0usize, max_s);

    let step_s = ((max_s - min_s) / 32).max(4);
    for s in (min_s..=max_s).step_by(step_s) {
        // Ensure step_p <= 2*half_w so 1px grid lines never fall between coarse samples
        let step_p = 6usize;
        for y0 in (0..=(h.saturating_sub(s))).step_by(step_p) {
            for x0 in (0..=(w.saturating_sub(s))).step_by(step_p) {
                let sc = score_square(x0, y0, s, 4);
                if sc > best_score {
                    best_score = sc;
                    best_box = (x0, y0, s);
                }
            }
        }
    }

    // Fine 1px coordinate refinement around best_box
    let (bx, by, bs) = best_box;
    let mut final_box = best_box;
    let mut final_score = f32::NEG_INFINITY;
    for ds in (-14isize..=14).step_by(2) {
        let s = (bs as isize + ds).clamp(min_s as isize, max_s as isize) as usize;
        for dy in (-14isize..=14).step_by(2) {
            let y0 = (by as isize + dy).clamp(0, (h - s) as isize) as usize;
            for dx in (-14isize..=14).step_by(2) {
                let x0 = (bx as isize + dx).clamp(0, (w - s) as isize) as usize;
                let sc = score_square(x0, y0, s, 1);
                if sc > final_score {
                    final_score = sc;
                    final_box = (x0, y0, s);
                }
            }
        }
    }

    let (fx, fy, fs) = final_box;
    let mut exact_box = final_box;
    let mut exact_score = final_score;
    for ds in -3isize..=3 {
        let s = (fs as isize + ds).clamp(min_s as isize, max_s as isize) as usize;
        for dy in -3isize..=3 {
            let y0 = (fy as isize + dy).clamp(0, (h - s) as isize) as usize;
            for dx in -3isize..=3 {
                let x0 = (fx as isize + dx).clamp(0, (w - s) as isize) as usize;
                let sc = score_square(x0, y0, s, 1);
                if sc > exact_score {
                    exact_score = sc;
                    exact_box = (x0, y0, s);
                }
            }
        }
    }

    let (x0, y0, s) = exact_box;
    let quad = [
        [x0 as f32, y0 as f32],
        [(x0 + s) as f32, y0 as f32],
        [(x0 + s) as f32, (y0 + s) as f32],
        [x0 as f32, (y0 + s) as f32],
    ];
    let patch = warp_patch(luma, w, h, &quad, 270);
    let gs = score_9x9_grid(&patch, 270);
    (quad, gs)
}

/// Snap internal 10x10 grid line coordinates on the 648x648 warped grid.
fn snap_grid_lines(warped: &[f32]) -> ([usize; 10], [usize; 10]) {
    let mut row_dark = vec![0.0f32; WARP_SIZE];
    let mut col_dark = vec![0.0f32; WARP_SIZE];
    for y in 0..WARP_SIZE {
        let mut s = 0.0f32;
        for x in 0..WARP_SIZE {
            let d = 255.0 - warped[y * WARP_SIZE + x];
            s += d;
            col_dark[x] += d;
        }
        row_dark[y] = s;
    }

    let mut h_lines = [0usize; 10];
    let mut v_lines = [0usize; 10];
    for k in 0..=9 {
        if k == 0 {
            let mut bh = 0usize;
            let mut bv = 0usize;
            for i in 0..=8 {
                if row_dark[i] > row_dark[bh] { bh = i; }
                if col_dark[i] > col_dark[bv] { bv = i; }
            }
            h_lines[0] = bh;
            v_lines[0] = bv;
        } else if k == 9 {
            let mut bh = WARP_SIZE - 1;
            let mut bv = WARP_SIZE - 1;
            for i in (WARP_SIZE - 9)..WARP_SIZE {
                if row_dark[i] > row_dark[bh] { bh = i; }
                if col_dark[i] > col_dark[bv] { bv = i; }
            }
            h_lines[9] = bh;
            v_lines[9] = bv;
        } else {
            let nom = k * CELL_SIZE;
            let lo = nom.saturating_sub(6);
            let hi = (nom + 6).min(WARP_SIZE - 1);
            let mut bh = nom;
            let mut bv = nom;
            for i in lo..=hi {
                if row_dark[i] > row_dark[bh] {
                    bh = i;
                }
                if col_dark[i] > col_dark[bv] {
                    bv = i;
                }
            }
            h_lines[k] = bh;
            v_lines[k] = bv;
        }
    }
    (h_lines, v_lines)
}

/// Extracts and normalizes a single cell's glyph into 28x28 matching Python's `normalize_glyph`.
fn extract_cell_glyph(
    warped: &[f32],
    y0: usize,
    y1: usize,
    x0: usize,
    x1: usize,
) -> Option<[f32; 784]> {
    let pad = 4usize;
    let mut cy0 = (y0 + pad).min(WARP_SIZE - 1);
    let mut cy1 = y1.saturating_sub(pad).max(cy0 + 1);
    let mut cx0 = (x0 + pad).min(WARP_SIZE - 1);
    let mut cx1 = x1.saturating_sub(pad).max(cx0 + 1);

    // Trim any remaining thick border rows/cols (>60% dark across the cell) within 6px of edges
    let trim_lim = 6usize;
    for _ in 0..trim_lim {
        if cy1 <= cy0 + 20 { break; }
        let dark = (cx0..cx1).filter(|&x| warped[cy0 * WARP_SIZE + x] < 150.0).count();
        if dark * 10 > (cx1 - cx0) * 6 { cy0 += 1; } else { break; }
    }
    for _ in 0..trim_lim {
        if cy1 <= cy0 + 20 { break; }
        let dark = (cx0..cx1).filter(|&x| warped[(cy1 - 1) * WARP_SIZE + x] < 150.0).count();
        if dark * 10 > (cx1 - cx0) * 6 { cy1 -= 1; } else { break; }
    }
    for _ in 0..trim_lim {
        if cx1 <= cx0 + 20 { break; }
        let dark = (cy0..cy1).filter(|&y| warped[y * WARP_SIZE + cx0] < 150.0).count();
        if dark * 10 > (cy1 - cy0) * 6 { cx0 += 1; } else { break; }
    }
    for _ in 0..trim_lim {
        if cx1 <= cx0 + 20 { break; }
        let dark = (cy0..cy1).filter(|&y| warped[y * WARP_SIZE + (cx1 - 1)] < 150.0).count();
        if dark * 10 > (cy1 - cy0) * 6 { cx1 -= 1; } else { break; }
    }

    let cw = cx1 - cx0;
    let ch = cy1 - cy0;
    if cw < 16 || ch < 16 {
        return None;
    }

    // Estimate cell local background (85th percentile) and darkest ink (3rd percentile)
    let mut vals = Vec::with_capacity(cw * ch);
    for y in cy0..cy1 {
        for x in cx0..cx1 {
            vals.push(warped[y * WARP_SIZE + x]);
        }
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let bg = vals[(vals.len() * 85) / 100];
    let fg = vals[(vals.len() * 3) / 100];
    if bg - fg < 28.0 {
        return None; // Uniformly blank or uniformly shaded empty cell!
    }

    let denom = (bg - fg).max(32.0);
    let mut ink = vec![0.0f32; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            let v = warped[(cy0 + y) * WARP_SIZE + (cx0 + x)];
            ink[y * cw + x] = ((bg - v) / denom).clamp(0.0, 1.0);
        }
    }

    // Connected components of ink > 0.28 to reject grid-line edge slivers & speckles
    let mut labels = vec![0usize; cw * ch];
    let mut comps: Vec<(usize, usize, usize, usize, usize, f32, f32)> = Vec::new();
    // (area, min_x, max_x, min_y, max_y, sum_x, sum_y)
    let mut queue = VecDeque::new();
    for sy in 0..ch {
        for sx in 0..cw {
            let idx = sy * cw + sx;
            if ink[idx] <= 0.28 || labels[idx] != 0 {
                continue;
            }
            let cid = comps.len() + 1;
            labels[idx] = cid;
            queue.push_back(idx);
            let mut area = 0usize;
            let mut minx = sx;
            let mut maxx = sx;
            let mut miny = sy;
            let mut maxy = sy;
            let mut sumx = 0.0f32;
            let mut sumy = 0.0f32;

            while let Some(cur) = queue.pop_front() {
                let py = cur / cw;
                let px = cur % cw;
                area += 1;
                minx = minx.min(px);
                maxx = maxx.max(px);
                miny = miny.min(py);
                maxy = maxy.max(py);
                sumx += px as f32;
                sumy += py as f32;

                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if dy == 0 && dx == 0 { continue; }
                        let ny = py as isize + dy;
                        let nx = px as isize + dx;
                        if ny >= 0 && ny < ch as isize && nx >= 0 && nx < cw as isize {
                            let nidx = ny as usize * cw + nx as usize;
                            if ink[nidx] > 0.28 && labels[nidx] == 0 {
                                labels[nidx] = cid;
                                queue.push_back(nidx);
                            }
                        }
                    }
                }
            }
            comps.push((area, minx, maxx, miny, maxy, sumx, sumy));
        }
    }

    if comps.is_empty() {
        return None;
    }

    // Filter out border-hugging grid-line artifacts and tiny noise
    let mut keep = vec![false; comps.len()];
    let mut best_area = 0usize;
    for (i, &(area, minx, maxx, miny, maxy, sumx, sumy)) in comps.iter().enumerate() {
        if area < 10 {
            continue;
        }
        let cx = sumx / area as f32;
        let cy = sumy / area as f32;
        let comp_w = maxx - minx + 1;
        let comp_h = maxy - miny + 1;

        let touches_border = minx <= 1 || maxx >= cw - 2 || miny <= 1 || maxy >= ch - 2;
        let central = cx > cw as f32 * 0.18
            && cx < cw as f32 * 0.82
            && cy > ch as f32 * 0.18
            && cy < ch as f32 * 0.82;

        // Reject elongated border line fragments or L-shaped outer corner frames
        if touches_border && !central {
            continue;
        }
        if touches_border && (comp_h <= 5 || comp_w <= 5 || comp_w * 4 >= cw * 3 || comp_h * 4 >= ch * 3) {
            continue;
        }
        keep[i] = true;
        if central && area > best_area {
            best_area = area;
        }
    }

    if best_area < 20 {
        return None;
    }

    // Also drop minor scattered specks smaller than 15% of main digit
    let mut total_kept = 0usize;
    let mut gx0 = cw;
    let mut gx1 = 0usize;
    let mut gy0 = ch;
    let mut gy1 = 0usize;
    for (i, &(area, minx, maxx, miny, maxy, _, _)) in comps.iter().enumerate() {
        if !keep[i] || area * 7 < best_area {
            keep[i] = false;
            continue;
        }
        total_kept += area;
        gx0 = gx0.min(minx);
        gx1 = gx1.max(maxx);
        gy0 = gy0.min(miny);
        gy1 = gy1.max(maxy);
    }

    let box_h = gy1.saturating_sub(gy0) + 1;
    let box_w = gx1.saturating_sub(gx0) + 1;
    if total_kept < 22 || box_h < 12 || box_w < 3 {
        return None;
    }

    // Zero out rejected components so only the clean digit remains
    let mut clean_ink = vec![0.0f32; cw * ch];
    for y in gy0..=gy1 {
        for x in gx0..=gx1 {
            let idx = y * cw + x;
            let cid = labels[idx];
            if cid == 0 || keep[cid - 1] {
                clean_ink[idx] = ink[idx];
            }
        }
    }

    // Re-tighten bounding box on clean_ink > 0.25
    let mut ty0 = gy1;
    let mut ty1 = gy0;
    let mut tx0 = gx1;
    let mut tx1 = gx0;
    let mut any = false;
    for y in gy0..=gy1 {
        for x in gx0..=gx1 {
            if clean_ink[y * cw + x] > 0.25 {
                ty0 = ty0.min(y);
                ty1 = ty1.max(y);
                tx0 = tx0.min(x);
                tx1 = tx1.max(x);
                any = true;
            }
        }
    }
    if !any {
        return None;
    }

    let crop_h = ty1 - ty0 + 1;
    let crop_w = tx1 - tx0 + 1;
    let scale = 20.0 / (crop_h.max(crop_w) as f32);
    let nh = ((crop_h as f32 * scale).round() as usize).clamp(1, 20);
    let nw = ((crop_w as f32 * scale).round() as usize).clamp(1, 20);

    let oy = (28 - nh) / 2;
    let ox = (28 - nw) / 2;
    let mut out = [0.0f32; 784];
    let mut max_val = 0.0f32;

    // Exact centered bilinear resize matching PIL Image.resize(BILINEAR)
    for dy in 0..nh {
        let sy = ((dy as f32 + 0.5) * (crop_h as f32) / (nh as f32)) - 0.5;
        let sy_clamped = sy.clamp(0.0, (crop_h - 1) as f32);
        let y_lo = sy_clamped.floor() as usize;
        let y_hi = (y_lo + 1).min(crop_h - 1);
        let fy = sy_clamped - y_lo as f32;
        for dx in 0..nw {
            let sx = ((dx as f32 + 0.5) * (crop_w as f32) / (nw as f32)) - 0.5;
            let sx_clamped = sx.clamp(0.0, (crop_w - 1) as f32);
            let x_lo = sx_clamped.floor() as usize;
            let x_hi = (x_lo + 1).min(crop_w - 1);
            let fx = sx_clamped - x_lo as f32;

            let v00 = clean_ink[(ty0 + y_lo) * cw + (tx0 + x_lo)];
            let v10 = clean_ink[(ty0 + y_lo) * cw + (tx0 + x_hi)];
            let v01 = clean_ink[(ty0 + y_hi) * cw + (tx0 + x_lo)];
            let v11 = clean_ink[(ty0 + y_hi) * cw + (tx0 + x_hi)];
            let val = v00 * (1.0 - fx) * (1.0 - fy)
                + v10 * fx * (1.0 - fy)
                + v01 * (1.0 - fx) * fy
                + v11 * fx * fy;
            out[(oy + dy) * 28 + (ox + dx)] = val;
            if val > max_val {
                max_val = val;
            }
        }
    }

    if max_val > 0.1 {
        for v in &mut out {
            *v /= max_val;
        }
    }
    Some(out)
}

fn encode_warped_preview(warped: &[f32], h_lines: &[usize; 10], v_lines: &[usize; 10]) -> String {
    let thumb_sz = 324usize;
    let mut img = GrayImage::new(WARP_SIZE as u32, WARP_SIZE as u32);
    for y in 0..WARP_SIZE {
        for x in 0..WARP_SIZE {
            let v = warped[y * WARP_SIZE + x].clamp(0.0, 255.0) as u8;
            img.put_pixel(x as u32, y as u32, Luma([v]));
        }
    }
    let mut rgb = DynamicImage::ImageLuma8(img).to_rgb8();
    // Draw subtle teal markers on detected grid intersections/lines
    for &hy in h_lines {
        for x in 0..WARP_SIZE {
            let p = rgb.get_pixel_mut(x as u32, hy as u32);
            p[0] = (p[0] as u16 / 2) as u8;
            p[1] = ((p[1] as u16 + 180) / 2) as u8;
            p[2] = ((p[2] as u16 + 160) / 2) as u8;
        }
    }
    for &vx in v_lines {
        for y in 0..WARP_SIZE {
            let p = rgb.get_pixel_mut(vx as u32, y as u32);
            p[0] = (p[0] as u16 / 2) as u8;
            p[1] = ((p[1] as u16 + 180) / 2) as u8;
            p[2] = ((p[2] as u16 + 160) / 2) as u8;
        }
    }
    let small = DynamicImage::ImageRgb8(rgb).resize_exact(
        thumb_sz as u32,
        thumb_sz as u32,
        FilterType::Triangle,
    );
    let mut buf = Vec::new();
    let _ = small.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png);
    format!("data:image/png;base64,{}", B64.encode(&buf))
}

/// Attempts to parse date (YYYY-MM-DD) and time (HH:MM) from screenshot filenames.
pub fn parse_datetime_from_filename(name: &str) -> (Option<String>, Option<String>) {
    // Match YYYY-MM-DD or YYYY_MM_DD or YYYYMMDD
    let bytes = name.as_bytes();
    let mut date_out = None;
    let mut time_out = None;

    for i in 0..bytes.len() {
        // YYYY-MM-DD or YYYY_MM_DD or YYYY.MM.DD
        if i + 10 <= bytes.len()
            && bytes[i..i + 4].iter().all(|b| b.is_ascii_digit())
            && matches!(bytes[i + 4], b'-' | b'_' | b'.')
            && bytes[i + 5..i + 7].iter().all(|b| b.is_ascii_digit())
            && matches!(bytes[i + 7], b'-' | b'_' | b'.')
            && bytes[i + 8..i + 10].iter().all(|b| b.is_ascii_digit())
        {
            let y: u32 = name[i..i + 4].parse().unwrap_or(0);
            let m: u32 = name[i + 5..i + 7].parse().unwrap_or(0);
            let d: u32 = name[i + 8..i + 10].parse().unwrap_or(0);
            if (1990..=2100).contains(&y) && (1..=12).contains(&m) && (1..=31).contains(&d) {
                date_out = Some(format!("{y:04}-{m:02}-{d:02}"));
                break;
            }
        }
        // YYYYMMDD
        if i + 8 <= bytes.len() && bytes[i..i + 8].iter().all(|b| b.is_ascii_digit()) {
            let y: u32 = name[i..i + 4].parse().unwrap_or(0);
            let m: u32 = name[i + 4..i + 6].parse().unwrap_or(0);
            let d: u32 = name[i + 6..i + 8].parse().unwrap_or(0);
            if (2000..=2100).contains(&y) && (1..=12).contains(&m) && (1..=31).contains(&d) {
                date_out = Some(format!("{y:04}-{m:02}-{d:02}"));
                break;
            }
        }
    }

    // Match HH.MM or HH-MM or HH:MM (prefer after "at " or space or '_')
    for i in 0..bytes.len() {
        if i + 5 <= bytes.len()
            && bytes[i..i + 2].iter().all(|b| b.is_ascii_digit())
            && matches!(bytes[i + 2], b':' | b'.' | b'-')
            && bytes[i + 3..i + 5].iter().all(|b| b.is_ascii_digit())
        {
            let prev_ok = i == 0 || !bytes[i - 1].is_ascii_digit();
            let next_ok = i + 5 == bytes.len() || !bytes[i + 5].is_ascii_digit();
            if prev_ok && next_ok {
                let hh: u32 = name[i..i + 2].parse().unwrap_or(99);
                let mm: u32 = name[i + 3..i + 5].parse().unwrap_or(99);
                if hh <= 23 && mm <= 59 {
                    // Avoid mistaking MM-DD for HH-MM if preceded by YYYY-
                    let is_date_part = i >= 5
                        && bytes[i - 5..i - 1].iter().all(|b| b.is_ascii_digit())
                        && matches!(bytes[i - 1], b'-' | b'_' | b'.')
                        && bytes[i - 1] == bytes[i + 2]
                        && (i == 5 || !bytes[i - 6].is_ascii_digit());
                    if !is_date_part {
                        time_out = Some(format!("{hh:02}:{mm:02}"));
                        break;
                    }
                }
            }
        }
    }
    (date_out, time_out)
}

pub fn recognize_sudoku_bytes(
    image_bytes: &[u8],
    manual_corners: Option<[[f32; 2]; 4]>,
    filename: Option<&str>,
) -> Result<OcrResult, String> {
    let img = image::load_from_memory(image_bytes)
        .map_err(|e| format!("Could not decode image: {e}"))?;
    let (luma, w, h, dark_mode) = prepare_grayscale(&img);
    if w < 64 || h < 64 {
        return Err("Image is too small to contain a readable Sudoku grid".into());
    }

    let (quad_px, grid_method, grid_conf) = if let Some(norm) = manual_corners {
        let q = [
            [norm[0][0] * w as f32, norm[0][1] * h as f32],
            [norm[1][0] * w as f32, norm[1][1] * h as f32],
            [norm[2][0] * w as f32, norm[2][1] * h as f32],
            [norm[3][0] * w as f32, norm[3][1] * h as f32],
        ];
        let patch = warp_patch(&luma, w, h, &q, 270);
        let gs = score_9x9_grid(&patch, 270);
        (q, "Manual corners".to_string(), gs.clamp(0.0, 1.0))
    } else {
        let bin = adaptive_threshold(&luma, w, h);
        let comp_res = find_quad_from_components(&bin, &luma, w, h);
        let proj_res = find_grid_by_projection(&luma, w, h);

        match comp_res {
            Some((cq, cs)) if cs >= proj_res.1 * 0.90 && cs > 0.04 => {
                (cq, "Adaptive quad + perspective warp".to_string(), cs.clamp(0.0, 1.0))
            }
            _ => {
                // Also try 3x3 morphological closing on bin in case lines had 1px gaps
                let closed = dilate_3x3(&bin, w, h);
                if let Some((cq2, cs2)) = find_quad_from_components(&closed, &luma, w, h) {
                    if cs2 >= proj_res.1 * 0.92 && cs2 > 0.05 {
                        (cq2, "Closed-edge quad + warp".to_string(), cs2.clamp(0.0, 1.0))
                    } else {
                        (proj_res.0, "Periodic 9x9 projection lattice".to_string(), proj_res.1.clamp(0.0, 1.0))
                    }
                } else {
                    (proj_res.0, "Periodic 9x9 projection lattice".to_string(), proj_res.1.clamp(0.0, 1.0))
                }
            }
        }
    };

    let warped = warp_patch(&luma, w, h, &quad_px, WARP_SIZE);
    let (h_lines, v_lines) = snap_grid_lines(&warped);

    let cnn = DigitCnn::load();
    let mut is_filled = [false; 81];
    let mut glyphs: Vec<Option<[f32; 784]>> = vec![None; 81];
    let mut cnn_probs = [[0.0f32; 9]; 81];

    // Stage A: Cell glyph extraction + Multi-Font CNN inference
    for r in 0..9 {
        for c in 0..9 {
            let idx = r * 9 + c;
            if let Some(g) = extract_cell_glyph(&warped, h_lines[r], h_lines[r + 1], v_lines[c], v_lines[c + 1]) {
                is_filled[idx] = true;
                cnn_probs[idx] = cnn.predict(&g);
                glyphs[idx] = Some(g);
            }
        }
    }

    // Stage B: Clever Intra-Puzzle Font Prototype Refinement
    // Build per-digit L2-normalized font templates from high-confidence cells in THIS puzzle.
    let mut proto = [[0.0f32; 784]; 9];
    let mut proto_count = [0usize; 9];
    for idx in 0..81 {
        if !is_filled[idx] {
            continue;
        }
        let Some(g) = &glyphs[idx] else { continue };
        let mut best_d = 0usize;
        let mut best_p = 0.0f32;
        for d in 0..9 {
            if cnn_probs[idx][d] > best_p {
                best_p = cnn_probs[idx][d];
                best_d = d;
            }
        }
        if best_p >= 0.88 {
            proto_count[best_d] += 1;
            for k in 0..784 {
                proto[best_d][k] += g[k];
            }
        }
    }
    let mut proto_valid = [false; 9];
    for d in 0..9 {
        if proto_count[d] >= 1 {
            let norm = proto[d].iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 1e-6 {
                for k in 0..784 {
                    proto[d][k] /= norm;
                }
                proto_valid[d] = true;
            }
        }
    }

    let mut final_probs = cnn_probs;
    let mut proto_boosted = [false; 81];
    for idx in 0..81 {
        if !is_filled[idx] {
            continue;
        }
        let max_p = cnn_probs[idx].iter().copied().fold(0.0f32, f32::max);
        if max_p >= 0.94 {
            continue;
        }
        let Some(g) = &glyphs[idx] else { continue };
        let g_norm = g.iter().map(|x| x * x).sum::<f32>().sqrt();
        if g_norm < 1e-6 {
            continue;
        }

        let mut sims = [0.0f32; 9];
        let mut any_sim = false;
        let mut max_sim = f32::NEG_INFINITY;
        for d in 0..9 {
            if proto_valid[d] {
                let mut dot = 0.0f32;
                for k in 0..784 {
                    dot += g[k] * proto[d][k];
                }
                sims[d] = dot / g_norm;
                if sims[d] > max_sim {
                    max_sim = sims[d];
                }
                any_sim = true;
            }
        }
        if any_sim {
            let mut p_proto = [0.0f32; 9];
            let mut sum_pp = 0.0f32;
            for d in 0..9 {
                if proto_valid[d] {
                    let e = ((sims[d] - max_sim) * 11.0).exp();
                    p_proto[d] = e;
                    sum_pp += e;
                } else {
                    p_proto[d] = 0.02;
                    sum_pp += 0.02;
                }
            }
            let mut sum_comb = 0.0f32;
            for d in 0..9 {
                final_probs[idx][d] =
                    0.72 * cnn_probs[idx][d] + 0.28 * (p_proto[d] / sum_pp.max(1e-6));
                sum_comb += final_probs[idx][d];
            }
            for d in 0..9 {
                final_probs[idx][d] /= sum_comb.max(1e-6);
            }
            proto_boosted[idx] = true;
        }
    }

    // Raw argmax digits
    let mut raw_digits = [0u8; 81];
    for idx in 0..81 {
        if is_filled[idx] {
            let mut bd = 0;
            let mut bp = -1.0f32;
            for d in 0..9 {
                if final_probs[idx][d] > bp {
                    bp = final_probs[idx][d];
                    bd = d;
                }
            }
            raw_digits[idx] = (bd + 1) as u8;
        }
    }

    // Stage C: Sudoku CSP Belief-Guided Disambiguation
    let (board_arr, corrections, solution_count) =
        solver::disambiguate_ocr_board(&is_filled, &final_probs);

    let mut corr_map = [false; 81];
    for c in &corrections {
        corr_map[c.index] = true;
    }

    let mut cells = Vec::with_capacity(81);
    for idx in 0..81 {
        let dig = board_arr[idx];
        let conf = if dig == 0 {
            1.0
        } else {
            final_probs[idx][(dig - 1) as usize]
        };
        cells.push(CellOcr {
            index: idx,
            digit: dig,
            raw_digit: raw_digits[idx],
            confidence: conf,
            probs: final_probs[idx].to_vec(),
            auto_corrected: corr_map[idx],
            prototype_boosted: proto_boosted[idx],
        });
    }

    let corners_norm = [
        [quad_px[0][0] / w as f32, quad_px[0][1] / h as f32],
        [quad_px[1][0] / w as f32, quad_px[1][1] / h as f32],
        [quad_px[2][0] / w as f32, quad_px[2][1] / h as f32],
        [quad_px[3][0] / w as f32, quad_px[3][1] / h as f32],
    ];

    let rectified_preview_b64 = encode_warped_preview(&warped, &h_lines, &v_lines);
    let (suggested_date, suggested_time) = filename
        .map(parse_datetime_from_filename)
        .unwrap_or((None, None));

    let clue_count = board_arr.iter().filter(|&&v| v != 0).count();

    Ok(OcrResult {
        board: board_arr.to_vec(),
        cells,
        corners: corners_norm,
        grid_method,
        grid_confidence: grid_conf,
        solution_count,
        corrections,
        rectified_preview_b64,
        suggested_date,
        suggested_time,
        clue_count,
        dark_mode_inverted: dark_mode,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXPECTED: [u8; 81] = [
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

    #[test]
    fn parses_filename_datetime() {
        let (d, t) = parse_datetime_from_filename("Screenshot 2026-12-18 at 13.20.44.png");
        assert_eq!(d.as_deref(), Some("2026-12-18"));
        assert_eq!(t.as_deref(), Some("13:20"));

        let (d2, t2) = parse_datetime_from_filename("NYT_20261105_07-45.jpg");
        assert_eq!(d2.as_deref(), Some("2026-11-05"));
        assert_eq!(t2.as_deref(), Some("07:45"));
    }

    #[test]
    fn ocr_recognizes_diverse_newspaper_screenshots() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let files = [
            "01_newspaper_serif.png",
            "02_skewed_noisy.png",
            "03_shaded_boxes.png",
            "04_borderless_shaded.png",
            "05_dark_mode.png",
        ];
        for fname in files {
            let path = format!("{dir}/{fname}");
            let bytes = std::fs::read(&path).expect("test image exists");
            let res = recognize_sudoku_bytes(&bytes, None, Some(fname)).expect("ocr succeeds");
            assert_eq!(
                res.board.as_slice(),
                &EXPECTED,
                "Mismatch on {fname} (method={}, sol_cnt={}, corrs={:?})",
                res.grid_method,
                res.solution_count,
                res.corrections
            );
            assert_eq!(res.solution_count, 1, "Expected unique solution on {fname}");
        }
    }
}

