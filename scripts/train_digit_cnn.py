import os
import glob
import random
import struct
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.ndimage import binary_dilation, binary_erosion

FONT_DIRS = [
    "/usr/share/fonts/urw-base35",
    "/usr/share/fonts/liberation-sans-fonts",
    "/usr/share/fonts/liberation-serif-fonts",
    "/usr/share/fonts/liberation-mono-fonts",
    "/usr/share/fonts/dejavu-sans-fonts",
    "/usr/share/fonts/dejavu-sans-mono-fonts",
    "/usr/share/fonts/gnu-free",
    "/usr/share/fonts/google-carlito-fonts",
    "/usr/share/fonts/google-crosextra-caladea-fonts",
    "/usr/share/fonts/google-droid-sans-fonts",
    "/usr/share/fonts/google-noto",
    "/usr/share/fonts/open-sans",
    "/usr/share/fonts/redhat",
    "/usr/share/fonts/stix-fonts",
    "/usr/share/fonts/adobe-source-code-pro-fonts",
    "/usr/share/fonts/aajohan-comfortaa-fonts",
    "/usr/share/fonts/abattis-cantarell-fonts",
    "/usr/share/fonts/adwaita-sans-fonts",
    "/usr/share/fonts/adwaita-mono-fonts",
    "/usr/share/fonts/julietaula-montserrat-fonts",
    "/usr/share/fonts/source-foundry-hack-fonts",
    "/usr/share/fonts/lm",
]

EXCLUDE_SUBSTR = [
    "Italic", "Oblique", "It.", "Ita.", "Math", "Symbol", "Dingbat",
    "D050000L", "Z003", "Kufi", "Armenian", "Devanagari", "Ethiopic",
    "Georgian", "Hebrew", "Japanese", "Tamil", "Thai", "Fallback",
    "Emoji", "COLR", "VF",
]

def collect_fonts():
    fonts = []
    for d in FONT_DIRS:
        if not os.path.isdir(d):
            continue
        for p in sorted(glob.glob(os.path.join(d, "*.[ot]tf"))):
            base = os.path.basename(p)
            if any(x.lower() in base.lower() for x in EXCLUDE_SUBSTR):
                continue
            fonts.append(p)
    # Verify font actually renders distinct digits 1..9
    valid = []
    for p in fonts:
        try:
            f = ImageFont.truetype(p, 40)
            imgs = []
            ok = True
            for d in "123456789":
                im = Image.new("L", (64, 64), 255)
                dr = ImageDraw.Draw(im)
                dr.text((16, 8), d, fill=0, font=f)
                arr = np.array(im)
                if (arr < 128).sum() < 15:
                    ok = False
                    break
                imgs.append(arr)
            if ok and np.abs(imgs[0].astype(float) - imgs[6].astype(float)).sum() > 500:
                valid.append(p)
        except Exception:
            pass
    return valid

def normalize_glyph(ink_01: np.ndarray) -> np.ndarray:
    """
    Match exact Rust normalization:
    ink_01: 2D float32 array in [0, 1] where 1.0 = dark ink.
    Finds tight bbox where ink > 0.25 (fallback > 0.12), resizes preserving aspect ratio
    to fit inside 20x20 centered in 28x28.
    """
    mask = ink_01 > 0.25
    if mask.sum() < 3:
        mask = ink_01 > 0.12
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return np.zeros((28, 28), dtype=np.float32)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = ink_01[y0:y1, x0:x1]
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    nh = max(1, min(20, int(round(h * scale))))
    nw = max(1, min(20, int(round(w * scale))))
    pil = Image.fromarray(np.clip(crop * 255.0, 0, 255).astype(np.uint8), mode="L")
    pil_res = pil.resize((nw, nh), Image.Resampling.BILINEAR)
    res = np.array(pil_res, dtype=np.float32) / 255.0
    out = np.zeros((28, 28), dtype=np.float32)
    oy = (28 - nh) // 2
    ox = (28 - nw) // 2
    out[oy:oy+nh, ox:ox+nw] = res
    # Peak-normalize so faint/gray digits map cleanly to [0, 1]
    mx = out.max()
    if mx > 0.1:
        out = out / mx
    return out

def render_sample(font_path: str, digit: int, rng: random.Random) -> np.ndarray:
    size = rng.randint(24, 58)
    font = ImageFont.truetype(font_path, size)
    canvas_sz = 96
    bg_val = rng.randint(220, 255)
    fg_val = rng.randint(0, 65)
    im = Image.new("L", (canvas_sz, canvas_sz), bg_val)
    dr = ImageDraw.Draw(im)
    ch = str(digit)
    bbox = dr.textbbox((0, 0), ch, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (canvas_sz - tw) // 2 - bbox[0] + rng.randint(-2, 2)
    y = (canvas_sz - th) // 2 - bbox[1] + rng.randint(-2, 2)
    dr.text((x, y), ch, fill=fg_val, font=font)

    # Slight newspaper scan rotation (-4.5 to +4.5 deg)
    if rng.random() < 0.7:
        ang = rng.uniform(-4.5, 4.5)
        im = im.rotate(ang, resample=Image.Resampling.BILINEAR, fillcolor=bg_val)

    # Slight aspect ratio stretch (PDF scaling or camera angle)
    if rng.random() < 0.4:
        sx = rng.uniform(0.88, 1.12)
        sy = rng.uniform(0.88, 1.12)
        nw = max(16, int(canvas_sz * sx))
        nh = max(16, int(canvas_sz * sy))
        im = im.resize((nw, nh), Image.Resampling.BILINEAR)

    # Blur / anti-aliasing / JPEG-like smoothing
    r = rng.random()
    if r < 0.35:
        im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.1)))

    arr = np.array(im, dtype=np.float32)
    # Convert to ink in [0, 1]
    ink = np.clip((bg_val - arr) / max(bg_val - fg_val, 20.0), 0.0, 1.0)

    # Morphology (simulate bold/thin ink bleed in PDFs)
    m = rng.random()
    if m < 0.18:
        ink_bin = binary_dilation(ink > 0.35, iterations=1)
        ink = np.maximum(ink, ink_bin.astype(np.float32) * 0.85)
    elif m < 0.32 and size >= 34:
        ink_bin = binary_erosion(ink > 0.35, iterations=1)
        ink = ink * ink_bin.astype(np.float32)

    # Add light paper noise
    if rng.random() < 0.5:
        noise = np.random.normal(0.0, rng.uniform(0.01, 0.06), size=ink.shape).astype(np.float32)
        ink = np.clip(ink + noise, 0.0, 1.0)

    # Occasionally add a small edge bar snippet (simulating unremoved grid margin artifact)
    if rng.random() < 0.15:
        pass

    return normalize_glyph(ink)

# ---- Pure NumPy Fast ConvNet (im2col) ----
def im2col(x, k=3):
    # x: (N, C, H, W)
    N, C, H, W = x.shape
    oh, ow = H - k + 1, W - k + 1
    # Strided view
    shape = (N, C, k, k, oh, ow)
    strides = (x.strides[0], x.strides[1], x.strides[2], x.strides[3], x.strides[2], x.strides[3])
    cols = np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)
    # -> (N, oh, ow, C*k*k) -> (N*oh*ow, C*k*k)
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * oh * ow, C * k * k)

def col2im(dcols, x_shape, k=3):
    N, C, H, W = x_shape
    oh, ow = H - k + 1, W - k + 1
    dcols_r = dcols.reshape(N, oh, ow, C, k, k).transpose(0, 3, 4, 5, 1, 2)
    dx = np.zeros(x_shape, dtype=np.float32)
    for ky in range(k):
        for kx in range(k):
            dx[:, :, ky:ky+oh, kx:kx+ow] += dcols_r[:, :, ky, kx, :, :]
    return dx

def maxpool2x2_forward(x):
    N, C, H, W = x.shape
    H2, W2 = (H // 2) * 2, (W // 2) * 2
    xc = x[:, :, :H2, :W2].reshape(N, C, H2 // 2, 2, W2 // 2, 2)
    out = xc.max(axis=(3, 5))
    return out, (x.shape, H2, W2, xc, out)

def maxpool2x2_backward(dout, cache):
    x_shape, H2, W2, xc, out = cache
    mask = (xc == out[:, :, :, None, :, None])
    # normalize if ties
    mask = mask / np.maximum(mask.sum(axis=(3, 5), keepdims=True), 1)
    dxc = dout[:, :, :, None, :, None] * mask
    dx = np.zeros(x_shape, dtype=np.float32)
    dx[:, :, :H2, :W2] = dxc.reshape(x_shape[0], x_shape[1], H2, W2)
    return dx

class ConvNet:
    def __init__(self, seed=42):
        rng = np.random.default_rng(seed)
        # Conv1: 1 -> 16, 3x3
        self.w1 = (rng.normal(0, np.sqrt(2.0 / 9.0), (16, 9))).astype(np.float32)
        self.b1 = np.zeros(16, dtype=np.float32)
        # Conv2: 16 -> 32, 3x3 (144)
        self.w2 = (rng.normal(0, np.sqrt(2.0 / 144.0), (32, 144))).astype(np.float32)
        self.b2 = np.zeros(32, dtype=np.float32)
        # Dense1: 800 -> 64
        self.w3 = (rng.normal(0, np.sqrt(2.0 / 800.0), (800, 64))).astype(np.float32)
        self.b3 = np.zeros(64, dtype=np.float32)
        # Dense2: 64 -> 9
        self.w4 = (rng.normal(0, np.sqrt(2.0 / 64.0), (64, 9))).astype(np.float32)
        self.b4 = np.zeros(9, dtype=np.float32)

        self.params = ["w1", "b1", "w2", "b2", "w3", "b3", "w4", "b4"]
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.t = 0

    def forward(self, x, train=False, rng=None):
        N = x.shape[0]
        # Conv1: (N,1,28,28) -> (N,16,26,26)
        c1_cols = im2col(x, 3)
        c1_lin = c1_cols @ self.w1.T + self.b1
        c1_map = c1_lin.reshape(N, 26, 26, 16).transpose(0, 3, 1, 2)
        a1 = np.maximum(c1_map, 0.0)
        p1, p1_cache = maxpool2x2_forward(a1)  # (N, 16, 13, 13)

        # Conv2: (N,16,13,13) -> (N,32,11,11)
        c2_cols = im2col(p1, 3)
        c2_lin = c2_cols @ self.w2.T + self.b2
        c2_map = c2_lin.reshape(N, 11, 11, 32).transpose(0, 3, 1, 2)
        a2 = np.maximum(c2_map, 0.0)
        p2, p2_cache = maxpool2x2_forward(a2)  # (N, 32, 5, 5)

        flat = p2.reshape(N, 800)
        h1_lin = flat @ self.w3 + self.b3
        h1 = np.maximum(h1_lin, 0.0)

        drop_mask = None
        if train:
            drop_mask = (rng.random(h1.shape) > 0.2).astype(np.float32) / 0.8
            h1 = h1 * drop_mask

        logits = h1 @ self.w4 + self.b4
        logits_shift = logits - logits.max(axis=1, keepdims=True)
        exp_l = np.exp(logits_shift)
        probs = exp_l / exp_l.sum(axis=1, keepdims=True)

        cache = (x.shape, c1_cols, c1_map, p1, p1_cache, c2_cols, c2_map, p2, p2_cache, flat, h1_lin, h1, drop_mask, probs)
        return probs, cache

    def step(self, grads, lr=1e-3, wd=1e-4):
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in self.params:
            p = getattr(self, k)
            g = grads[k]
            if k.startswith("w"):
                g = g + wd * p
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * (g * g)
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            setattr(self, k, p - lr * mh / (np.sqrt(vh) + eps))

    def backward(self, y, cache):
        (x_shape, c1_cols, c1_map, p1, p1_cache, c2_cols, c2_map, p2, p2_cache, flat, h1_lin, h1, drop_mask, probs) = cache
        N = x_shape[0]
        dlogits = probs.copy()
        dlogits[np.arange(N), y] -= 1.0
        dlogits /= N

        gw4 = h1.T @ dlogits
        gb4 = dlogits.sum(axis=0)
        dh1 = dlogits @ self.w4.T
        if drop_mask is not None:
            dh1 *= drop_mask
        dh1_lin = dh1 * (h1_lin > 0)

        gw3 = flat.T @ dh1_lin
        gb3 = dh1_lin.sum(axis=0)
        dflat = dh1_lin @ self.w3.T

        dp2 = dflat.reshape(N, 32, 5, 5)
        da2 = maxpool2x2_backward(dp2, p2_cache)
        dc2_map = da2 * (c2_map > 0)
        dc2_lin = dc2_map.transpose(0, 2, 3, 1).reshape(N * 11 * 11, 32)
        gw2 = dc2_lin.T @ c2_cols
        gb2 = dc2_lin.sum(axis=0)
        dc2_cols = dc2_lin @ self.w2
        dp1 = col2im(dc2_cols, p1.shape, 3)

        da1 = maxpool2x2_backward(dp1, p1_cache)
        dc1_map = da1 * (c1_map > 0)
        dc1_lin = dc1_map.transpose(0, 2, 3, 1).reshape(N * 26 * 26, 16)
        gw1 = dc1_lin.T @ c1_cols
        gb1 = dc1_lin.sum(axis=0)

        return {"w1": gw1, "b1": gb1, "w2": gw2, "b2": gb2, "w3": gw3, "b3": gb3, "w4": gw4, "b4": gb4}

def main():
    t0 = time.time()
    fonts = collect_fonts()
    print(f"Found {len(fonts)} valid fonts")
    rng = random.Random(1234)
    np_rng = np.random.default_rng(1234)
    shuffled = fonts[:]
    rng.shuffle(shuffled)
    split = int(len(shuffled) * 0.82)
    train_fonts = shuffled[:split]
    val_fonts = shuffled[split:]
    print(f"Train fonts: {len(train_fonts)}, Val fonts (unseen): {len(val_fonts)}")
    print("Sample val fonts:", [os.path.basename(f) for f in val_fonts[:6]])

    # Build dataset
    n_train = 18000
    n_val = 2700
    print("Generating synthetic newspaper digit dataset...")
    X_train = np.zeros((n_train, 1, 28, 28), dtype=np.float32)
    y_train = np.zeros(n_train, dtype=np.int64)
    for i in range(n_train):
        f = train_fonts[i % len(train_fonts)]
        d = (i % 9) + 1
        X_train[i, 0] = render_sample(f, d, rng)
        y_train[i] = d - 1

    X_val = np.zeros((n_val, 1, 28, 28), dtype=np.float32)
    y_val = np.zeros(n_val, dtype=np.int64)
    for i in range(n_val):
        f = val_fonts[i % len(val_fonts)]
        d = (i % 9) + 1
        X_val[i, 0] = render_sample(f, d, rng)
        y_val[i] = d - 1

    print(f"Dataset ready in {time.time() - t0:.1f}s")

    net = ConvNet(seed=42)
    batch_size = 128
    best_val_acc = 0.0
    best_weights = None

    for epoch in range(1, 15):
        perm = np_rng.permutation(n_train)
        lr = 1.5e-3 if epoch <= 8 else (6e-4 if epoch <= 12 else 2e-4)
        total_loss = 0.0
        for start in range(0, n_train, batch_size):
            idx = perm[start:start+batch_size]
            xb = X_train[idx]
            yb = y_train[idx]
            probs, cache = net.forward(xb, train=True, rng=np_rng)
            total_loss += -np.log(np.maximum(probs[np.arange(len(yb)), yb], 1e-7)).sum()
            grads = net.backward(yb, cache)
            net.step(grads, lr=lr, wd=2e-4)

        val_probs, _ = net.forward(X_val, train=False)
        val_pred = val_probs.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        tr_probs, _ = net.forward(X_train[:1500], train=False)
        tr_acc = (tr_probs.argmax(axis=1) == y_train[:1500]).mean()
        print(f"Epoch {epoch:2d} | loss {total_loss/n_train:.4f} | tr_acc {tr_acc*100:.2f}% | unseen_val_acc {val_acc*100:.2f}%")
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_weights = {k: getattr(net, k).copy() for k in net.params}

    print(f"Best unseen-font val accuracy: {best_val_acc*100:.2f}%")
    # Export binary weights
    out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "src-tauri", "src", "digit_cnn.bin")
    with open(out_path, "wb") as f:
        for k in net.params:
            arr = best_weights[k].astype("<f4")
            f.write(arr.tobytes())
    print(f"Saved weights to {out_path} ({os.path.getsize(out_path)} bytes)")

if __name__ == "__main__":
    main()
