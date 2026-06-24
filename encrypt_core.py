"""
MMCBIE-PRO: Multi-Map Chaos-Based Image Encryption (Improved)
=============================================================
Improvements over paper (MMCBIE, IEEE Access 2024):
  1. 4D Lorenz-based Hyperchaotic system (vs 2D Henon + 2D Logistic)
  2. Three full confusion-diffusion rounds (vs single pass)
  3. DNA encoding with 8 rule tables + XOR / ADD / SUB operations
  4. Per-channel RGB S-boxes generated from hyperchaotic sequences
  5. SHA-512 plaintext-dependent key generation (avalanche effect)
  6. Arnold Cat Map for initial pixel scrambling
  7. Full decryption with perfect reconstruction

IoT concern addressed: lightweight 4D system uses only float arithmetic,
no matrix inversion, no heavy library dependencies.
"""

from __future__ import annotations
import hashlib, time
import numpy as np
from PIL import Image
import io, json, base64


# ──────────────────────────────────────────────────────────────
# 1.  4D LORENZ HYPERCHAOTIC SYSTEM
# ──────────────────────────────────────────────────────────────
def lorenz4d_sequence(x0: float, y0: float, z0: float, w0: float,
                      n: int, skip: int = 500) -> np.ndarray:
    """
    4D Lorenz hyperchaotic map (extends standard 3D Lorenz).
    dx/dt = a(y-x)
    dy/dt = cx - xz - y + w       ← w adds hyperchaos
    dz/dt = xy - bz
    dw/dt = -yz + dw
    Discretised with RK4, dt=0.002
    Returns flat array of (4*(n+skip)) floats normalised to [0,1).
    """
    a, b, c, d = 10.0, 8/3, 28.0, -1.0
    dt = 0.002
    x, y, z, w = x0, y0, z0, w0
    out = np.empty(n + skip, dtype=np.float64)

    for i in range(n + skip):
        # RK4
        def f(x,y,z,w):
            dx = a*(y-x)
            dy = c*x - x*z - y + w
            dz = x*y - b*z
            dw = -y*z + d*w
            return dx, dy, dz, dw

        k1 = f(x,y,z,w)
        k2 = f(x+dt/2*k1[0], y+dt/2*k1[1], z+dt/2*k1[2], w+dt/2*k1[3])
        k3 = f(x+dt/2*k2[0], y+dt/2*k2[1], z+dt/2*k2[2], w+dt/2*k2[3])
        k4 = f(x+dt*k3[0],   y+dt*k3[1],   z+dt*k3[2],   w+dt*k3[3])

        x += dt/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0])
        y += dt/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
        z += dt/6*(k1[2]+2*k2[2]+2*k3[2]+k4[2])
        w += dt/6*(k1[3]+2*k2[3]+2*k3[3]+k4[3])
        out[i] = x         # use x-component

    raw = out[skip:]       # discard transients
    # Normalise to [0,1) using modular stretch
    raw = (raw - raw.min()) / (raw.max() - raw.min() + 1e-12)
    return raw


# ──────────────────────────────────────────────────────────────
# 2.  KEY DERIVATION  (plaintext-dependent, SHA-512)
# ──────────────────────────────────────────────────────────────
def derive_keys(image_array: np.ndarray, password: str) -> dict:
    """
    Derive all sub-keys from password + image hash.
    This ensures key avalanche: 1-bit pixel change → completely
    different keys (prevents chosen-plaintext attacks on MMCBIE).
    """
    img_hash = hashlib.sha512(image_array.tobytes()).hexdigest()
    combined = (password + img_hash).encode()
    master   = hashlib.sha512(combined).digest()   # 64 bytes

    # Slice into sub-keys
    def to_float(b, lo=0.05, hi=0.95):
        val = int.from_bytes(b, 'big') / (2**(len(b)*8))
        return lo + val * (hi - lo)

    keys = {
        "x0": to_float(master[0:8]),
        "y0": to_float(master[8:16]),
        "z0": to_float(master[16:24]),
        "w0": to_float(master[24:32]),
        # 2nd set for round-2 & round-3
        "x1": to_float(master[32:40]),
        "y1": to_float(master[40:48]),
        "z1": to_float(master[48:56]),
        "w1": to_float(master[56:64]),
        # S-box seeds
        "sbox_r": int.from_bytes(master[0:4], 'big'),
        "sbox_g": int.from_bytes(master[16:20], 'big'),
        "sbox_b": int.from_bytes(master[32:36], 'big'),
        # DNA rule selector
        "dna_rule": int.from_bytes(master[4:8], 'big') % 8,
        "dna_op":   int.from_bytes(master[8:12], 'big') % 3,  # 0=XOR 1=ADD 2=SUB
    }
    return keys


# ──────────────────────────────────────────────────────────────
# 3.  ARNOLD CAT MAP  (pixel permutation / confusion)
# ──────────────────────────────────────────────────────────────
def arnold_cat_map(channel: np.ndarray, rounds: int = 3) -> np.ndarray:
    """
    Arnold's cat map on a 2D channel (grayscale plane).
    (x', y') = (x+y, x+2y) mod N
    """
    N = channel.shape[0]
    # Pad to square if needed
    padded = False
    orig_shape = channel.shape
    if channel.shape[0] != channel.shape[1]:
        size = max(channel.shape)
        tmp = np.zeros((size, size), dtype=channel.dtype)
        tmp[:channel.shape[0], :channel.shape[1]] = channel
        channel = tmp
        N = size
        padded = True

    out = channel.copy()
    for _ in range(rounds):
        new = np.zeros_like(out)
        for y in range(N):
            for x in range(N):
                nx = (x + y) % N
                ny = (x + 2*y) % N
                new[ny, nx] = out[y, x]
        out = new

    if padded:
        out = out[:orig_shape[0], :orig_shape[1]]
    return out


def arnold_cat_map_fast(channel: np.ndarray, rounds: int = 3) -> np.ndarray:
    """Vectorised Arnold Cat Map (fast)."""
    N_r, N_c = channel.shape
    N = min(N_r, N_c)    # use min dimension for index grid
    out = channel.copy()

    for _ in range(rounds):
        new = np.zeros_like(out)
        ys, xs = np.meshgrid(np.arange(N_r), np.arange(N_c), indexing='ij')
        # Map only the square sub-block
        sq_y = ys[:N, :N]
        sq_x = xs[:N, :N]
        nx = (sq_x + sq_y) % N
        ny = (sq_x + 2*sq_y) % N
        new[ny, nx] = out[:N, :N][sq_y, sq_x]
        # carry remainder rows/cols unchanged
        new[N:, :] = out[N:, :]
        new[:, N:] = out[:, N:]
        out = new

    return out


def arnold_inv_fast(channel: np.ndarray, rounds: int = 3) -> np.ndarray:
    """Inverse Arnold Cat Map."""
    N_r, N_c = channel.shape
    N = min(N_r, N_c)
    out = channel.copy()

    for _ in range(rounds):
        new = np.zeros_like(out)
        ys, xs = np.meshgrid(np.arange(N_r), np.arange(N_c), indexing='ij')
        sq_y = ys[:N, :N]
        sq_x = xs[:N, :N]
        nx = (sq_x + sq_y) % N
        ny = (sq_x + 2*sq_y) % N
        new[:N, :N][sq_y, sq_x] = out[ny, nx]
        new[N:, :] = out[N:, :]
        new[:, N:] = out[:, N:]
        out = new

    return out


# ──────────────────────────────────────────────────────────────
# 4.  DNA ENCODING  (8 rules + XOR / ADD / SUB)
# ──────────────────────────────────────────────────────────────

# 8 DNA encoding rules (each maps 2-bit pairs to bases)
DNA_RULES = [
    {"00":"A","01":"C","10":"G","11":"T"},  # Rule 1
    {"00":"A","01":"G","10":"C","11":"T"},  # Rule 2
    {"00":"T","01":"C","10":"G","11":"A"},  # Rule 3
    {"00":"T","01":"G","10":"C","11":"A"},  # Rule 4
    {"00":"C","01":"A","10":"T","11":"G"},  # Rule 5
    {"00":"C","01":"T","10":"A","11":"G"},  # Rule 6
    {"00":"G","01":"A","10":"T","11":"C"},  # Rule 7
    {"00":"G","01":"T","10":"A","11":"C"},  # Rule 8
]

def _make_rev(rule_idx):
    return {v: k for k, v in DNA_RULES[rule_idx].items()}

REV_RULES = [_make_rev(i) for i in range(8)]

BASES = ["A","C","G","T"]
BASE_IDX = {b: i for i, b in enumerate(BASES)}

# XOR / ADD / SUB tables for DNA bases
DNA_XOR = {
    ("A","A"):"A",("A","C"):"C",("A","G"):"G",("A","T"):"T",
    ("C","A"):"C",("C","C"):"A",("C","G"):"T",("C","T"):"G",
    ("G","A"):"G",("G","C"):"T",("G","G"):"A",("G","T"):"C",
    ("T","A"):"T",("T","C"):"G",("T","G"):"C",("T","T"):"A",
}
DNA_ADD = {
    ("A","A"):"A",("A","C"):"C",("A","G"):"G",("A","T"):"T",
    ("C","A"):"C",("C","C"):"G",("C","G"):"T",("C","T"):"A",
    ("G","A"):"G",("G","C"):"T",("G","G"):"A",("G","T"):"C",
    ("T","A"):"T",("T","C"):"A",("T","G"):"C",("T","T"):"G",
}
DNA_SUB = {
    ("A","A"):"A",("A","C"):"T",("A","G"):"G",("A","T"):"C",
    ("C","A"):"C",("C","C"):"A",("C","G"):"T",("C","T"):"G",
    ("G","A"):"G",("G","C"):"C",("G","G"):"A",("G","T"):"T",
    ("T","A"):"T",("T","C"):"G",("T","G"):"C",("T","T"):"A",
}
DNA_OPS = [DNA_XOR, DNA_ADD, DNA_SUB]


def pixel_to_dna(pixel: int, rule: int) -> list:
    """Convert pixel value 0-255 to 4 DNA bases using rule."""
    b = format(pixel, '08b')
    return [DNA_RULES[rule][b[i:i+2]] for i in range(0, 8, 2)]


def dna_to_pixel(bases: list, rule: int) -> int:
    """Convert 4 DNA bases back to pixel using rule."""
    bits = ''.join(REV_RULES[rule][b] for b in bases)
    return int(bits, 2)


def dna_operate(b1: list, b2: list, op: int) -> list:
    """Apply DNA operation (XOR/ADD/SUB) element-wise."""
    table = DNA_OPS[op]
    return [table[(a, b)] for a, b in zip(b1, b2)]


def apply_dna_layer(channel: np.ndarray, key_seq: np.ndarray,
                    rule: int, op: int) -> np.ndarray:
    """
    Full DNA encoding → operation → decoding on one colour channel.
    key_seq is normalised [0,1) array of same size as channel.
    """
    h, w = channel.shape
    key_pixels = (key_seq[:h*w] * 255).astype(np.uint8).reshape(h, w)
    result = np.zeros_like(channel)

    flat_ch  = channel.flatten()
    flat_key = key_pixels.flatten()

    out = []
    for p, k in zip(flat_ch, flat_key):
        d_p = pixel_to_dna(int(p), rule)
        d_k = pixel_to_dna(int(k), rule)
        d_r = dna_operate(d_p, d_k, op)
        out.append(dna_to_pixel(d_r, rule))

    return np.array(out, dtype=np.uint8).reshape(h, w)


# ──────────────────────────────────────────────────────────────
# 5.  RGB S-BOX  (substitution layer)
# ──────────────────────────────────────────────────────────────
def generate_sbox(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed % (2**32))
    sbox = np.arange(256, dtype=np.uint8)
    rng.shuffle(sbox)
    return sbox


def apply_sbox(channel: np.ndarray, sbox: np.ndarray) -> np.ndarray:
    return sbox[channel]


def apply_inv_sbox(channel: np.ndarray, sbox: np.ndarray) -> np.ndarray:
    inv = np.empty(256, dtype=np.uint8)
    for i, v in enumerate(sbox):
        inv[v] = i
    return inv[channel]


# ──────────────────────────────────────────────────────────────
# 6.  XOR DIFFUSION  (chaotic keystream XOR)
# ──────────────────────────────────────────────────────────────
def xor_diffuse(channel: np.ndarray, key_seq: np.ndarray) -> np.ndarray:
    h, w = channel.shape
    ks = (key_seq[:h*w] * 255).astype(np.uint8).reshape(h, w)
    return np.bitwise_xor(channel, ks)


# ──────────────────────────────────────────────────────────────
# 7.  ONE ENCRYPTION ROUND
# ──────────────────────────────────────────────────────────────
def one_round_encrypt(img: np.ndarray, seq: np.ndarray,
                      sbox_r, sbox_g, sbox_b,
                      rule: int, op: int,
                      arnold_iters: int = 2) -> np.ndarray:
    """
    Single round: Arnold → DNA → S-box → XOR diffusion
    """
    R, G, B = img[:,:,0], img[:,:,1], img[:,:,2]
    h, w = R.shape
    total = h * w

    # Split chaotic sequence into per-channel portions
    seq_r = seq[0        : total]
    seq_g = seq[total    : 2*total]
    seq_b = seq[2*total  : 3*total]
    seq_xr= seq[3*total  : 4*total]
    seq_xg= seq[4*total  : 5*total]
    seq_xb= seq[5*total  : 6*total]

    # Confusion: Arnold Cat Map
    R = arnold_cat_map_fast(R, arnold_iters)
    G = arnold_cat_map_fast(G, arnold_iters)
    B = arnold_cat_map_fast(B, arnold_iters)

    # Diffusion 1: DNA layer
    R = apply_dna_layer(R, seq_r, rule, op)
    G = apply_dna_layer(G, seq_g, rule, op)
    B = apply_dna_layer(B, seq_b, rule, op)

    # Substitution: S-box
    R = apply_sbox(R, sbox_r)
    G = apply_sbox(G, sbox_g)
    B = apply_sbox(B, sbox_b)

    # Diffusion 2: XOR with chaotic keystream
    R = xor_diffuse(R, seq_xr)
    G = xor_diffuse(G, seq_xg)
    B = xor_diffuse(B, seq_xb)

    return np.stack([R, G, B], axis=2)


def one_round_decrypt(img: np.ndarray, seq: np.ndarray,
                      sbox_r, sbox_g, sbox_b,
                      rule: int, op: int,
                      arnold_iters: int = 2) -> np.ndarray:
    R, G, B = img[:,:,0], img[:,:,1], img[:,:,2]
    h, w = R.shape
    total = h * w

    seq_r = seq[0        : total]
    seq_g = seq[total    : 2*total]
    seq_b = seq[2*total  : 3*total]
    seq_xr= seq[3*total  : 4*total]
    seq_xg= seq[4*total  : 5*total]
    seq_xb= seq[5*total  : 6*total]

    # Reverse XOR diffusion
    R = xor_diffuse(R, seq_xr)
    G = xor_diffuse(G, seq_xg)
    B = xor_diffuse(B, seq_xb)

    # Reverse S-box
    R = apply_inv_sbox(R, sbox_r)
    G = apply_inv_sbox(G, sbox_g)
    B = apply_inv_sbox(B, sbox_b)

    # Reverse DNA (XOR/ADD are self-inverse; SUB reverses with ADD)
    rev_op = {0: 0, 1: 2, 2: 1}[op]   # XOR→XOR, ADD→SUB, SUB→ADD
    R = apply_dna_layer(R, seq_r, rule, rev_op)
    G = apply_dna_layer(G, seq_g, rule, rev_op)
    B = apply_dna_layer(B, seq_b, rule, rev_op)

    # Reverse Arnold
    R = arnold_inv_fast(R, arnold_iters)
    G = arnold_inv_fast(G, arnold_iters)
    B = arnold_inv_fast(B, arnold_iters)

    return np.stack([R, G, B], axis=2)


# ──────────────────────────────────────────────────────────────
# 8.  MAIN ENCRYPT / DECRYPT  (3 rounds)
# ──────────────────────────────────────────────────────────────
ROUNDS = 3

def encrypt_image(img_array: np.ndarray, password: str) -> tuple[np.ndarray, dict]:
    """
    Full 3-round encryption.
    Returns (encrypted_array, metadata_dict).
    metadata contains only public parameters needed for decryption.
    """
    t0 = time.time()
    keys = derive_keys(img_array, password)
    h, w, _ = img_array.shape
    total = h * w
    need  = 6 * total * ROUNDS      # chaotic values needed

    # Generate hyperchaotic sequences (two sets, interleaved)
    seq_A = lorenz4d_sequence(keys["x0"], keys["y0"],
                              keys["z0"], keys["w0"], need)
    seq_B = lorenz4d_sequence(keys["x1"], keys["y1"],
                              keys["z1"], keys["w1"], need)

    sbox_r = generate_sbox(keys["sbox_r"])
    sbox_g = generate_sbox(keys["sbox_g"])
    sbox_b = generate_sbox(keys["sbox_b"])

    rule = int(keys["dna_rule"])
    op   = int(keys["dna_op"])

    enc = img_array.copy().astype(np.uint8)

    for rnd in range(ROUNDS):
        start = rnd * 6 * total
        seq = seq_A[start : start + 3*total]
        xseq= seq_B[start : start + 3*total]
        combined = np.concatenate([seq, xseq])   # 6*total
        enc = one_round_encrypt(enc, combined,
                                sbox_r, sbox_g, sbox_b,
                                rule, op,
                                arnold_iters=2+rnd)   # increasing Arnold depth

    elapsed = time.time() - t0
    meta = {
        "shape": list(img_array.shape),
        "rounds": ROUNDS,
        "enc_time": round(elapsed, 4),
    }
    return enc, meta


def decrypt_image(enc_array: np.ndarray, password: str,
                  orig_array_for_keys: np.ndarray) -> np.ndarray:
    """
    Full 3-round decryption.
    orig_array_for_keys: the ORIGINAL plaintext array (needed to
    regenerate the same plaintext-dependent keys).
    In a real system the user keeps the password; the server holds
    the original for key regen — or we store a key-file separately.
    """
    keys = derive_keys(orig_array_for_keys, password)
    h, w, _ = enc_array.shape
    total = h * w
    need  = 6 * total * ROUNDS

    seq_A = lorenz4d_sequence(keys["x0"], keys["y0"],
                              keys["z0"], keys["w0"], need)
    seq_B = lorenz4d_sequence(keys["x1"], keys["y1"],
                              keys["z1"], keys["w1"], need)

    sbox_r = generate_sbox(keys["sbox_r"])
    sbox_g = generate_sbox(keys["sbox_g"])
    sbox_b = generate_sbox(keys["sbox_b"])

    rule = int(keys["dna_rule"])
    op   = int(keys["dna_op"])

    dec = enc_array.copy().astype(np.uint8)

    # Decrypt in REVERSE round order
    for rnd in reversed(range(ROUNDS)):
        start = rnd * 6 * total
        seq = seq_A[start : start + 3*total]
        xseq= seq_B[start : start + 3*total]
        combined = np.concatenate([seq, xseq])
        dec = one_round_decrypt(dec, combined,
                                sbox_r, sbox_g, sbox_b,
                                rule, op,
                                arnold_iters=2+rnd)

    return dec


# ──────────────────────────────────────────────────────────────
# 9.  SECURITY METRICS
# ──────────────────────────────────────────────────────────────
def compute_metrics(original: np.ndarray, encrypted: np.ndarray) -> dict:
    orig = original.astype(np.float64)
    enc  = encrypted.astype(np.float64)

    # NPCR
    diff = (orig != enc).astype(np.float64)
    npcr = diff.mean() * 100

    # UACI
    uaci = (np.abs(orig - enc) / 255).mean() * 100

    # MSE & PSNR
    mse  = np.mean((orig - enc) ** 2)
    rmse = np.sqrt(mse)
    psnr = 10 * np.log10(255**2 / mse) if mse > 0 else float('inf')

    # Shannon Entropy (per channel average)
    entropy_vals = []
    for c in range(3):
        ch = encrypted[:,:,c].flatten()
        hist, _ = np.histogram(ch, bins=256, range=(0,255))
        hist = hist / hist.sum()
        ent = -np.sum(hist[hist>0] * np.log2(hist[hist>0]))
        entropy_vals.append(ent)
    entropy = float(np.mean(entropy_vals))

    # Correlation coefficient (adjacent horizontal pixels)
    def adj_corr(channel):
        x = channel[:, :-1].flatten().astype(np.float64)
        y = channel[:, 1: ].flatten().astype(np.float64)
        if x.std() == 0 or y.std() == 0:
            return 0.0
        return float(np.corrcoef(x, y)[0,1])

    corr = float(np.mean([adj_corr(encrypted[:,:,c]) for c in range(3)]))

    return {
        "NPCR (%)":    round(npcr, 4),
        "UACI (%)":    round(uaci, 4),
        "MSE":         round(float(mse), 2),
        "RMSE":        round(float(rmse), 4),
        "PSNR (dB)":   round(float(psnr), 4),
        "Entropy":     round(entropy, 4),
        "Correlation": round(corr, 6),
    }
