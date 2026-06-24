"""
run.py — Command-line interface for MMCBIE-PRO
Usage:
    python run.py encrypt  <input.jpg>  <output.png>  [--password mypassword]
    python run.py decrypt  <enc.png>    <orig.jpg>    <out.png>  [--password mypassword]
    python run.py demo     <input.jpg>                [--password mypassword]
"""

import sys, os, time, argparse, json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from encrypt_core import (encrypt_image, decrypt_image, compute_metrics,
                           lorenz4d_sequence)


# ──────────────────────────────────────────────────────────────
def load_image(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.uint8)


def save_image(arr: np.ndarray, path: str):
    Image.fromarray(arr.astype(np.uint8), "RGB").save(path)


# ──────────────────────────────────────────────────────────────
def plot_histograms(orig, enc, out_path):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    colors = ['red', 'green', 'blue']
    labels = ['R', 'G', 'B']

    for i, (col, lbl) in enumerate(zip(colors, labels)):
        axes[0, i].hist(orig[:,:,i].flatten(), bins=256,
                        color=col, alpha=0.8, density=True)
        axes[0, i].set_title(f'Original — {lbl} channel')
        axes[0, i].set_xlim(0, 255)
        axes[0, i].set_ylabel('Density')

        axes[1, i].hist(enc[:,:,i].flatten(), bins=256,
                        color=col, alpha=0.8, density=True)
        axes[1, i].set_title(f'Encrypted — {lbl} channel')
        axes[1, i].set_xlim(0, 255)
        axes[1, i].set_ylabel('Density')

    plt.suptitle('RGB Histogram Analysis — MMCBIE-PRO', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Histogram saved → {out_path}")


def plot_chaos_trajectory(out_path):
    """Visualise 4D Lorenz attractor (x vs z projection)."""
    n = 5000
    from encrypt_core import lorenz4d_sequence
    # We need x and z — run the system and grab both components
    x0, y0, z0, w0 = 0.1, 0.2, 0.3, 0.1
    a, b, c, d = 10.0, 8/3, 28.0, -1.0
    dt = 0.002
    x, y, z, w = x0, y0, z0, w0
    xs, zs = [], []
    for _ in range(n + 500):
        k1 = (a*(y-x), c*x-x*z-y+w, x*y-b*z, -y*z+d*w)
        k2 = (a*((y+dt/2*k1[1])-(x+dt/2*k1[0])),
              c*(x+dt/2*k1[0])-(x+dt/2*k1[0])*(z+dt/2*k1[2])-(y+dt/2*k1[1])+w+dt/2*k1[3],
              (x+dt/2*k1[0])*(y+dt/2*k1[1])-b*(z+dt/2*k1[2]),
              -(y+dt/2*k1[1])*(z+dt/2*k1[2])+d*(w+dt/2*k1[3]))
        x += dt/6*(k1[0]+2*k2[0]+k1[0])
        y += dt/6*(k1[1]+2*k2[1]+k1[1])
        z += dt/6*(k1[2]+2*k2[2]+k1[2])
        w += dt/6*(k1[3]+2*k2[3]+k1[3])
        xs.append(x); zs.append(z)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(xs[500:], zs[500:], s=0.2, c='royalblue', alpha=0.5)
    ax.set_title('4D Lorenz Hyperchaotic Attractor  (X–Z Projection)', fontweight='bold')
    ax.set_xlabel('X'); ax.set_ylabel('Z')
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Attractor plot saved → {out_path}")


def print_metrics(m: dict):
    print("\n  ┌─────────────────────────────────────────┐")
    print("  │          Security Metrics                │")
    print("  ├────────────────────────┬────────────────┤")
    for k, v in m.items():
        print(f"  │  {k:<22} │  {str(v):<13} │")
    print("  └────────────────────────┴────────────────┘")


# ──────────────────────────────────────────────────────────────
def cmd_demo(args):
    print("\n=== MMCBIE-PRO  Full Demo ===\n")
    img = load_image(args.input)
    print(f"  Image loaded: {img.shape}  ({args.input})")

    # --- Encrypt ---
    print("\n[1] Encrypting …")
    t0 = time.time()
    enc, meta = encrypt_image(img, args.password)
    t_enc = time.time() - t0
    print(f"  Done in {t_enc:.3f}s")

    enc_path = args.input.rsplit('.', 1)[0] + "_encrypted.png"
    save_image(enc, enc_path)
    print(f"  Encrypted image saved → {enc_path}")

    # --- Metrics ---
    m = compute_metrics(img, enc)
    print_metrics(m)

    # --- Decrypt ---
    print("\n[2] Decrypting …")
    t0 = time.time()
    dec = decrypt_image(enc, args.password, img)
    t_dec = time.time() - t0
    print(f"  Done in {t_dec:.3f}s")

    dec_path = args.input.rsplit('.', 1)[0] + "_decrypted.png"
    save_image(dec, dec_path)
    print(f"  Decrypted image saved → {dec_path}")

    # --- Verify ---
    if np.array_equal(img, dec):
        print("\n  ✅  Perfect reconstruction — decrypted == original")
    else:
        diff = np.abs(img.astype(int) - dec.astype(int))
        print(f"\n  ⚠️  Max diff pixel: {diff.max()}")

    # --- Plots ---
    hist_path = args.input.rsplit('.', 1)[0] + "_histogram.png"
    attr_path = args.input.rsplit('.', 1)[0] + "_attractor.png"
    plot_histograms(img, enc, hist_path)
    plot_chaos_trajectory(attr_path)

    # Save report
    report = {
        "metrics": m,
        "enc_time_s": round(t_enc, 4),
        "dec_time_s": round(t_dec, 4),
        "rounds": 3,
        "algorithm": "MMCBIE-PRO (4D Lorenz + Arnold + DNA + S-box)"
    }
    rpath = args.input.rsplit('.', 1)[0] + "_report.json"
    with open(rpath, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\n  Report saved → {rpath}")
    print("\n=== Demo complete ===\n")


# ──────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description="MMCBIE-PRO Image Encryption")
    sub = p.add_subparsers(dest='cmd')

    d = sub.add_parser('demo')
    d.add_argument('input')
    d.add_argument('--password', default='secure_password_123')

    e = sub.add_parser('encrypt')
    e.add_argument('input')
    e.add_argument('output')
    e.add_argument('--password', default='secure_password_123')

    dc = sub.add_parser('decrypt')
    dc.add_argument('enc')
    dc.add_argument('original')
    dc.add_argument('output')
    dc.add_argument('--password', default='secure_password_123')

    args = p.parse_args()

    if args.cmd == 'demo':
        cmd_demo(args)
    elif args.cmd == 'encrypt':
        img = load_image(args.input)
        enc, _ = encrypt_image(img, args.password)
        save_image(enc, args.output)
        m = compute_metrics(img, enc)
        print_metrics(m)
    elif args.cmd == 'decrypt':
        enc  = load_image(args.enc)
        orig = load_image(args.original)
        dec  = decrypt_image(enc, args.password, orig)
        save_image(dec, args.output)
        print("Decryption complete →", args.output)
    else:
        p.print_help()


if __name__ == '__main__':
    main()
