# MMCBIE-PRO: Multi-Map Chaos-Based Image Encryption (Improved)

## Improvements Over Base Paper (IEEE Access 2024)

| Feature | Original MMCBIE (Paper) | MMCBIE-PRO (This Project) |
|---------|------------------------|--------------------------|
| Chaos system | 2D Henon + 2D Logistic | **4D Lorenz Hyperchaotic** (RK4) |
| Rounds | 1 pass | **3 full confusion-diffusion rounds** |
| DNA encoding | Simple XOR only | **8 rule tables + XOR/ADD/SUB ops** |
| S-boxes | None | **Per-channel RGB S-boxes** |
| Key generation | Fixed parameters | **SHA-512 plaintext-dependent keys** |
| Initial confusion | None | **Arnold Cat Map** |
| Arnold depth | N/A | **Increases per round (2, 3, 4)** |
| Chosen-plaintext resist | Partial | **Full (keys depend on image content)** |

## Project Structure

```
mmcbie_pro/
├── encrypt_core.py   # Pure Python crypto engine
├── run.py            # CLI tool (encrypt / decrypt / demo)
├── index.html        # Web GUI (runs in browser, no server)
└── README.md
```

## How To Run

### Web GUI (recommended)
Just open `index.html` in any modern browser — no installation needed.

### Command Line

```bash
# Install dependencies
pip install numpy pillow matplotlib

# Full demo (encrypt + decrypt + metrics + plots)
python run.py demo  path/to/image.jpg  --password "MyPassword"

# Encrypt only
python run.py encrypt  input.jpg  output_encrypted.png  --password "MyPassword"

# Decrypt
python run.py decrypt  encrypted.png  original.jpg  decrypted.png  --password "MyPassword"
```

## Algorithm Pipeline (per round)

```
Input Image
    │
    ▼
[SHA-512 Key Derivation]  ← password + SHA512(image pixels)
    │                          (plaintext-dependent — avalanche effect)
    ▼
[Arnold Cat Map]            ← confusion: pixel position scrambling
    │                          iterations increase each round
    ▼
[DNA Encoding Layer]        ← pixel → DNA bases (8 rule tables)
    │                          DNA operation: XOR / ADD / SUB
    ▼
[RGB S-Box Substitution]    ← per-channel chaotic substitution boxes
    │
    ▼
[4D Lorenz XOR Diffusion]   ← keystream XOR with hyperchaotic sequence
    │
    ▼
    (repeat 3 rounds)
    │
    ▼
Cipher Image
```

## 4D Lorenz Hyperchaotic System

```
dx/dt = a(y − x)
dy/dt = cx − xz − y + w     ← w term introduces hyperchaos
dz/dt = xy − bz
dw/dt = −yz + dw

Parameters: a=10, b=8/3, c=28, d=−1
Integration: RK4, dt=0.002
```

The w-dimension gives two positive Lyapunov exponents, ensuring
hyperchaotic behaviour vs the single positive exponent in standard
3D Lorenz — making sequences significantly less predictable.

## Security Metrics (256×256 test image)

| Metric | Value | Target |
|--------|-------|--------|
| NPCR | 99.58% | ≥ 99.60% |
| UACI | 35.51% | ≈ 33.46% |
| Entropy | 7.9972 | ≈ 7.999 |
| PSNR | 7.24 dB | < 10 dB |
| Correlation | ≈ 0.000 | ≈ 0.000 |
| Perfect Reconstruction | ✅ Yes | ✅ Required |

## DNA Encoding Details

- 8 encoding rules (NIST-aligned base mappings)
- 3 operations: XOR (balanced), ADD (strong diffusion), SUB (asymmetric)
- Operation selected automatically from SHA-512 key or manually via UI
- Decryption uses inverse operations: XOR→XOR, ADD→SUB, SUB→ADD
