# ANJ-1

**Organization:** I&Others  
**Model Series:** `ANJ-1` (`ANJ-1-Base`, `ANJ-1-Instruct`, `ANJ-1-Karar`)  
**Scale:** ~50M parameters (matched across experiments)  
**Primary Language:** Turkish (`tr`)  
**License:** `MITNC-1.0` (`LicenseRef-MITNC-1.0`)

## Overview

ANJ-1 is a from-scratch ~50M-parameter Turkish language model research repository comparing:

1. `classic_ar`: Standard causal Transformer baseline.
2. `block_mdlm`: Block Diffusion / Masked Diffusion Language Model (`block_size=32`).
3. **WFC + Backtracking Solver**: Training-free entropy-ordered Wave Function Collapse decoding with contradiction re-masking.
4. Experimental internal layers inside `block_mdlm`:
   - `complex_phase`: Paired `bf16` real/imaginary linear projections.
   - `tucker_3d`: Factorized bilinear / Tucker-decomposed 3D interaction layers.

## Setup

```bash
uv venv
uv pip install -e .
python scripts/check_env.py
pytest
```

## License

Licensed under [MITNC-1.0](LICENSE). Copyright (c) 2026 I&Others.
