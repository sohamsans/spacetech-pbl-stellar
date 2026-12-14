# SpaceTech PBL — Taichi GPU Stellar Evolution & N-Body Physics

## Problem Statement
Simulating stellar evolution and gravitational N-body / radiation physics at interactive frame rates requires massively parallel GPU compute. **SpaceTech PBL** implements a Taichi CUDA physics engine paired with web-based interactive visualizations.

## Technical Architecture & Physics
- **GPU Compute (`stellar_evolution_3dgs.py`, `cinematic_stellar.py`):** Uses `taichi` (`ti.init(arch=ti.cuda)`) for parallelized astrophysical constants, gravitational dynamics, and 3D Gaussian-splat / particle rendering.
- **Web Frontends:** Deployed on Netlify (`spacetech-pbl-sans.netlify.app`, `stellar-engine-sans.netlify.app`).

## Exact Tech Stack
- **Simulation:** Python, Taichi (`ti.cuda`), NumPy, ImGui
- **Web:** Netlify static hosting

## Setup & Run
```bash
python stellar_evolution_3dgs.py
```

## Screenshots / Plots
- *Placeholder:* `docs/plots/stellar_evolution_render.png`
