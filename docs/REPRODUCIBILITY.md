# Reproducing the numerical results

Start in the folder containing [README.md](../README.md). Commands use Python on the local machine and work offline after dependency installation. Keep filename case and the supplied directory structure. Use a new working copy for each replay.

## 1. Read the key results

```bash
python -B examples/key_results.py
```

This standard-library example reads the text tables. It calculates the two P1 reductions, the energy share in Eq. (16), the A–D outcomes and the P1 target series. The full [data dictionary](VARIABLES.md) includes directions, units, normalizations and missing-value conventions.

## 2. Check the files and calculations

```bash
python -m pip install numpy
python -B validate_archive.py
```

Run with assertions enabled. The validator checks [SHA-256 digests](../SHA256SUMS.txt), array labels, phase conservation, protected surfaces, the matched geometry conditions, two energy balances, budgets and selected numerical bounds. It calls [Data/verify.py](../Data/verify.py). An edited release file may cause a checksum failure. Use a fresh checkout to identify local changes. Extra output files are ignored.

Open the arrays with NumPy in Python, from the repository root.

```python
import numpy as np

with np.load("Data/Specimens.npz", allow_pickle=False) as data:
    original = data["Parker1"]
    high = data["Parker1_Z_high"]
    low = data["Parker1_Z_low"]
    assert np.array_equal(high[original == 0], low[original == 0])
    for design in (high, low):
        print(np.count_nonzero((original > 0) & (design == 0)))
```

The output is 24 for each design. Arrays use zero-based `z, y, x` coordinates. [Origins.csv](../Data/Origins.csv) identifies each source and the checksum scope. The DRP-317 hashes refer to extracted strips of the raw volumes.

## 3. Rebuild the figures

The reference environment used Windows, 64-bit CPython 3.14.0, NumPy 2.5.2, SciPy 1.18.1, pandas 3.0.5, Matplotlib 3.11.1 and Pillow 12.3.0. The [requirements file](../requirements.txt) pins that combination. Install in a virtual environment. Other Python versions may need compatible package versions.

```bash
python -m pip install -r requirements.txt
python -B Data/Figures.py
```

This writes six figures in PDF, PNG and JPEG to `Data/fig/`, replacing earlier output there. The plots use the Agg backend. Font substitution for Arial can affect spacing. The four reference PNGs in [docs/figures](figures/) are separate from the output folder.

## 4. Extract the solver inputs

```bash
python -B Data/Code/run.py inputs --inputs-only
```

This step needs only NumPy. It writes six NPZ files containing two windows each. The `inputs` directory must not already exist. The full replay stages its own inputs, so this step is optional.

## 5. Repeat the main numerical study

Use a CUDA-enabled [PyTorch installation](https://pytorch.org/get-started/locally/) compatible with your GPU, driver and Python. The reference run used PyTorch 2.13.0+cu130, an NVIDIA GeForce RTX 5070, CUDA graphs, double precision, `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`. PyTorch is installed separately.

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -B Data/Code/run.py replay
python -B compare_replay.py replay
```

Check that the availability test returns `True` before starting the solver. Supply a new output directory. If interrupted, use a different directory name in both commands. Launch [run.py](../Data/Code/run.py) from the root. Its modules depend on intermediate files written in a specific order.

The [comparison script](../compare_replay.py) joins 14 groups of records by identifier. It requires exact matches for discrete choices and voxel labels. For selected continuous quantities it uses absolute and relative tolerances of `1e-8`. It omits timing and solver diagnostics. Sparse solves and tie-breaking can vary across platforms.

| Study | Reproduction path |
| --- | --- |
| Matched designs and Eq. (16) | Recompute native and refined pairs, displacement differences and retained energy integrals. |
| Inverse design | Recompute ordered searches, A–D comparisons, regional screens, higher targets and reversible schedules. |
| Additional checks | Inspect the archived records for synthetic enumeration, cross-solver tests, further mesh subdivision, material, boundary and embedding studies. |
| Full source images | Retrieve from the cited repositories if needed. Acquisition and original window selection are outside the replay. |

[File inventory](FILES.csv) · [Solver modules](../Data/Code/README.md) · [Data sources](../LICENSE.md)
