# Calculation sources

The primary evidence is in the parent directory. The included run.py driver stages the original cropped windows in a fresh directory. It is an optional numerical replay of the main cases, independent of the read-only checks in verify.py.

## Use

From this directory, run python run.py PATH_TO_NEW_DIRECTORY --inputs-only to extract the 12 original windows without running a solver. The path must be new. For a full main-case replay use python run.py ANOTHER_NEW_DIRECTORY with a CUDA-enabled installation of PyTorch, an NVIDIA GPU supporting CUDA graphs, NumPy, SciPy and pandas. The working precision is float64. This is a substantial computation. Use a separate local disk for its output. The archived CSV files provide the results used in the paper. Sparse solves and floating-point ties can depend on the platform.

## Mapping to the manuscript

* hex8.py provides element operators and a reference solver. base.py assembles the bonded-face stiffness matrix, solves the three original loads and implements geometric checks and the deletion bound. fields77.py returns the displacement field for a single direction.
* paired.py generates the Section 2.3 pairs. confirm77.py completes their two-element-per-edge checks. projection.py integrates the native displacement corrections. energy.py checks the refined net changes by direct energy integration on retained material.
* design.py generates fixed, feedback and screened searches. refine.py verifies the selected geometries. factorial.py reuses the contrast cases and computes the remaining A–D cases. targets.py handles the higher regional targets. evolve.py gives the separate reversible comparison.
* The driver starts from the archived windows and stops after these comparisons. Supplementary sensitivity studies, higher subdivisions and synthetic enumeration are represented by their archived results. It does not download images, repeat window selection or run all appendix calculations.

Source functions come from the original numerical study. Packaging consolidates imports and local paths, extracts functions and adds the driver. Original source hashes are listed in provenance.tsv. The source files are for calculation. Use the parent directory's verify.py for the rapid numerical audit without a GPU.
