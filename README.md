# Inverse design of directional stiffness in digital sandstone

**Where should solid be moved, and how much should be moved?** This repository contains the voxel models, finite element code and numerical results for *Inverse design of directional stiffness in digital sandstone by ordered voxel exchanges*. Each exchange moves one solid voxel into a pore while preserving porosity, phase fractions and loading surfaces.

[Check the results](#check-the-results) · [Reproduce the calculations](docs/REPRODUCIBILITY.md) · [Browse the data](Data/README.md) · [Look up a variable](docs/VARIABLES.md) · [Cite the work](#citation-and-reuse)

## Same pores, different stiffness

In two designs of the same Parker sandstone window, we filled **the same 24 pores** and matched the area of each mineral phase in every layer perpendicular to the load. Changing where we removed solid reduced the apparent Z modulus by **14.74% in one design and 0.53% in the other**.

![Figure 1. A slice of Parker P1 before and after two removal patterns, with layer counts and the resulting modulus reductions.](docs/figures/Fig1.png)

*Figure 1.* Orange marks removed solid and green marks filled pores. The slice shows six of the 24 removals. The bars at right compare the initial energy stored at the removal sites with the final modulus reduction. [Voxel labels](Data/Specimens.npz) · [Energy terms](Data/endpoints.csv)

## Where the stiffness difference comes from

A voxel bridging a pore constrains the surrounding solid. Removing the bridge lets that solid relax. Filling another pore introduces a new constraint. Even two designs that fill the same pores can transfer different loads through them.

The matched designs share a stiffness upper bound because they have the same phase areas in each layer. At fixed shortening, **Eq. (16)** separates the difference in relaxation below that bound into two contributions.

| Contribution | What we measure in each design | Refined pair difference |
| --- | --- | --- |
| Exchanged material | Initial energy at the removal sites minus final energy at the filled sites | `direct2` |
| Retained skeleton | Change in energy of the solid that stays in place, measured before minus after rearrangement | `rest2` |

Both energies are normalized by the original specimen energy. We follow the retained solid separately in each design. Subtracting the low-score result from the high-score result gives `g2 = direct2 + rest2`.

![Figure 2. Decomposition for 36 matched pairs, with native and refined estimates of the retained share.](docs/figures/Fig2.png)

*Figure 2.* The initial energy contrast identified the larger reduction in **all 36 pairs**. On the refined mesh the retained skeleton accounted for **61.2%** of the summed difference and contributed more than the exchanged material in **32 of 36 pairs**. The pooled share is `sum(rest2) / sum(g2)`. [Pair differences](Data/paired.csv) · [Displacement checks](Data/projection.csv)

## From site ranking to stiffness control

The initial field guides **where** to move solid. To choose **how much** to move, we order the admissible exchanges once. The first *m* exchanges define one candidate. After each trial we recompute the three apparent moduli and use their interpolated values to choose the next integer *m*.

In a separate design comparison, we targeted a **10% axial reduction** with a tolerance of 3.5 percentage points. Each transverse modulus ratio and its reciprocal had to stay at or below 1.05. Six sandstone images supplied two windows each. The three loads on each window give 36 related tasks.

![Figure 4. All design outcomes by window, loading direction, score and eligible layers. Groups A through D pass 30, 28, 23 and 20 tasks.](docs/figures/Fig4.png)

*Figure 4.* Group A ranked sites by axial energy and favored layers carrying high energy over a small solid area. It met all three requirements in **30 of 36 tasks** within six search trials per task. Each trial costs three directional evaluations. Initial solves and final mesh checks are separate. Empty paths count as failures. [All outcomes](Data/tasks.csv) · [Trial history](Data/trials.csv) · [Comparison methods](Data/methods.csv)

## Three stiffness levels in one specimen

![Figure 6. Two slices of Parker P1 and the three directional moduli for the original and three target designs.](docs/figures/Fig6.png)

*Figure 6.* For Parker P1 under Z loading, 13, 24 and 37 exchanges produced reductions of **10.86%, 21.79% and 27.62%** at four elements per voxel edge. These are three designs of one window. Across all 36 tasks, the regional search met the 20% and 30% targets in five and one cases, respectively, at two elements per edge. [Parker series](Data/Parker_Z.csv) · [Higher targets](Data/extended.csv)

## Check the results

From the repository root, run the following commands with Python. The first script needs only the standard library. The full archive check needs NumPy. Both run on a CPU.

```bash
python -B examples/key_results.py
python -m pip install numpy
python -B validate_archive.py
```

A successful check ends with `Archive validation passed.` To regenerate all six figures, including Figures 3 and 5, run the following commands in a virtual environment.

```bash
python -m pip install -r requirements.txt
python -B Data/Figures.py
```

The outputs go to `Data/fig/`. The [reproduction guide](docs/REPRODUCIBILITY.md) covers input extraction, the optional CUDA replay and the limits of the archived studies. The main solver starts from 12 selected windows. Additional mesh and sensitivity studies are supplied as numerical records.

| Resource | Contents |
| --- | --- |
| [Calculation sources](Data/Code/README.md) | Finite element solver, energy integrals, ordered searches and refinement |
| [Benchmark records](Data/Benchmarks/) | Trial sequences, selected designs and deletion tests |
| [File inventory](docs/FILES.csv) | Purpose and fields of each file |
| [Array index](docs/ARRAY_INDEX.csv) | Keys, shapes, types and checksums for 2,687 stored arrays, including reused geometries |
| [Original windows](Data/Origins.csv) | Source names, crop coordinates and hash coverage |

## Citation and reuse

Xifan Li, Yangyang Cai, Yan Zou, Yuhua Wang, Lei Liu and Yong Wan. *Inverse design of directional stiffness in digital sandstone by ordered voxel exchanges*. [Citation metadata](CITATION.cff)

The images underlying the voxel arrays and figures come from [Cui et al., DRP-421](https://doi.org/10.17612/FRCM-CN23) and [Neumann et al., DRP-317](https://doi.org/10.17612/F4H1-W124) at the [Digital Porous Media Portal](https://doi.org/10.17612/FGMN-D889). The derived voxel databases retain [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/). Three independent numerical checks use a [Ruhr sandstone subvolume](https://doi.org/10.18419/darus-1435). Please retain the [source acknowledgments and rights notices](LICENSE.md) with any redistribution.
