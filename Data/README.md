# Numerical data for Inverse design of directional stiffness in digital sandstone by ordered voxel exchanges

## Images and attribution

The three segmented volumes are from Y. Cui, C. Arns and I. Shikhov, [3D Sandstone Sample Images](https://doi.org/10.17612/FRCM-CN23), Digital Porous Media Portal, 2022, DRP-421. The binary volumes are from R. Neumann, M. Andreeta and E. Lucas-Oliveira, [11 Sandstones](https://doi.org/10.17612/F4H1-W124), Digital Porous Media Portal, 2020, DRP-317. The source databases are available under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). The data here are cropped, recoded and modified for numerical experiments. The Ruhr cube used only for solver verification is from M. Balcewicz et al., [DaRUS](https://doi.org/10.18419/darus-1435). No Ruhr image is distributed here.

## Inspecting a specimen

Windows.csv gives the full-volume origin in zero-based z, y, x order. Parent_windows.csv lists the prior larger windows, in a separate coordinate and experiment series. In each NPZ volume the dimensions are z, y, x. Loading indices 0, 1 and 2 denote X, Y and Z respectively. In the main windows the computed labels are 0 pore, 2 compliant solid, 3 quartz proxy and 7 dense proxy. The mappings of consecutive raw labels starting at zero were (0,0,2,3,5,7) for Bentheimer, (0,0,2,3) for Castlegate and (0,2,3,7) for Leopard. No voxel of class 5 was present in the 12 main windows. Binary pore and solid were mapped to 0 and 3. These values specify computational classes.

```python
import numpy as np
db = np.load("Specimens.npz")
original = db["Parker1"]
high = db["Parker1_Z_high"]
low = db["Parker1_Z_low"]
active = db["Parker1_Z_A"]
series = [db[f"Parker1_Z_target{t}"] for t in (10,20,30)]
```

The original window name precedes the loading direction and the group A to D or the matched choice high or low. B4 Z has no candidate under C or D. In Candidates.npz use the window name, an underscore and the key in trials.csv. The 852 entries count visits to designs, including reused solutions. Original and selected arrays in Specimens.npz can be read without a solver. To reproduce the six figures run Figures.py in Python with NumPy, pandas and matplotlib. Arial is the preferred plot font.

## Reading the calculations

All moduli are in GPa. The mesh factor k in grid tables is the number of elements per voxel edge. Ratios and changes are fractions unless a heading specifies pp (percentage points). The variable k in energy tables is a normalized relaxation energy.

* Figures 1 and 2 and Table 2 use pairs.csv (native matched specimens), pairs2.csv (refined), endpoints.csv (refined component energies), Geometry.csv (donor proximity and final pore connectivity), and paired.csv (high minus low, with suffixes 1 and 2 for the native and refined meshes). The pooled share divides summed rest by summed g. direct and rest denote the exchanged and retained terms respectively. The column T is the shared sectional upper bound and L is the straight-column lower bound. single.csv records the first two high-score exchanges separately and jointly.
* The synthetic slice permutations in same.csv and same_grid.csv are separate from the sandstone windows. Controls.npz includes the two selected sequences and the two five-voxel families used in Fig. 3. In points.csv, keys starting with 0a and 1a are members of families I and II. The reference suffix is 33220000. Other keys denote auxiliary material envelopes. tree.csv and bands.csv contain the nested branches and projected target intervals. direct.csv and verified_relax.csv contain the independent small-cube verification. Coordinates in synthetic controls are voxel indices.
* Table 4 and Figs. 4 and 5 use tasks.csv and removed_by_layer.csv. The fields g, h, loss, hit denote reduction, largest deviation, normalized maximum error and acceptance. Suffix 1 in tasks.csv denotes the native result. Missing or infinite errors in the two empty paths indicate no trial. A and C use the axial score. B and D use the directional contrast. A and B allow moves in layers 2–13. C and D allow layers 3–12. The layer column is the preferred layer and z0 to z15 in the profile table run along the loading axis. trials.csv lists all trial points. In source, R77 denotes reuse of the previous calculation, R78 denotes reuse within the four-group search, and new denotes a fresh solution. Each visit counts against the same budget.
* methods.csv and outcomes.csv give the schedule and cost comparison in Table 3. Group A comes from tasks.csv. The feedback method is group B in the four-group test. Other rows include the static schedules, the regional bound and a reversible exchange benchmark. screen2.csv compares regional bounds, reopen.csv lists the supplementary fine trials, and extended.csv and extended3.csv record the higher target tests for survivors. Counts for the 20% and 30% targets use 36 tasks each including those excluded before design.
* Fig. 6 and Table 5 use Parker_Z.csv. The 10% specimen was common to the feedback and regional searches. The 20% and 30% specimens are from the regional searches. The table uses four elements per voxel edge.
* For the separate larger-volume checks, scales.csv contains newly designed nested pairs. Embedding.csv holds the original modifications fixed and adds four surrounding layers. Central_region.csv gives the deletion tests for the 24-voxel parent cubes. These parent names refer to Parent_windows.csv. In materials.csv, rim denotes the compliant layer adjacent to pores. last.csv refers to the 27 successful regional specimens followed through further subdivisions. cross_solver.csv provides the independent reaction checks.


## Additional records and interpretation

- Each of the 12 main windows generates three related tasks. The three binary plugs in the second collection provide a separate image source. The contrast search had already been run on these images when the four strategies were compared. An intact solid is face-connected. After trimming the outer layer the check requires a spanning path in each direction. Trimming P1 leaves a small second component alongside the spanning solid.
- For Fig. 1e, r in endpoints.csv is the original energy at all 24 removal sites divided by the original specimen energy. The reduction g uses the same original modulus. Both values are plotted as percentages on the subdivided mesh. The visible slice shows six of those 24 removals. For each pair in Fig. 2, the two retained domains are defined separately. The pooled share is sum(rest2) / sum(g2) on the refined mesh. projection.csv provides the native displacement-difference integral checks for the 72 end states.
- In Fig. 3, Controls.npz keys 0a33220000 and 1a33220000 specify the original images. The five panels above each plot are slices along Z. The box union in Eq. (18) is an outer estimate at intermediate depths. Candidate target centers, such as 13% in family I, can remain inside the union even when enumeration finds no solution.
- Group_B_mesh3.csv links the 28 successful B designs to their exact arrays in Specimens.npz and the archived third-level verification. change is the largest relative change across the three original and three design moduli since the previous subdivision. stable means below 0.01. Regional designs in last.csv include 19 of the same geometries. Table 4 uses the common two-element resolution for all groups.
- bc.csv stores the four earlier 30% designs tested on 24-voxel parent cubes with tangential sliding (slide) or restrained end faces (bonded). Keys identify the parent in Parent_windows.csv, direction index and archived design number. These parent identifiers refer to the separate larger specimens, not to the main 16-voxel windows. The values in Embedding.csv use a different specimen selection. hit1 is the native acceptance before embedding and hit is the result after surrounding rock is added.
- The 10%, 20% and 30% examples in Fig. 6 are the series from the regional search in P1. The vertical intervals are target tolerances, not estimates of sampling uncertainty. The ordinate is the apparent modulus under the stated platen displacements.

## Interpreting the comparisons

The 36 matched comparisons isolate the choice of removal sites. Within each pair the number of transfers, receiving sites and layer phase counts agree. Four high-score designs pass the 10% target under these constraints. Groups A–D allow the layer composition and the transfer count to vary. Table 4 reports group A at 30 of 36 tasks. For an isolated comparison of fixed and adaptive schedules with the same layer preference and contrast score, use biased and feedback in methods.csv (26 and 28). The 36 tasks use two windows per image and three axes per window.

For Eq. (16), positive rest2 means that the retained solid has a larger net energy decrease in the high-score design. In Fig. 2 aggregate the numerator and denominator separately within each core. The refined net decrease on each retained domain is commonA minus commonX in endpoints.csv. The refined records recover the two relaxation terms from cap. The independent displacement difference integrals in projection.csv refer to the native mesh.

For Fig. 6 use the four rows with k equal to 4 in Parker_Z.csv. The ordinary percent change uses 100 times the ratio of the designed to the original modulus minus 100. The largest transverse decrease is 2.45% in Y, rounded to two decimals. For a decrease Eq. (3) uses the inverse ratio, giving 2.51% for h. In the pore-wall sensitivity test the stiffness of unmoved sites can change. The energy shares in Fig. 2 use fixed phase properties.

Figures.py renders the six figures from archived arrays and tables. Run python verify.py from this directory for solver-free checks. The Code directory includes the numerical routines and execution notes. See Code/README.md for dependencies and scope.
