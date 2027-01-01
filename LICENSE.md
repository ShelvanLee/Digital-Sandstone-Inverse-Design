# Rights and source acknowledgments

## Voxel databases

The cropped, recoded and rearranged voxel databases in `Data/Specimens.npz`, `Data/Candidates.npz` and `Data/Benchmarks/Benchmark_designs.npz` derive from the following sources under the [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/).

- Yingzhi Cui, Christoph Arns and Igor Shikhov (2022). [3D Sandstone Sample Images](https://doi.org/10.17612/FRCM-CN23). Digital Porous Media Portal, [DRP-421](https://digitalporousmedia.org/published-datasets/drp.project.published.DRP-421). The study uses the Bentheimer, Castlegate and Leopard segmentations.
- Rodrigo Neumann, Mariane Andreeta and Everton Lucas-Oliveira (2020). [11 Sandstones: raw, filtered and segmented data](https://doi.org/10.17612/F4H1-W124). Digital Porous Media Portal, [DRP-317](https://digitalporousmedia.org/published-datasets/drp.project.published.DRP-317). The study uses the Berea Sister Gray, Berea Upper Gray and Parker binary segmentations.

The derived voxel databases retain ODC-By 1.0. Retain the source notices and license link with redistributions. Acknowledge these sources when publishing works based on them. The database license does not grant separate rights in individual works.

Prodanovic, M., Esteva, M., Ketcham, R., Chang, B., Turhan, C., Gentle, J., Khan, S., and Belcher, V. (2025). [Digital Porous Media Portal (DPMP) for Publication, Analysis, and Simulation of Porous Media Images](https://doi.org/10.17612/FGMN-D889). See the [portal user agreement](https://digital-porous-media.github.io/dpm_docs/user_agreement/).

The authors cropped the original segmentations, assigned computational material labels and applied constrained voxel exchanges. The plots use the resulting arrays and numerical outputs. [Origins.csv](Data/Origins.csv) records full ZIP checksums for DRP-421 and checksums of specified binary strips for DRP-317. [Data/README.md](Data/README.md) describes label recoding. Elastic constants are model inputs. `Data/Controls.npz` contains synthetic controls.

## Independent numerical checks

The three R1 rows of [direct.csv](Data/direct.csv) are computed elastic responses from a Ruhr sandstone subvolume. Source: M. Balcewicz, M. Ruf, H. Steeb and E. H. Saenger (2021), [segmented subvolumes of anisotropic Ruhr sandstone](https://doi.org/10.18419/darus-1435), DaRUS, V1.0, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No original Ruhr images are included.

## Code, results and figures

The rights holders retain their rights in the original software, numerical results, documentation and figures. This notice grants no additional blanket license for those materials. For reuse beyond applicable law and platform terms, contact the rights holders through the corresponding author. The source-specific terms above continue to apply. External Python packages, CUDA, graphics drivers and fonts are installed separately under their respective terms.

Numerical values come from voxel operations, seeded searches and finite element computations. Codex (OpenAI) assisted with programming, verification scripts and documentation. The checks use numerical tolerances, geometry comparisons and file hashes and run without a language model or external service.
