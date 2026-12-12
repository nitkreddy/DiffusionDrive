# Constraint-Aware Trajectory Reranking for DiffusionDrive

**University of Michigan — ROB 535 Final Project**  
**Authors:** Nithin Reddy, Rohan Chadha, Yuri Carnino

This repository extends [DiffusionDrive](https://github.com/hustvl/DiffusionDrive) with an **inference-time, training-free trajectory reranker**. The goal is to evaluate whether explicit kinematic and obstacle-geometry penalties can influence which of the pretrained model's candidate trajectories is selected, without retraining DiffusionDrive.

> **Scope:** This is a research prototype evaluated on 138 NAVSIM mini scenes, not a validated collision-avoidance system. Lower geometric penalty does **not** establish a lower real-world collision rate.

## Method

The pretrained DiffusionDrive model generates **20 candidate trajectories** and associated confidence scores per scene. The original baseline selects the highest-confidence candidate.

The evaluated reranker:

1. Retains candidates whose confidence is within **8.0** of the highest score.
2. Computes a **kinematic penalty** from soft violations of acceleration, curvature, lateral acceleration, and jerk limits.
3. Computes a **geometric penalty** from overlap with obstacle boxes and proximity to those boxes.
4. Selects the eligible trajectory with the **lowest combined penalty**, breaking near-equal-cost ties by confidence.

The evaluated weights are **1.0 for kinematic penalty** and **1.0 for geometric penalty**. The model weights and training procedure are unchanged.

The selection logic is in `navsim/agents/diffusiondrive/constraint_aware/trajectory_reranking.py`, using `method="confidence"` and `confidence_margin=8.0`.

**Implementation distinction:** The same selector also retains an earlier `method="weighted"` option, which maximizes confidence minus penalty. **That option is not the method used for the final results below.** Similarly, the standalone kinematic and safety comparisons in `evaluate_final.py` are exploratory evaluations and should not be confused with the final live-model export.

## Results

The final reported comparison uses **138 NAVSIM mini scenes**. The authoritative results file is:

`experiments/project_evaluation/final_results/export_run_results.csv`

| Metric | Original DiffusionDrive | Constraint-aware reranking |
|---|---:|---:|
| Average displacement error (ADE) | 1.051 m | 1.256 m |
| Final displacement error (FDE) | 3.138 m | 3.489 m |
| Mean kinematic penalty | 1.0685 | 1.0685 |
| Mean geometric safety penalty | 0.0503 | 0.0328 |

The mean geometric penalty decreased by **34.8%**, while ADE and FDE increased by approximately **19.5%** and **11.2%**, respectively. The mean kinematic penalty was unchanged to the displayed precision. Reranking changed the selected trajectory in **3 of 138 scenes**.

These results show a tradeoff, **not an overall driving-performance improvement**. In particular, two changed scenes exhibited large increases in displacement error. The geometric metric is a custom surrogate, not a measured collision rate.

### Obstacle-source distinction

- **Live trajectory selection:** uses obstacle boxes derived from the model's predicted agent states.
- **Reported geometric evaluation metric:** uses cached obstacle annotations (`*_obstacles.npy`).

These sources are different. The metric should not be interpreted as a closed-loop safety or collision-frequency measurement.

## Code organization

| Path | Purpose |
|---|---|
| `navsim/agents/diffusiondrive/constraint_aware/trajectory_reranking.py` | Candidate filtering and selection |
| `navsim/agents/diffusiondrive/constraint_aware/kinematic_constraints.py` | Kinematic penalty calculation |
| `navsim/agents/diffusiondrive/constraint_aware/safety_constraints.py` | Geometric overlap/proximity penalty |
| `navsim/agents/diffusiondrive/transfuser_model_v2.py` | DiffusionDrive model integration |
| `navsim/agents/diffusiondrive/transfuser_config.py` | Model configuration |
| `export_live_figures.py` | Live-model evaluation, figures, and authoritative CSV export |
| `evaluate_final.py` | Cached-candidate method comparisons and diagnostic outputs |
| `experiments/project_evaluation/final_results/export_run_results.csv` | Final reported per-scene results |

Other evaluation and test scripts are provided as supporting utilities where included in the fork.

## Setup and reproduction

1. Follow the **upstream DiffusionDrive** installation and NAVSIM data setup instructions, including its dependency and pretrained-checkpoint requirements.
2. Ensure the DiffusionDrive checkpoint is available at the path expected by `export_live_figures.py` (currently `checkpoints/diffusiondrive_navsim_88p1_PDMS`), or update that script to point to your local checkpoint.
3. Set `OPENSCENE_DATA_ROOT` to the directory containing the NAVSIM mini logs and sensor blobs.
4. Ensure the project's `project_subset` scene-filter configuration is available in the expected NAVSIM configuration directory.
5. Prepare the per-scene cached candidate/ground-truth `.npz` files and `*_obstacles.npy` files under `experiments/project_evaluation/`, as expected by the evaluation scripts.
6. From the repository root, run the final live-model export:

   ```bash
   python export_live_figures.py
   ```

   This writes `experiments/project_evaluation/final_results/export_run_results.csv` and visualization outputs.

For a quick local test of the reranking functions:

```bash
python -m unittest discover -s tests_constraint_aware
```

**Reproducibility limitation:** The full NAVSIM dataset, pretrained checkpoint, and generated per-scene caches are not committed to this repository. Some scripts require these external/generated inputs and an environment compatible with upstream DiffusionDrive. The exported CSV is included to make the reported results inspectable without rerunning GPU inference. A clean-environment end-to-end reproduction has not been independently verified.

**Avoid mixing runs:** Some older experiment scripts may write `summary.csv` or `scene_results.csv` using different selection configurations. Those files are **not** the source of the table above. Use `export_run_results.csv` for the final paper's comparison.

## Limitations and future work

- The evaluation covers 138 NAVSIM mini scenes rather than the full benchmark.
- The penalties use heuristic thresholds and do not guarantee physical feasibility.
- The reranker changes relatively few selections, and some changed selections have substantially worse ADE/FDE.
- Reported geometric penalties are not closed-loop collision outcomes.
- The runtime overhead of reranking has not been systematically benchmarked.

Potential next steps include improved candidate diversity, penalty calibration, better confidence filtering, explicit collision-outcome evaluation, and runtime profiling.

## AI assistance disclosure

Generative AI tools assisted with drafting and organizing evaluation scripts, debugging, and documentation. The authors were responsible for the project methodology, running experiments, interpreting results, and reviewing the submitted work. This disclosure describes assistance, not independent verification of every experimental result.

## Attribution

This project builds on the original [DiffusionDrive](https://github.com/hustvl/DiffusionDrive) implementation and the NAVSIM evaluation framework. Please retain the upstream repository's license, notices, and citations. The original work and pretrained model are credited to their respective authors.
