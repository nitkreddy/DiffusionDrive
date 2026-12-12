import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import os
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir, utils

from navsim.common.dataloader import SceneLoader
from navsim.agents.diffusiondrive.transfuser_agent import TransfuserAgent
from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig
from navsim.agents.diffusiondrive.constraint_aware.safety_constraints import calculate_collision_penalty
from navsim.agents.diffusiondrive.constraint_aware.kinematic_constraints import calculate_kinematic_penalty


folder = Path("experiments/project_evaluation")
output = folder / "final_results"
output.mkdir(exist_ok=True)

figure_dir = output / "live_figures"
data_dir = output / "live_trajectory_data"
figure_dir.mkdir(exist_ok=True)
data_dir.mkdir(exist_ok=True)

config_dir = str(Path(
    "navsim/planning/script/config/common/train_test_split/scene_filter"
).resolve())

with initialize_config_dir(version_base=None, config_dir=config_dir):
    scene_filter = utils.instantiate(
        compose(config_name="project_subset")
    )

agent = TransfuserAgent(
    config=TransfuserConfig(),
    lr=1e-4,
    checkpoint_path="checkpoints/diffusiondrive_navsim_88p1_PDMS",
).cuda().eval()

model = agent._transfuser_model
model._trajectory_head.use_constraint_reranking = True

root = Path(os.environ["OPENSCENE_DATA_ROOT"])

loader = SceneLoader(
    data_path=root / "navsim_logs/mini",
    sensor_blobs_path=root / "sensor_blobs/mini",
    scene_filter=scene_filter,
    sensor_config=agent.get_sensor_config(),
)

rows = []

for i, token in enumerate(loader.tokens):
    agent_input = loader.get_agent_input_from_token(token)

    features = {}
    for builder in agent.get_feature_builders():
        features.update(builder.compute_features(agent_input))

    features = {
        key: value.unsqueeze(0).cuda()
        for key, value in features.items()
    }

    with torch.no_grad():
        predictions = agent(features)

    candidates = predictions["candidate_trajectories"][0].cpu().numpy()
    scores = predictions["candidate_scores"][0].cpu().numpy()
    selected = predictions["trajectory"][0].cpu().numpy()

    baseline_index = int(np.argmax(scores))
    baseline = candidates[baseline_index]

    selected_index = int(np.argmin(
        np.max(np.abs(candidates - selected[None]), axis=(1, 2))
    ))

    data = np.load(folder / f"{token}.npz")
    gt = data["ground_truth"]
    obstacles = np.load(folder / f"{token}_obstacles.npy")


    # export the live trajectory data
    predicted = model._trajectory_head.obstacle_positions

    if predicted is None:
        predicted = np.empty((0, 5))
    elif isinstance(predicted, torch.Tensor):
        predicted = predicted.detach().cpu().numpy()
    else:
        predicted = np.asarray(predicted)

    predicted = predicted.reshape(-1, 5)

    np.savez_compressed(
        data_dir / f"{token}.npz",
        baseline=baseline,
        reranked=selected,
        candidates=candidates,
        scores=scores,
        ground_truth=gt,
        annotated_obstacles=obstacles,
        predicted_obstacles=predicted,
        baseline_index=baseline_index,
        selected_index=selected_index,
    )

    # plot trajectories and both obstacle sources
    fig, ax = plt.subplots(figsize=(9, 7))

    for candidate in candidates:
        ax.plot(candidate[:, 0], candidate[:, 1],
                color="gray", alpha=0.12, linewidth=1)

    for boxes, color, label in [
        (obstacles, "orange", "Annotated obstacles"),
        (predicted, "purple", "Predicted obstacles"),
    ]:
        for j, box in enumerate(boxes):
            x, y, heading, length, width = box
            corners = np.array([
                [length / 2, width / 2],
                [length / 2, -width / 2],
                [-length / 2, -width / 2],
                [-length / 2, width / 2],
            ])
            rotation = np.array([
                [np.cos(heading), -np.sin(heading)],
                [np.sin(heading), np.cos(heading)],
            ])
            corners = corners @ rotation.T + [x, y]
            ax.add_patch(Polygon(
                corners, closed=True, facecolor="none",
                edgecolor=color, linewidth=1.5,
                label=label if j == 0 else None,
            ))

    ax.plot(baseline[:, 0], baseline[:, 1],
            "b-o", linewidth=2, label="Baseline")
    ax.plot(selected[:, 0], selected[:, 1],
            "r--o", linewidth=2, label="Reranked")
    ax.plot(gt[:, 0], gt[:, 1],
            "g-", linewidth=2, label="Ground truth")

    changed = selected_index != baseline_index
    ax.set_title(f"Scene {token} | Changed: {changed}")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()

    category = "changed" if changed else "unchanged"
    fig.savefig(figure_dir / f"{category}_{token}.png", dpi=180)
    plt.close(fig)

    for method, trajectory in [
        ("baseline", baseline),
        ("predicted_obstacles", selected),
    ]:
        errors = np.linalg.norm(
            trajectory[:, :2] - gt[:, :2], axis=1
        )

        rows.append({
            "scene": token,
            "method": method,
            "changed": int(selected_index != baseline_index)
                if method == "predicted_obstacles" else 0,
            "ade": float(errors.mean()),
            "fde": float(errors[-1]),
            "kinematic_penalty": calculate_kinematic_penalty(trajectory),
            "safety_penalty": calculate_collision_penalty(
                trajectory, obstacles
            ),
        })

    if (i + 1) % 20 == 0:
        print(f"processed {i + 1}/{len(loader.tokens)}", flush=True)


with open(output / "export_run_results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nmethod                 changed    ade     fde      kin    safety")

for method in ["baseline", "predicted_obstacles"]:
    subset = [r for r in rows if r["method"] == method]

    print(
        f"{method:<23} "
        f"{sum(r['changed'] for r in subset):>3}/{len(subset):<3} "
        f"{np.mean([r['ade'] for r in subset]):>7.3f} "
        f"{np.mean([r['fde'] for r in subset]):>7.3f} "
        f"{np.mean([r['kinematic_penalty'] for r in subset]):>8.4f} "
        f"{np.mean([r['safety_penalty'] for r in subset]):>8.4f}"
    )

print("\nresults saved to:", output)
