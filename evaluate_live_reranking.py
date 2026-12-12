import csv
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


with open(output / "predicted_obstacle_results.csv", "w", newline="") as f:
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
