import os
import torch
import numpy as np
from pathlib import Path
from hydra import compose, initialize_config_dir, utils

from navsim.common.dataloader import SceneLoader
from navsim.agents.diffusiondrive.transfuser_agent import TransfuserAgent
from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig


def main():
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

    changed = 0
    total = 0
    obstacle_counts = []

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

        scores = predictions["candidate_scores"][0]
        baseline_index = int(scores.argmax().item())

        candidates = predictions["candidate_trajectories"][0]
        selected = predictions["trajectory"][0]

        distances = torch.max(
            torch.abs(candidates - selected.unsqueeze(0)),
            dim=-1
        ).values.max(dim=-1).values

        selected_index = int(distances.argmin().item())

        if selected_index != baseline_index:
            changed += 1
            print(
                f"changed: {token}, "
                f"baseline={baseline_index}, "
                f"selected={selected_index}",
                flush=True
            )

        obstacles = model._trajectory_head.obstacle_positions
        obstacle_counts.append(len(obstacles[0]) if obstacles else 0)

        total += 1

        if (i + 1) % 20 == 0:
            print(f"processed {i + 1}/{len(loader.tokens)}", flush=True)

    print("\nlive reranking test complete")
    print("scenes:", total)
    print("changed selections:", changed)
    print("mean predicted obstacles:", np.mean(obstacle_counts))
    print("scenes with predicted obstacles:", sum(n > 0 for n in obstacle_counts))


if __name__ == "__main__":
    main()
