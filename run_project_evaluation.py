import os
import time
import numpy as np
import torch
from pathlib import Path
from hydra import compose, initialize_config_dir, utils

from navsim.common.dataloader import SceneLoader
from navsim.common.dataclasses import Scene, convert_absolute_to_relative_se2_array
from nuplan.common.actor_state.state_representation import StateSE2
from navsim.agents.diffusiondrive.transfuser_agent import TransfuserAgent
from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig


def get_ground_truth(frames, num_history_frames):
    start = num_history_frames - 1
    poses = []

    for frame in frames[start:start + 9]:
        ego = Scene._build_ego_status(frame)
        poses.append(ego.ego_pose)

    return convert_absolute_to_relative_se2_array(
        StateSE2(*poses[0]),
        np.asarray(poses[1:], dtype=np.float64),
    )


def main():
    output_dir = Path(os.environ.get("NAVSIM_EXP_ROOT", "experiments"))
    output_dir = output_dir / "project_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    config_dir = str(
        Path("navsim/planning/script/config/common/train_test_split/scene_filter").resolve()
    )

    with initialize_config_dir(version_base=None, config_dir=config_dir):
        scene_filter = utils.instantiate(compose(config_name="project_subset"))

    agent = TransfuserAgent(
        config=TransfuserConfig(),
        lr=1e-4,
        checkpoint_path="checkpoints/diffusiondrive_navsim_88p1_PDMS",
    ).cuda().eval()

    root = Path(os.environ["OPENSCENE_DATA_ROOT"])

    loader = SceneLoader(
        data_path=root / "navsim_logs/mini",
        sensor_blobs_path=root / "sensor_blobs/mini",
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    print(f"Evaluating {len(loader.tokens)} scenes", flush=True)

    for i, token in enumerate(loader.tokens):
        output_path = output_dir / f"{token}.npz"

        if output_path.exists():
            print(f"[{i+1}/{len(loader.tokens)}] Already saved: {token}", flush=True)
            continue

        start_time = time.perf_counter()

        agent_input = loader.get_agent_input_from_token(token)

        features = {}
        for builder in agent.get_feature_builders():
            features.update(builder.compute_features(agent_input))

        features = {
            key: value.unsqueeze(0).cuda()
            for key, value in features.items()
        }

        torch.cuda.synchronize()
        inference_start = time.perf_counter()

        with torch.no_grad():
            predictions = agent(features)

        torch.cuda.synchronize()
        inference_time = time.perf_counter() - inference_start

        frames = loader.scene_frames_dicts[token]
        ground_truth = get_ground_truth(
            frames, scene_filter.num_history_frames
        )

        baseline = predictions["trajectory"][0].detach().cpu().numpy()
        candidates = predictions["candidate_trajectories"][0].detach().cpu().numpy()
        scores = predictions["candidate_scores"][0].detach().cpu().numpy()

        np.savez_compressed(
            output_path,
            token=token,
            baseline=baseline,
            candidates=candidates,
            scores=scores,
            ground_truth=ground_truth,
            inference_seconds=inference_time,
        )

        print(
            f"[{i+1}/{len(loader.tokens)}] Saved {token} "
            f"| inference {inference_time:.2f}s "
            f"| total {time.perf_counter()-start_time:.2f}s",
            flush=True,
        )

    print(f"\nSUCCESS: Results saved in {output_dir}", flush=True)


if __name__ == "__main__":
    main()
