import os
import numpy as np
from pathlib import Path
from hydra import compose, initialize_config_dir, utils
from navsim.common.dataloader import SceneLoader


def main():
    config_dir = str(Path(
        "navsim/planning/script/config/common/train_test_split/scene_filter"
    ).resolve())

    with initialize_config_dir(version_base=None, config_dir=config_dir):
        scene_filter = utils.instantiate(compose(config_name="project_subset"))

    root = Path(os.environ["OPENSCENE_DATA_ROOT"])
    output_dir = Path(os.environ["NAVSIM_EXP_ROOT"]) / "project_evaluation"

    loader = SceneLoader(
        data_path=root / "navsim_logs/mini",
        sensor_blobs_path=root / "sensor_blobs/mini",
        scene_filter=scene_filter,
    )

    for token in loader.tokens:
        frames = loader.scene_frames_dicts[token]
        current = frames[scene_filter.num_history_frames - 1]

        boxes = np.asarray(current["anns"]["gt_boxes"]).reshape(-1, 7)
        names = current["anns"]["gt_names"]

        obstacles = []

        for box, name in zip(boxes, names):
            if name not in ("vehicle", "pedestrian", "bicycle"):
                continue

            x, y, z, length, width, height, heading = box

            # keep nearby obstacles
            if np.hypot(x, y) > 50:
                continue

            obstacles.append([x, y, heading, length, width])

        obstacles = np.asarray(obstacles, dtype=float).reshape(-1, 5)

        np.save(output_dir / f"{token}_obstacles.npy", obstacles)
        print(token, len(obstacles))

    print("obstacle caching complete")


if __name__ == "__main__":
    main()
