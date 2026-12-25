import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

from tacforcing.config import TASKS

IMAGES = {
    "head": "observation/head/rgb",
    "wrist": "observation/wrist/rgb",
    "tactile_left": "tactile/left_gsmini/rgb_marker",
    "tactile_right": "tactile/right_gsmini/rgb_marker",
}


def decode(raw):
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid JPEG frame")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)


def convert(task, source, output, count):
    paths = sorted(source.glob("*.hdf5"), key=lambda path: int(path.stem))
    if count < 1 or len(paths) < count:
        raise ValueError(f"Expected {count} numbered HDF5 episodes in {source}, found {len(paths)}")
    joints = [f"panda_joint{i}" for i in range(1, 8)] + ["gripper"]
    features = {
        key: dict(dtype="float32", shape=(8,), names=joints) for key in ("observation.state", "action")
    }
    for camera in IMAGES:
        features[f"observation.images.{camera}"] = dict(
            dtype="image" if camera.startswith("tactile") else "video",
            shape=(224, 224, 3),
            names=["height", "width", "channel"],
        )
    dataset = LeRobotDataset.create(
        repo_id=f"univtac/{task}",
        root=output,
        fps=60,
        robot_type="franka_panda",
        features=features,
        use_videos=True,
        video_backend="pyav",
    )
    for i, path in enumerate(paths[:count]):
        with h5py.File(path, "r") as episode:
            joint = episode["embodiment/joint"][:]
            if joint.ndim != 2 or joint.shape[1] != 9 or len(joint) < 2 or not np.isfinite(joint).all():
                raise ValueError(f"Invalid joint sequence in {path}")
            positions = joint[:, :8].astype(np.float32)
            positions[:, 7] = joint[:, 7:9].mean(axis=1)
            cameras = {key: episode[name][:] for key, name in IMAGES.items()}
            for j in range(len(positions) - 1):
                frame = {"observation.state": positions[j], "action": positions[j + 1], "task": TASKS[task]}
                for key, images in cameras.items():
                    frame[f"observation.images.{key}"] = decode(images[j])
                dataset.add_frame(frame)
        dataset.save_episode()
        if i == 0:
            for key in dataset.meta.video_keys:
                codec = dataset.meta.features[key]["info"]["video.codec"]
                if codec != "av1":
                    raise RuntimeError(f"Expected AV1 for {key}, got {codec}. Check the LeRobot version.")
        print(f"Converted {i + 1}/{count} episodes", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Convert UniVTAC HDF5 episodes to LeRobot v2.1.")
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    convert(args.task, args.source, args.output, args.episodes)


if __name__ == "__main__":
    main()
