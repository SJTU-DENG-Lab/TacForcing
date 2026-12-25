import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import BytesIO

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from tacforcing.config import ACTION_DIM, BLOCK_SIZE, HORIZON, TASKS, WRIST_TASKS
from tacforcing.data.transforms import Inputs


def episodes(root, count):
    info = json.loads((root / "meta/info.json").read_text())
    entries = (root / "meta/episodes.jsonl").read_text().splitlines()
    if info["fps"] != 60 or len(entries) < count:
        raise ValueError(f"Expected at least {count} episodes at 60 Hz in {root}")
    for line in entries[:count]:
        i = json.loads(line)["episode_index"]
        keys = dict(episode_chunk=i // info["chunks_size"], episode_index=i)
        videos = [
            root / info["video_path"].format(**keys, video_key=f"observation.images.{camera}")
            for camera in ("head", "wrist")
        ]
        yield root / info["data_path"].format(**keys), videos


def decode_episode(episode, destination):
    path, videos = episode
    keys = ["observation.images.tactile_left", "observation.images.tactile_right"]
    table = pq.read_table(path, columns=keys)
    temporary = destination.with_suffix(".tmp")
    frames = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.uint8, shape=(len(table), 4, 224, 224, 3)
    )
    for view, video in enumerate(videos):
        with av.open(str(video)) as stream:
            count = 0
            for count, frame in enumerate(stream.decode(video=0), start=1):
                frames[count - 1, view] = frame.to_ndarray(format="rgb24")
            if count != len(table):
                raise ValueError(f"Video and state lengths differ for {video}")
    for view, key in enumerate(keys, start=2):
        for i, row in enumerate(table[key]):
            with Image.open(BytesIO(row.as_py()["bytes"])) as image:
                frames[i, view] = np.asarray(image.convert("RGB"))
    frames.flush()
    temporary.replace(destination)


@lru_cache(maxsize=128)
def open_frames(path):
    return np.load(path, mmap_mode="r")


class Dataset:
    def __init__(self, files, cache, task, tokenizer, stats):
        self.inputs = Inputs(tokenizer, stats)
        self.instruction = TASKS[task]
        self.use_wrist = task in WRIST_TASKS
        self.records = []
        self.indices = []
        cache.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = []
            for i, (path, videos) in enumerate(files):
                target = cache / f"{i:06d}.npy"
                if not target.exists():
                    pending.append(pool.submit(decode_episode, (path, videos), target))
                table = pq.read_table(path, columns=["observation.state", "action"])
                state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
                actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
                actions = stats["actions"].normalize(actions).astype(np.float32)
                self.records.append((target, state, actions))
                self.indices.extend((i, j) for j in range(len(state)))
            for future in pending:
                future.result()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        episode, start = self.indices[index]
        path, states, actions = self.records[episode]
        frames = open_frames(path)
        indices = np.minimum(start + np.arange(HORIZON), len(states) - 1)
        wrist = frames[start, 1] if self.use_wrist else None
        record = self.inputs(frames[start, 0], wrist, states[start], self.instruction)
        record["actions"] = np.pad(actions[indices], ((0, 0), (0, ACTION_DIM - 8)))
        record["tactile"] = frames[indices[::BLOCK_SIZE], 2:]
        return record


def collate(rows):
    return {key: np.stack([row[key] for row in rows]) for key in rows[0]}


def batches(dataset, config):
    if len(dataset) < config.batch_size:
        raise ValueError("Dataset has fewer frames than one batch")
    kwargs = {}
    if config.num_workers:
        kwargs = dict(
            multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=config.prefetch_factor
        )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=config.num_workers,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(config.seed),
        **kwargs,
    )
    while True:
        yield from loader
