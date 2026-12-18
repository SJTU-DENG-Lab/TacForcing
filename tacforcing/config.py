from dataclasses import dataclass
from pathlib import Path

import yaml

HORIZON = 50
ACTION_DIM = 32
BLOCK_SIZE = 5
NUM_BLOCKS = HORIZON // BLOCK_SIZE
DENOISE_STEPS = 50
TOKEN_LENGTH = 200
WRIST_TASKS = {"lift_can", "insert_tube"}
TASKS = {
    "lift_can": "Pick up the can and place it in the basket.",
    "lift_bottle": "Pick up the bottle and place it upright.",
    "insert_tube": "Insert the tube into the connector.",
    "insert_hole": "Insert the peg into the hole.",
    "pull_out_key": "Pull the key out of the lock.",
    "put_bottle_in_shelf": "Place the bottle on the shelf.",
}


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int
    steps: int
    non_tactile_warmup_steps: int
    lr: float
    warmup_steps: int
    ema_decay: float
    fsdp_devices: int
    num_workers: int
    prefetch_factor: int
    max_episodes: int
    norm_stats_max_episodes: int
    save_freq: int
    keep_period: int
    log_freq: int
    seed: int

    @classmethod
    def read(cls, path: Path):
        config = cls(**yaml.safe_load(path.read_text()))
        if (
            min(config.batch_size, config.fsdp_devices, config.save_freq, config.keep_period, config.log_freq)
            < 1
        ):
            raise ValueError("Batch size, device count and intervals must be positive")
        if config.num_workers < 0 or config.prefetch_factor < 1:
            raise ValueError("Invalid data loader settings")
        if not 0 < config.norm_stats_max_episodes <= config.max_episodes:
            raise ValueError("Invalid normalization or training episode count")
        if not 0 <= config.non_tactile_warmup_steps < config.steps:
            raise ValueError("Training must include a streaming stage")
        if not 0 <= config.warmup_steps < config.steps:
            raise ValueError("Learning rate warmup must end before training finishes")
        return config
