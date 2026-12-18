import argparse
from pathlib import Path

from tacforcing.config import TASKS, TrainConfig


def main():
    parser = argparse.ArgumentParser(description="Train a single TacForcing policy.")
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--base", type=Path, default=Path("ckpts/pi05_base"))
    parser.add_argument("--ftp", type=Path, default=Path("ckpts/ftp"))
    parser.add_argument("--tokenizer", type=Path, default=Path("ckpts/paligemma_tokenizer.model"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = vars(parser.parse_args())
    args["config"] = TrainConfig.read(args["config"])
    from tacforcing.training.trainer import train

    train(**args)


if __name__ == "__main__":
    main()
