import argparse
import os
import sys
import traceback
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from simulation.client import policy_client
    from tacforcing.config import TASKS

    parser = argparse.ArgumentParser(description="Evaluate TacForcing in UniVTAC.")
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--univtac", required=True, type=Path)
    parser.add_argument("--model-python", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "ckpts/paligemma_tokenizer.model")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/eval.yaml")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--start-seed", type=int)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    for key in ("episodes", "start_seed"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if config["episodes"] < 1:
        parser.error("Specify at least one episode")
    benchmark = args.univtac.resolve()
    python = args.model_python.absolute()
    checkpoint = args.checkpoint.resolve()
    tokenizer = args.tokenizer.resolve()
    for path in (benchmark / "envs" / f"{args.task}.py", python, checkpoint / "params", tokenizer):
        if not path.exists():
            raise FileNotFoundError(path)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.chdir(benchmark)
    sys.path.insert(0, str(benchmark))
    from isaaclab.app import AppLauncher

    app = AppLauncher(
        headless=True,
        enable_cameras=True,
        livestream=0,
        multi_gpu=False,
        device="cuda:0",
        kit_args=f"--/renderer/activeGpu={args.gpu}",
    ).app
    try:
        from simulation.runner import evaluate

        with policy_client(python, checkpoint, args.task, tokenizer) as predict:
            evaluate(args.task, config, predict, output)
    except Exception:
        import omni.kit.app

        traceback.print_exc()
        omni.kit.app.get_app().post_quit(1)
        raise SystemExit(1) from None
    finally:
        app.close()


if __name__ == "__main__":
    main()
