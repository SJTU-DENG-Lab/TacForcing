import argparse
from io import BytesIO
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from tacforcing.config import TASKS
from tacforcing.inference.policy import Policy


def serve(connection, policy):
    connection.send_bytes(b"ready")
    while True:
        try:
            message = connection.recv_bytes()
        except EOFError:
            return
        with np.load(BytesIO(message), allow_pickle=False) as data:
            if "head" in data:
                actions = policy.start(
                    data["head"],
                    data.get("wrist"),
                    data["state"],
                    data["instruction"].item(),
                    data["tactile"],
                )
            else:
                actions = policy.advance(data["tactile"])
        if not np.isfinite(actions).all():
            raise FloatingPointError("Non-finite policy output")
        connection.send_bytes(actions.astype(np.float32).tobytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fd", required=True, type=int)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    with Connection(args.fd) as connection:
        serve(connection, Policy(args.checkpoint, args.task, args.tokenizer))


if __name__ == "__main__":
    main()
