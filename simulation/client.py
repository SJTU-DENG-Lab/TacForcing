import os
import socket
import subprocess
from contextlib import contextmanager
from io import BytesIO
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from tacforcing.config import BLOCK_SIZE


@contextmanager
def policy_client(python, checkpoint, task, tokenizer):
    parent, child = socket.socketpair()
    env = os.environ.copy()
    for name in ("PYTHONHOME", "PYTHONPATH", "LD_PRELOAD"):
        env.pop(name, None)
    env["LD_LIBRARY_PATH"] = ":".join(
        directory
        for directory in env.get("LD_LIBRARY_PATH", "").split(":")
        if directory and not any(k in directory.lower() for k in ("isaac", "omni", "kit", "carb"))
    )
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    with child:
        process = subprocess.Popen(
            [
                str(python),
                "-m",
                "tacforcing.inference.server",
                "--fd",
                str(child.fileno()),
                "--checkpoint",
                str(checkpoint),
                "--task",
                task,
                "--tokenizer",
                str(tokenizer),
            ],
            pass_fds=(child.fileno(),),
            env=env,
            cwd=Path(__file__).resolve().parents[1],
        )
    try:
        with Connection(parent.detach()) as connection:
            if connection.recv_bytes() != b"ready":
                raise RuntimeError("Policy did not initialize")

            def predict(**observation):
                buffer = BytesIO()
                np.savez(buffer, **observation)
                connection.send_bytes(buffer.getvalue())
                return np.frombuffer(connection.recv_bytes(), dtype=np.float32).reshape(BLOCK_SIZE, 8).copy()

            yield predict
    finally:
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait()
