import importlib
import json

import numpy as np
import torch
from torchvision.transforms.functional import resize

from tacforcing.config import NUM_BLOCKS, TASKS, WRIST_TASKS


def preprocess(image):
    image = resize(image.float().permute(2, 0, 1) / 255.0, [224, 224], antialias=True)
    image = (image * 255.0).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
    return np.ascontiguousarray(image[..., ::-1])


def run_chunk(task, name, predict):
    for block in range(NUM_BLOCKS):
        if block:
            for finger in task._tactile_manager.tactiles.values():
                finger.sensor.update(dt=0, force_recompute=True)
        obs = task._get_observations()
        inputs = {}
        if block == 0:
            inputs["head"] = preprocess(obs["observation"]["head"]["rgb"])
            if name in WRIST_TASKS:
                inputs["wrist"] = preprocess(obs["observation"]["wrist"]["rgb"])
            joints = obs["embodiment"]["joint"].float().cpu().numpy()
            if joints.shape != (9,):
                raise ValueError(f"Expected nine Franka joint positions, got {joints.shape}")
            state = joints[:8].copy()
            state[7] = joints[7:9].mean()
            inputs["state"] = state
            inputs["instruction"] = str(task.instruction)
        inputs["tactile"] = np.stack(
            [preprocess(obs["tactile"][f"{side}_tactile"]["rgb_marker"]) for side in ("left", "right")]
        )
        actions = predict(**inputs)
        task.skip_tactile = True
        try:
            for action in actions:
                task.take_action(torch.from_numpy(action).to(task.device), action_type="qpos")
        finally:
            task.skip_tactile = False


def create_task(name, config, output):
    module = importlib.import_module(f"envs.{name}")

    class StreamingTask(module.Task):
        skip_tactile = False

        def _update_render(self, recompute_tactile=True):
            self.uipc_sim.update_render_meshes()
            self.sim.render()
            dt = self.physics_dt * self.cfg.decimation * max(1, self.step_count - self.last_render)
            self.scene.update(dt=dt)
            self._actor_manager.update(dt=dt)
            self._tactile_manager.update(dt=dt, force_recompute=recompute_tactile and not self.skip_tactile)
            self.last_render = self.step_count

    cfg = module.TaskCfg()
    cfg.save_dir = output
    cfg.reset_time_limit = 300.0
    cfg.decimation = config["decimation"]
    cfg.obs_data_type = config["observations"]
    cfg.save_frequency = config["save_frequency"]
    cfg.video_frequency = config["video_frequency"]
    cfg.random_texture = config["random_texture"]
    cfg.scene.num_envs = 1
    cfg.sim.device = "cuda:0"
    cfg.sim.enable_scene_query_support = True
    return StreamingTask(cfg, mode="eval")


def evaluate(name, config, predict, output):
    task = create_task(name, config, output)
    results = {}
    start = config["start_seed"]
    try:
        for side, finger in task._tactile_manager.tactiles.items():
            if len(finger.attachment.attachment_points_idx) == 0:
                raise RuntimeError(f"No gel pad attachment points for {side}. Check PhysX scene queries.")
        for seed in range(start, start + config["episodes"]):
            task.reset(seed=seed, instructions=[TASKS[name]])
            if not task.plan_success:
                task.clean_cache(result="error")
                raise RuntimeError(f"Pre-move planning failed for seed {seed}")
            task.mean_steps = task.cfg.step_lim
            while task.take_action_cnt < task.cfg.step_lim:
                run_chunk(task, name, predict)
                if task.eval_success or task.check_early_stop():
                    break
            results[seed] = bool(task.eval_success)
            task.clean_cache(result="success" if results[seed] else "failed")
            successes = sum(results.values())
            summary = dict(task=name, successes=successes, episodes=len(results), results=results)
            (output / "results.json").write_text(json.dumps(summary, indent=2))
            print(f"{name} seed {seed}: {successes}/{len(results)} successful", flush=True)
    finally:
        task.close()
