"""Load a lerobot SmolVLA checkpoint and pull out what the engine needs from its processors."""

from __future__ import annotations

from pathlib import Path

import torch

from smolvla_rt.engine import EngineConfig, SmolVLAEngine

DEFAULT_REPO = "lerobot/svla_so101_pickplace"
# The five episodes held out by the so-101 fine-tuning run (split_episodes(50, 0.1, seed=0)).
HELD_OUT_EPISODES = [1, 14, 28, 36, 43]
LANG_TOKENS = "observation.language.tokens"
LANG_MASK = "observation.language.attention_mask"


def load_policy(checkpoint: str | Path, device: str = "cuda"):
    """Policy plus pre/post-processors from a directory written by ``save_pretrained``."""
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    path = str(checkpoint)
    if not Path(path).is_dir():
        raise FileNotFoundError(f"checkpoint directory {path} does not exist")
    policy = SmolVLAPolicy.from_pretrained(path).to(device).eval()
    pre, post = make_pre_post_processors(
        policy.config, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": device}}
    )
    return policy, pre, post


def _find_step(pipeline, attr: str, key: str):
    for step in pipeline.steps:
        stats = getattr(step, attr, None)
        if isinstance(stats, dict) and key in stats:
            return step
    raise KeyError(f"no processor step holds {attr}[{key!r}]")


def normalization_stats(pre, post) -> dict[str, torch.Tensor | float]:
    """MEAN_STD statistics for the state (preprocessor) and the action (postprocessor)."""
    norm = _find_step(pre, "_tensor_stats", "observation.state")
    unnorm = _find_step(post, "_tensor_stats", "action")
    s, a = norm._tensor_stats["observation.state"], unnorm._tensor_stats["action"]
    return {
        "state_mean": s["mean"].float().flatten(),
        "state_std": s["std"].float().flatten(),
        "action_mean": a["mean"].float().flatten(),
        "action_std": a["std"].float().flatten(),
        "eps": float(norm.eps),
    }


def dummy_observation(policy, task: str) -> dict:
    cfg = policy.config
    obs = {k: torch.zeros(1, *cfg.input_features[k].shape) for k in cfg.image_features}
    obs["observation.state"] = torch.zeros(1, *cfg.input_features["observation.state"].shape)
    obs["task"] = [task]
    return obs


def task_tokens(pre, policy, task: str) -> torch.Tensor:
    """The prompt exactly as the preprocessor tokenizes it (newline appended, max length), padding removed."""
    out = pre(dummy_observation(policy, task))
    tokens, mask = out[LANG_TOKENS][0], out[LANG_MASK][0].bool()
    return tokens[mask].cpu()


def build_engine(policy, pre, post, task: str, cfg: EngineConfig | None = None) -> SmolVLAEngine:
    return SmolVLAEngine(policy, task_tokens(pre, policy, task), normalization_stats(pre, post), cfg)


def open_dataset(repo_id: str, episodes: list[int] | None, policy):
    """LeRobotDataset returning uint8 frames plus the next ``chunk_size`` actions for every frame."""
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(repo_id)
    delta = resolve_delta_timestamps(policy.config, meta)
    return LeRobotDataset(repo_id, episodes=episodes, delta_timestamps=delta, return_uint8=True)


def frame(sample: dict, camera_keys: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """(n_cam, 3, H, W) uint8 images in the policy's camera order and the (state_dim,) raw state."""
    images = torch.stack([sample[k] for k in camera_keys])
    state = sample["observation.state"].reshape(-1).float()
    return images, state


def reference_batch(sample: dict, camera_keys: list[str]) -> dict:
    """The same frame as lerobot's own inference path sees it: float images in [0, 1], batch of one."""
    obs = {k: sample[k][None].float() / 255.0 for k in camera_keys}
    obs["observation.state"] = sample["observation.state"].reshape(1, -1).float()
    obs["task"] = [sample["task"]]
    return obs
