from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..agents.baselines import BRPSBaselineAgent, LYADRLBaselineAgent, RandomFeasibleAgent
from ..agents.ppo import PPOAgent
from ..data.shanghai import WorkloadTrace
from ..envs.iot_edge_cloud import IoTEdgeCloudEnv
from ..utils.config import deep_set
from ..utils.seeding import set_global_seed


def build_workload(config: dict[str, Any], synthetic: bool, seed: int) -> WorkloadTrace:
    """بر اساس حالت اجرا، trace واقعی یا مصنوعی را آماده می‌کند."""
    if synthetic:
        return WorkloadTrace.synthetic(
            steps=int(config["environment"]["simulation_steps"]),
            sources=int(config["data"]["synthetic_sources"]),
            base_arrival_rate=float(config["data"]["synthetic_base_arrival_rate"]),
            seed=seed,
        )
    trace = WorkloadTrace.from_file(config["data"]["processed_path"])
    override = config["data"].get("real_arrival_rate_override")
    if override is not None:
        trace = scale_trace_arrival_rate(trace, float(override))
    return trace


def scale_trace_arrival_rate(trace: WorkloadTrace, target_rate: float) -> WorkloadTrace:
    """میانگین arrival_count یک trace واقعی را بدون تغییر الگوی نسبی زمانی به نرخ هدف مقیاس می‌کند."""
    frame = trace.frame.copy()
    if frame.empty:
        return WorkloadTrace(frame)
    grouped = frame.groupby("step")["arrival_count"].sum()
    current_mean = float(grouped.mean()) if len(grouped) else 1.0
    factor = target_rate / max(current_mean, 1e-6)
    frame["arrival_count"] = np.maximum(1, np.rint(frame["arrival_count"] * factor)).astype(int)
    max_count = max(1, int(frame["arrival_count"].max()))
    frame["normalized_demand"] = frame["arrival_count"] / max_count
    return WorkloadTrace(frame)


def train_hilac(
    config: dict[str, Any],
    synthetic: bool = False,
    training_steps: int | None = None,
    checkpoint_path: str | Path | None = None,
) -> tuple[PPOAgent, pd.DataFrame]:
    """عامل HiLAC-DLM را آموزش می‌دهد و لاگ واقعی اجرای شبیه‌ساز را برمی‌گرداند."""
    seed = int(config.get("seed", 42))
    set_global_seed(seed)
    workload = build_workload(config, synthetic, seed)
    env = IoTEdgeCloudEnv(config, workload, seed=seed)
    agent = PPOAgent(env, config)

    total_steps = int(training_steps or config["training"]["total_steps"])
    rollout_size = int(config["training"]["rollout_size"])
    observation, _ = env.reset(seed=seed)
    hidden = agent.initial_hidden()
    logs: list[dict[str, float | int]] = []
    episode = 0

    for global_step in range(total_steps):
        masks = env.get_action_masks()
        hidden_before = hidden.detach().cpu().numpy()[:, 0, :]
        action, log_prob, value, next_hidden, _ = agent.select_action(
            observation,
            hidden,
            masks,
            deterministic=False,
        )
        next_observation, reward, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)

        agent.buffer.add(
            observation=observation,
            action=action,
            masks=masks,
            hidden=hidden_before,
            log_prob=log_prob,
            value=value,
            reward=reward,
            done=done,
        )

        row = dict(info)
        row["global_step"] = global_step
        row["episode"] = episode
        logs.append(row)

        observation = next_observation
        hidden = next_hidden.detach()

        if len(agent.buffer) >= rollout_size:
            last_value = 0.0 if done else agent.estimate_value(observation, hidden)
            losses = agent.update(last_value=last_value)
            logs[-1].update(losses)

        if done:
            episode += 1
            episode_seed = seed + episode
            observation, _ = env.reset(seed=episode_seed)
            hidden = agent.initial_hidden()

    if len(agent.buffer) > 0:
        last_value = agent.estimate_value(observation, hidden)
        losses = agent.update(last_value=last_value)
        if logs:
            logs[-1].update(losses)

    final_path = Path(checkpoint_path or config["training"]["checkpoint_path"])
    agent.save(final_path)

    frame = pd.DataFrame(logs)
    output_dir = Path(config["experiment"]["output_dir"]) / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "training_log.csv", index=False)
    return agent, frame


def evaluate_hilac(
    config: dict[str, Any],
    checkpoint_path: str | Path,
    synthetic: bool = False,
    episodes: int | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """یک checkpoint را بدون اکتشاف و با چند seed ارزیابی می‌کند."""
    base_seed = int(config.get("seed", 42) if seed is None else seed)
    episodes = int(episodes or config["experiment"]["evaluation_episodes"])
    rows: list[dict[str, float | int | str]] = []

    for episode in range(episodes):
        episode_seed = base_seed + episode
        workload = build_workload(config, synthetic, episode_seed)
        env = IoTEdgeCloudEnv(config, workload, seed=episode_seed)
        agent = PPOAgent(env, config)
        agent.load(checkpoint_path)
        observation, _ = env.reset(seed=episode_seed)
        hidden = agent.initial_hidden()
        done = False

        while not done:
            masks = env.get_action_masks()
            action, _, _, hidden, _ = agent.select_action(
                observation,
                hidden,
                masks,
                deterministic=True,
            )
            observation, _, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            row = dict(info)
            row["episode"] = episode
            row["method"] = "HiLAC-DLM"
            rows.append(row)

    return pd.DataFrame(rows)


def evaluate_baseline(
    config: dict[str, Any],
    method: str,
    synthetic: bool = False,
    episodes: int | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """یک baseline را در همان محیط و workload مشترک اجرا می‌کند."""
    base_seed = int(config.get("seed", 42) if seed is None else seed)
    episodes = int(episodes or config["experiment"]["evaluation_episodes"])
    rows: list[dict[str, float | int | str]] = []

    method_lower = method.lower()
    for episode in range(episodes):
        episode_seed = base_seed + episode
        workload = build_workload(config, synthetic, episode_seed)
        env = IoTEdgeCloudEnv(config, workload, seed=episode_seed)
        if method_lower == "lyadrl":
            baseline = LYADRLBaselineAgent()
            method_label = "LYADRL"
        elif method_lower == "brps":
            baseline = BRPSBaselineAgent()
            method_label = "BRPS"
        elif method_lower == "random":
            baseline = RandomFeasibleAgent(seed=episode_seed)
            method_label = "Random"
        else:
            raise ValueError("روش baseline باید یکی از lyadrl، brps یا random باشد.")

        observation, _ = env.reset(seed=episode_seed)
        done = False
        while not done:
            action = baseline.act(env)
            observation, _, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            row = dict(info)
            row["episode"] = episode
            row["method"] = method_label
            rows.append(row)

    return pd.DataFrame(rows)


def summarize_evaluation(frame: pd.DataFrame) -> dict[str, float]:
    """سه معیار اصلی و چند شاخص کمکی را در سطح کل اجرا خلاصه می‌کند."""
    if frame.empty:
        return {
            "freshness": float("nan"),
            "delay": float("nan"),
            "energy": float("nan"),
            "traffic": float("nan"),
            "storage_pressure": float("nan"),
            "reliability": float("nan"),
        }
    return {
        "freshness": float(frame["freshness"].mean()),
        "delay": float(frame["delay"].mean()),
        "energy": float(frame["energy"].mean()),
        "traffic": float(frame["traffic"].mean()),
        "storage_pressure": float(frame["storage_pressure"].mean()),
        "reliability": float(frame["reliability"].mean()),
    }


def run_scenario(
    base_config: dict[str, Any],
    scenario: dict[str, Any],
    checkpoint_path: str | Path,
    synthetic: bool = False,
) -> pd.DataFrame:
    """یک سناریوی فصل چهارم را برای HiLAC-DLM، LYADRL و BRPS اجرا می‌کند."""
    rows: list[dict[str, float | int | str]] = []
    parameter = str(scenario["parameter"])
    values = list(scenario["values"])
    seeds = list(base_config["experiment"].get("seeds", [base_config.get("seed", 42)]))

    for value in values:
        config = deep_set(base_config, parameter, value)
        if not synthetic and parameter == "data.synthetic_base_arrival_rate":
            config = deep_set(config, "data.real_arrival_rate_override", value)
        for seed in seeds:
            local_config = deepcopy(config)
            local_config["seed"] = int(seed)

            hilac_frame = evaluate_hilac(
                local_config,
                checkpoint_path,
                synthetic=synthetic,
                episodes=1,
                seed=int(seed),
            )
            for method_name, frame in (
                ("HiLAC-DLM", hilac_frame),
                ("LYADRL", evaluate_baseline(local_config, "lyadrl", synthetic, 1, int(seed))),
                ("BRPS", evaluate_baseline(local_config, "brps", synthetic, 1, int(seed))),
            ):
                summary = summarize_evaluation(frame)
                rows.append(
                    {
                        "scenario": scenario["name"],
                        "parameter": parameter,
                        "value": value,
                        "seed": seed,
                        "method": method_name,
                        **summary,
                    }
                )

    result = pd.DataFrame(rows)
    output_dir = Path(base_config["experiment"]["output_dir"]) / "aggregated"
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / f"scenario_{scenario['name']}.csv", index=False)
    return result
