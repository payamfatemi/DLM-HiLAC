from copy import deepcopy

import numpy as np

from hilac_dlm.agents.baselines import RandomFeasibleAgent
from hilac_dlm.data.shanghai import WorkloadTrace
from hilac_dlm.envs.iot_edge_cloud import IoTEdgeCloudEnv
from hilac_dlm.utils.config import load_yaml


def small_config():
    """تنظیمات اصلی را برای اجرای سریع تست کوچک می‌کند."""
    config = deepcopy(load_yaml("configs/default.yaml"))
    config["environment"]["simulation_steps"] = 8
    config["environment"]["top_k"] = 4
    config["environment"]["n_iot"] = 4
    config["environment"]["n_edge"] = 2
    config["data"]["synthetic_sources"] = 4
    config["data"]["synthetic_base_arrival_rate"] = 8
    return config


def test_environment_reset_and_step():
    """محیط باید observation ثابت‌طول و خروجی عددی معتبر تولید کند."""
    config = small_config()
    trace = WorkloadTrace.synthetic(8, 4, 8, 42)
    env = IoTEdgeCloudEnv(config, trace, seed=42)
    observation, info = env.reset(seed=42)
    assert observation.shape == (env.observation_dim,)
    agent = RandomFeasibleAgent(42)
    action = agent.act(env)
    next_observation, reward, terminated, truncated, next_info = env.step(action)
    assert next_observation.shape == (env.observation_dim,)
    assert np.isfinite(reward)
    assert "freshness" in next_info
    assert not truncated
