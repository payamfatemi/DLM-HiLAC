from copy import deepcopy

import numpy as np

from hilac_dlm.agents.ppo import PPOAgent
from hilac_dlm.data.shanghai import WorkloadTrace
from hilac_dlm.envs.iot_edge_cloud import IoTEdgeCloudEnv
from hilac_dlm.utils.config import load_yaml


def test_ppo_action_shapes():
    """تمام سرهای Actor باید به تعداد Top-K خروجی تولید کنند."""
    config = deepcopy(load_yaml("configs/default.yaml"))
    config["environment"]["simulation_steps"] = 4
    config["environment"]["top_k"] = 3
    config["environment"]["n_iot"] = 3
    config["environment"]["n_edge"] = 2
    config["model"]["hidden_dim"] = 32
    trace = WorkloadTrace.synthetic(4, 3, 6, 1)
    env = IoTEdgeCloudEnv(config, trace, seed=1)
    agent = PPOAgent(env, config, device="cpu")
    obs, _ = env.reset(seed=1)
    hidden = agent.initial_hidden()
    action, log_prob, value, _, _ = agent.select_action(obs, hidden, env.get_action_masks())
    assert action["operations"].shape == (3,)
    assert action["destinations"].shape == (3,)
    assert np.isfinite(log_prob)
    assert np.isfinite(value)
