"""Smoke tests: each env builds, resets and takes a step with finite observation and reward."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
envs = pytest.importorskip("envs")

_MENAGERIE = os.environ.get("MUJOCO_MENAGERIE_PATH", os.path.expanduser("~/mujoco_menagerie"))
if not os.path.isdir(_MENAGERIE):
    pytest.skip("mujoco_menagerie not found (set MUJOCO_MENAGERIE_PATH)", allow_module_level=True)


def _one_step(env):
    obs, _ = env.reset(seed=0)
    assert np.all(np.isfinite(obs))
    obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
    assert np.all(np.isfinite(obs))
    assert np.isfinite(reward)
    assert isinstance(terminated, (bool, np.bool_)) and isinstance(truncated, (bool, np.bool_))
    env.close()


def test_reach_env():
    _one_step(envs.URReachEnv())


def test_pick_place_env():
    _one_step(envs.URPickPlaceEnv())


def test_dual_arm_env_two_arms():
    _one_step(envs.URDualArmEnv(arm_count=2))
