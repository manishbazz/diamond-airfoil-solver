import numpy as np

from diamond_cfd.aero import evaluate
from diamond_cfd.env import DesignSpace, DiamondAirfoilEnv, EnvConfig
from diamond_cfd.geometry import DiamondAirfoil


def test_env_api_and_reward():
    env = DiamondAirfoilEnv(EnvConfig(mach=3.0, fidelity="theory"))
    obs, info = env.reset(seed=1)
    assert obs.shape == env.observation_space.shape
    for _ in range(env.cfg.horizon):
        obs, rew, term, trunc, info = env.step(env.action_space.sample())
        assert np.isfinite(rew)
        if term or trunc:
            break
    assert trunc or term


def test_gymnasium_checker():
    from gymnasium.utils.env_checker import check_env
    check_env(DiamondAirfoilEnv(EnvConfig(fidelity="theory")), skip_render_check=True)


def test_invalid_design_penalised():
    space = DesignSpace(design="symmetric", thickness=(0.3, 0.4), alpha=(10, 20))
    env = DiamondAirfoilEnv(EnvConfig(mach=1.3, fidelity="theory", space=space))
    env.reset(seed=0, options={"x": [0.4, 0.5, 20]})
    _, rew, term, _, info = env.step(np.zeros(3))
    assert term and rew == env.cfg.invalid_reward and not info["valid"]


def test_friction_increases_drag_and_euler_agrees():
    af = DiamondAirfoil.symmetric(0.06)
    th = evaluate(af, 2.5, 3.0, fidelity="theory")
    eu = evaluate(af, 2.5, 3.0, fidelity="euler", grid="coarse")
    assert th.cd_friction > 0
    assert abs(eu.l_over_d - th.l_over_d) / th.l_over_d < 0.01
