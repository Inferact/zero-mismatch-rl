"""q4swe: the `swe` skyrl-gym env, docker sandbox and SWEGymGenerator for multi-turn SWE-agentic RL on Qwen4-35B-A3B.
Put this directory on PYTHONPATH; SkyRL itself is unchanged (see ../README.md)."""


def register():
    """Register env id "swe" (idempotent). Call in every process that builds envs (the generator's Ray task)."""
    from skyrl_gym.envs.registration import register as _reg, registry

    if "swe" not in registry:
        _reg(id="swe", entry_point="q4swe.env:SWEEnv")
