"""Rollout-only SWE probe (base pass@k): python -m q4swe.probe <SkyRL overrides>
= SkyRL's EvalOnlyEntrypoint (main_generate.py) with SWEGymGenerator and env "swe" registered in the Ray task.
Set data.val_data=[<probe parquet>], environment.env_class=swe, generator.eval_n_samples_per_prompt=4,
generator.eval_sampling_params.* (logprobs=0, max_generate_length=2048), trainer.dump_eval_results=true.
No trainer, no weight sync: only the inference engines are started.

Q4SWE_SEED_CALL (eval-only knob, default unset = unchanged): overrides the per-request seed key's call part, which is
otherwise "<phase>:<global_step>" = "eval:None" here. E.g. Q4SWE_SEED_CALL=eval:20 reproduces the seed schedule of an
RL run's step-20 eval (same base seed, sessions, turns), for a base noise floor on identical seeds. Probe only: the RL
entrypoint (q4swe.main) never reads it."""

import asyncio
import sys

import ray
from loguru import logger

from skyrl.backends.skyrl_train.inference_servers.utils import resolve_policy_model_name
from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.entrypoints.main_generate import EvalOnlyEntrypoint
from skyrl.train.utils.utils import initialize_ray, validate_generator_cfg


def _generator_cls():
    import os

    from q4swe.generator import SWEGymGenerator

    call = os.environ.get("Q4SWE_SEED_CALL")
    if not call:
        return SWEGymGenerator

    class _FixedCallGenerator(SWEGymGenerator):
        """generate() assigns self._q4_call from the batch metadata; this keeps the knob's value instead."""

        @property
        def _q4_call(self):
            return call

        @_q4_call.setter
        def _q4_call(self, _v):
            pass

    logger.info(f"[q4swe] probe seed call key fixed to {call!r} (Q4SWE_SEED_CALL)")
    return _FixedCallGenerator


class SWEProbe(EvalOnlyEntrypoint):
    def get_generator(self, cfg, tokenizer, inference_engine_client):
        return _generator_cls()(generator_cfg=cfg.generator, skyrl_gym_cfg=cfg.environment.skyrl_gym,
                               inference_engine_client=inference_engine_client, tokenizer=tokenizer,
                               policy_model_name=resolve_policy_model_name(cfg))


@ray.remote(num_cpus=1)
def probe_entrypoint(cfg):
    import q4swe

    q4swe.register()
    exp = SWEProbe(cfg)
    client = exp.get_inference_client()
    return asyncio.run(exp.run(client))


def main() -> None:
    cfg = SkyRLTrainConfig.from_cli_overrides(sys.argv[1:])
    validate_generator_cfg(cfg)
    initialize_ray(cfg)
    metrics = ray.get(probe_entrypoint.remote(cfg))
    logger.info(f"[q4swe] probe metrics: {metrics}")


if __name__ == "__main__":
    main()
