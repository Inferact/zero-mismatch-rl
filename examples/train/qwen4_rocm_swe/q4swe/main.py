"""SWE entrypoint: python -m q4swe.main <SkyRL overrides>  (environment.env_class=swe, generator.batched=false, ...)

BasePPOExp with two changes, both only for this entrypoint (the image's SkyRL tree is untouched):
- the generator is q4swe.generator.SWEGymGenerator (SkyRLGymGenerator + per-turn stop_reason/seed + sandbox cleanup);
- env "swe" is registered inside the Ray task that builds the generator.
The trainer is the plain RayPPOTrainer: DAPOTrainer's soft overlong punishment measures the whole multi-turn response
(obs tokens included) against the per-turn max_generate_length, which is wrong for multi-turn. DAPO's loss settings
(clip-higher, token-mean, dynamic sampling) are config and still apply.
"""

import sys

import ray

from skyrl.backends.skyrl_train.inference_servers.utils import resolve_policy_model_name
from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.entrypoints.main_base import BasePPOExp
from skyrl.train.utils import initialize_ray, validate_cfg


class SWEExp(BasePPOExp):
    def get_generator(self, cfg, tokenizer, inference_engine_client):
        from q4swe.generator import SWEGymGenerator

        return SWEGymGenerator(
            generator_cfg=cfg.generator,
            skyrl_gym_cfg=cfg.environment.skyrl_gym,
            inference_engine_client=inference_engine_client,
            tokenizer=tokenizer,
            policy_model_name=resolve_policy_model_name(cfg),
        )


def _patch_resume_log():
    """Log (and with Q4SWE_EXPECT_RESUME_STEP, assert) the resumed trainer state before the first step:
    trainer_state global_step and the epoch SkyRL resumes in (start_epoch = global_step // len(train_dataloader))."""
    import inspect
    import os

    from loguru import logger
    from skyrl.train.trainer import RayPPOTrainer

    if getattr(RayPPOTrainer, "_q4_resume_patched", False):
        return
    orig = RayPPOTrainer.load_checkpoints

    def load_checkpoints(self, *a, **k):
        out = orig(self, *a, **k)
        step = out[0] if isinstance(out, tuple) else out
        n = len(self.train_dataloader)
        msg = (f"Q4SWE_RESUME trainer_state global_step={step} dataloader_len={n} start_epoch_index={step // n} "
               f"(epoch {step // n + 1} of {self.cfg.trainer.epochs}) next_step={step + 1} "
               f"total_training_steps={self.total_training_steps}")
        logger.info(msg)
        print(msg, flush=True)
        want = os.environ.get("Q4SWE_EXPECT_RESUME_STEP")
        if want is not None and int(step) != int(want):
            raise RuntimeError(f"Q4SWE_RESUME expected global_step {want}, loaded {step}; refusing to train")
        if step and step % n == 0:
            # Resume exactly at an epoch boundary. Two checkpoint states occur (CPU-verified, SkyRL loader, 8 workers):
            # - saved inside the loop at the epoch's last batch: _iterator_finished False; the first pass after
            #   load_state_dict yields 0 batches (a resume from such a checkpoint trained 0 steps) -> drain that empty
            #   pass;
            # - saved after an exhausted pass (e.g. a re-save of that checkpoint): _iterator_finished True; the first
            #   pass is already a full new epoch -> do NOT drain (draining would skip the whole epoch).
            finished = bool(self.train_dataloader.state_dict().get("_iterator_finished"))
            if finished:
                msg = "Q4SWE_RESUME epoch-boundary resume: loader state already finished -> next pass is a full epoch (no drain)"
            else:
                k = sum(1 for _ in self.train_dataloader)
                if k:
                    raise RuntimeError(f"Q4SWE_RESUME expected an empty end-of-epoch pass, got {k} batches; refusing")
                msg = "Q4SWE_RESUME epoch-boundary resume: drained the empty end-of-epoch pass (0 batches)"
            logger.info(msg)
            print(msg, flush=True)
        return out

    orig_train = RayPPOTrainer.train
    assert inspect.iscoroutinefunction(orig_train), "RayPPOTrainer.train is expected to be async"

    async def train(self, *a, **k):  # RayPPOTrainer.train is a coroutine (main_base awaits it)
        out = await orig_train(self, *a, **k)
        total = self.total_training_steps or 0
        # global_step ends at total + 1 after a full run (it is incremented past the last step)
        if self.global_step < total:
            raise RuntimeError(f"Q4SWE trained only up to global_step {self.global_step} of {total}; failing the run")
        msg = f"Q4SWE_TRAIN_COMPLETE global_step={self.global_step} total_training_steps={total}"
        logger.info(msg)
        print(msg, flush=True)
        return out

    RayPPOTrainer.load_checkpoints = load_checkpoints
    RayPPOTrainer.train = train
    RayPPOTrainer._q4_resume_patched = True


@ray.remote(num_cpus=1)
def skyrl_entrypoint(cfg):
    import q4swe

    q4swe.register()
    _patch_resume_log()
    SWEExp(cfg).run()


def main() -> None:
    cfg = SkyRLTrainConfig.from_cli_overrides(sys.argv[1:])
    validate_cfg(cfg)
    initialize_ray(cfg)
    ray.get(skyrl_entrypoint.remote(cfg))


if __name__ == "__main__":
    main()
