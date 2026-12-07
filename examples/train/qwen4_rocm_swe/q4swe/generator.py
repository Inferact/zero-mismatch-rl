"""SWEGymGenerator: SkyRLGymGenerator + the per-turn bits the `swe` env needs (multi-turn, token-in/token-out).

Token handling is the parent's, unchanged (generator.use_conversation_multi_turn=true, no custom chat template, so
_update_agent_loop_state_with_multiturn_chat_template): every turn appends the vLLM output ids verbatim (incl. the
sampled <|im_end|>; loss_mask 1, rollout logprob = vLLM's) followed by the observation ids, tokenized once via the
chat template against the fixed base conversation (loss_mask 0, logprob 0.0). History is never re-tokenized.

Added here, only for env_class == "swe" (other envs take the parent's path untouched):
1. The engine client is wrapped so each agent loop records the stop_reason of its last engine call in a per-task
   holder (contextvar); the env reads it to end the episode on a turn cut at max_generate_length (reward 0).
2. Per-turn seeds, when SKYRL_PER_REQUEST_SEED is set: seed = blake2b(base, call key, session id, turn), with
   call key = "<training_phase>:<global_step>" from the batch metadata (not a process counter), session id =
   "<uid>_<repetition>" and turn = index of the engine call within the trajectory. None of these depends on the order
   in which concurrent trajectories reach the engine (the client's own per-call counter does, since sandbox commands
   take variable time) or on how many generate() calls ran before (evals, retries, a resume), so a seeded rerun
   repeats. The client skips its own seeding when "seed" is already present.
3. Q4SWE_TRAJ_DUMP=<dir>: one JSON line per trajectory to <dir>/traj_<phase>_<step>.jsonl: prompt_ids, response_ids,
   loss_mask, rollout_logprobs, reward, stop_reason, per-turn (ctx_len, out_len, stop_reason, seed), env metrics, end
   reason, verify line (for probe reports and the multi-turn replay gates).
4. The env is always closed (sandbox killed) when the agent loop exits, including on errors and on a context
   overflow; leftovers of this run tag are reaped at start.
"""

import contextvars
import hashlib
import json
import os
import time
from typing import Any, Dict, Optional

from loguru import logger

from skyrl.train.generators.skyrl_gym_generator import SkyRLGymGenerator

_TURN: contextvars.ContextVar = contextvars.ContextVar("q4swe_turn", default=None)


def _seed(base: int, call: str, session: str, turn: int) -> int:
    h = hashlib.blake2b(f"{base}:swe:{call}:{session}:{turn}".encode(), digest_size=4).digest()
    return int.from_bytes(h, "little") & 0x7FFFFFFF


class _Client:
    """Forwards everything to the real client; generate() also fills the calling agent loop's turn holder."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, k):
        return getattr(self._inner, k)

    async def generate(self, engine_input, **kw):
        h = _TURN.get()
        if h is not None and h.get("seed_base") is not None:
            sp = dict(engine_input.get("sampling_params") or {})
            if "seed" not in sp:
                sp["seed"] = _seed(h["seed_base"], h["call"], h["session"], h["turn"])
                engine_input = dict(engine_input, sampling_params=sp)
                h.setdefault("seeds", []).append(sp["seed"])
        out = await self._inner.generate(engine_input, **kw)
        if h is not None:
            h["stop_reason"] = out["stop_reasons"][0]
            h["turn"] += 1
            h.setdefault("turns", []).append({"ctx": len(engine_input["prompt_token_ids"][0]),
                                              "out": len(out["response_ids"][0]), "stop": out["stop_reasons"][0],
                                              "seed": (engine_input.get("sampling_params") or {}).get("seed")})
        return out


class SWEGymGenerator(SkyRLGymGenerator):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.inference_engine_client = _Client(self.inference_engine_client)
        sb = os.environ.get("SKYRL_PER_REQUEST_SEED")
        self._q4_seed_base = int(sb) if sb not in (None, "") else None
        try:
            from q4swe import sandbox

            left = sandbox.reap(sandbox.RUN)
            logger.info(f"[q4swe] SWEGymGenerator ready (run={sandbox.RUN}, seed_base={self._q4_seed_base}); "
                        f"reaped {len(left)} leftover sandboxes of this run")
        except Exception as e:
            logger.warning(f"[q4swe] reap at start failed: {e!r}")

    async def generate(self, input_batch, disable_tqdm: bool = False):
        bm = input_batch.get("batch_metadata", None)
        self._q4_call = f"{getattr(bm, 'training_phase', 'train')}:{getattr(bm, 'global_step', None)}"
        return await super().generate(input_batch, disable_tqdm)

    async def agent_loop(self, prompt, env_class, env_extras: Dict[str, Any], *a, trajectory_id=None, **kw):
        if env_class != "swe":
            return await super().agent_loop(prompt, env_class, env_extras, *a, trajectory_id=trajectory_id, **kw)
        if trajectory_id is not None:
            session = f"{trajectory_id.instance_id}_{trajectory_id.repetition_id}"
        else:  # agent loops start in batch order (their first await is the env init), so this is deterministic
            self._q4_anon = getattr(self, "_q4_anon", 0) + 1
            session = f"anon{self._q4_anon}_{hashlib.sha1(repr(prompt).encode()).hexdigest()[:12]}"
        holder: Dict[str, Optional[Any]] = {"turn": 0, "stop_reason": None, "session": session,
                                            "call": getattr(self, "_q4_call", "none"), "seed_base": self._q4_seed_base}
        env_extras = dict(env_extras, _q4_turn=holder)
        tok = _TURN.set(holder)
        t0 = time.time()
        try:
            res = await super().agent_loop(prompt, env_class, env_extras, *a, trajectory_id=trajectory_id, **kw)
            if os.environ.get("Q4SWE_TRAJ_DUMP"):
                try:
                    self._q4_dump(holder, res, t0)
                except Exception as e:
                    logger.warning(f"[q4swe] trajectory dump failed: {e!r}")
            return res
        finally:
            _TURN.reset(tok)
            env = holder.get("env")
            if env is not None and not env.closed:
                await self._run_in_executor_if_available(env.close)

    def _q4_dump(self, h, res, t0):
        env = h.get("env")
        d = os.environ["Q4SWE_TRAJ_DUMP"]
        os.makedirs(d, exist_ok=True)
        phase, step = (str(h["call"]).split(":", 1) + ["none"])[:2]
        rec = {
            "session": h["session"], "call": h["call"],
            "task_id": getattr(env, "task_id", None), "family": (getattr(env, "task", None) or {}).get("family"),
            "end_reason": getattr(env, "end_reason", None) or "closed", "verify": getattr(env, "verify_line", ""),
            "env_metrics": res.env_metrics, "turns": h.get("turns", []), "wall_s": round(time.time() - t0, 2),
            "reward": float(sum(res.reward)) if isinstance(res.reward, list) else float(res.reward),
            "stop_reason": res.stop_reason, "prompt_ids": list(res.prompt_ids), "response_ids": list(res.response_ids),
            "loss_mask": list(res.loss_mask), "rollout_logprobs": list(res.rollout_logprobs or []),
        }
        with open(os.path.join(d, f"traj_{phase}_{step}.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
