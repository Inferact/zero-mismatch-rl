# Qwen4-35B-A3B on ROCm (MI355X): batch-invariant multi-turn SWE RL

One 8 x MI355X node: 4 mLite FSDP2 trainer ranks and 4 vLLM TP1 engines, as in [`../qwen4_rocm`](../qwen4_rocm/README.md),
plus one docker sandbox per trajectory. The agent works on SWE-smith tasks for up to 50 turns and 32K tokens. The
rollout log-probs of every model-written token equal the trainer's bitwise; `bit_mismatch` must stay 0 at every step.
Results: [`cases/qwen4-35b-a3b/rocm.md`](https://github.com/Inferact/zero-mismatch-rl/blob/main/cases/qwen4-35b-a3b/rocm.md#agentic-swe-rl) on `main`.

SkyRL is unchanged. Everything SWE-specific is in `q4swe/`, which `run_swe_qwen4_rocm.sh` puts on `PYTHONPATH`:

| file | what |
|---|---|
| `q4swe/main.py` | entry point: `BasePPOExp` with `SWEGymGenerator`, env `swe` registered in the Ray task; resume checks |
| `q4swe/generator.py` | `SWEGymGenerator`: `SkyRLGymGenerator` plus per-turn stop reason, per-turn seeds, trajectory dump, sandbox cleanup |
| `q4swe/env.py` | the `swe` skyrl-gym env: protocol, episode ends, reward |
| `q4swe/sandbox.py` | docker sandboxes: limits, timeouts, exec-error handling, leftover reaping |
| `q4swe/prompts.py` | system and task prompt |
| `q4swe/gitclean.py` | optional git-history cleanup with fixed git dates (`Q4SWE_GIT_CLEAN=1`); CPU test `test_gitclean.py` |
| `tests/` | CPU tests for the verify script and observation format, docker tests for the sandbox, and `swesmith_gold.py`, a gold / empty check on SWE-smith tasks |
| `q4swe/verified.py` | SWE-bench Verified grading with the official `swebench` eval script and log parser |
| `q4swe/probe.py` | rollout-only evaluation (base model pass@k, no trainer) |
| `run_swe_qwen4_rocm.sh` | the 40-step run's configuration, with a config check (`DRY=1`) |

## Token-in, token-out

The generator runs with `generator.use_conversation_multi_turn=true`, `generator.batched=false` and no custom chat
template. Each turn appends the engine's output ids verbatim, including the sampled `<|im_end|>`, with the engine's
log-probs and loss mask 1. The observation is tokenized once and appended as the next user turn with loss mask 0.
History is never re-tokenized, so the trainer scores exactly the sequence the engine sampled.
Minimal agents that keep the conversation as text and re-tokenize it each turn cannot be bitwise on-policy.

## Protocol and episode ends

Each reply holds a short THOUGHT and exactly one ` ```bash ` block (mini-swe-agent style, so no tool-call parser). The
env runs the command in the sandbox (fresh `bash -c` in `/testbed`) and returns the exit code, stdout and stderr, each
cut to 4,000 characters. Thinking is off (`enable_thinking: false`).

| end | reward |
|---|---|
| `submit`: the command's first output line is `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` | verify: 1 iff every FAIL_TO_PASS and PASS_TO_PASS test passes |
| `no_bash_twice`: two replies in a row without a bash block | verify |
| `max_turns` (50), `turn_overflow` (a reply cut at 2,048 tokens), `traj_timeout` (3,600 s) | 0, no verify |
| context full (`generator.max_input_length`), `setup_failed`, `sandbox_error` (3 exec errors) | 0 |

Overflows count as reward 0; they are not dropped from the batch, and the run script asserts that
`zero_reward_on_non_stop` and `apply_overlong_filtering` are off. Verify runs in the agent's own sandbox after the hidden
test files are restored, from a script file the agent never saw. A test counts as passed if pytest reports it PASSED or
XFAIL and never FAILED or ERROR (so a teardown error is a failure).

`build_verify` and the sandbox's I/O helpers (`fmt`, `put_files`, `exec_raw`) were re-implemented after the run, with
the same interface and observation format. The new verify script passes the gold patch 3 / 3 times and fails the
unchanged bug 3 / 3 times on three SWE-smith tasks (`tests/swesmith_gold.py`); it has not been used for an RL run yet.

## Sandboxes

One container per trajectory: `--network none`, 2 CPUs, 8 GB memory (no swap), 512 pids, docker-init as PID 1, no core
dumps, auto-remove, never privileged and no host mounts. Per-command timeout 180 s (`timeout -k 2`), setup 300 s,
verify 900 s. Only the generator process talks to the docker daemon. Sandboxes are named `q4swe-sbx-<run>-...` and
labelled; `python -m q4swe.sandbox reap --run <run>` removes leftovers (it also runs at generator start and exit).

A docker API error while reading a command's output (seen once: `"32 is not a valid stream"` from docker-py's demux) is
returned to the agent as an error observation instead of raising; the third one in a trajectory ends it with
`sandbox_error`, reward 0. The command is not retried, because it may already have run.

## Repeatable rollouts

With `SKYRL_PER_REQUEST_SEED` set, every engine call gets
`seed = blake2b(base, "<phase>:<global_step>", "<instance>_<repetition>", turn)`. None of the parts depends on the order
in which concurrent trajectories reach the engine, so a rerun from the same checkpoint draws the same seeds. The policy
side is then a function of the weights and the context: in a redo of one training step, every trajectory was bitwise
equal up to the first observation token the sandbox wrote differently. Pytest timings, object addresses and git commit
hashes were the sources. `Q4SWE_GIT_CLEAN=1` fixes git author and committer names and dates, which removes the hash
source; it also folds the repo history into one commit (needs `base_commit` in the row), so the agent cannot read the fix
from later commits. The SWE-smith run below ran with it off.

`probe.py` with `Q4SWE_SEED_CALL=eval:<step>` gives the base model the seeds of the RL run's step-`<step>` eval, for a
seed-matched baseline.

## Task rows

Parquet, one row per task: `prompt` (ignored by default; the env builds it from `problem_statement`), `env_class="swe"`,
`data_source`, and `extras` (dict or JSON) with:
- `instance_id`, `image`, `workdir` (`/testbed`), `problem_statement`;
- `setup_cmds`: for SWE-smith, apply the task's bug patch and fold it into the image's single commit, so git history
  does not show it;
- `FAIL_TO_PASS`, `PASS_TO_PASS`, `test_files`, optional `test_cmd` or a full `verify_script` (exit 0 = pass);
- optional `cpus`, `mem`, `pids`, `cmd_timeout`, `setup_timeout`, `verify_timeout`.

SWE-bench Verified rows add `repo`, `version`, `eval_script`, `log_parser` and `eval_type` and are graded by
`verified.py` (needs `swebench>=5`; `Q4SWE_PYLIB` appends it to `sys.path` after site-packages).

Keep only tasks whose gold patch passes 3 out of 3 times in a network-free sandbox under the limits above. The run used
370 such tasks from 19 permissively licensed Python repositories in SWE-smith: 48 held out (round-robin over repos)
and 322 for training.

## Tests

```bash
pip install pytest docker
Q4SWE_SKYRL=/path/to/SkyRL python -m pytest -p no:cacheprovider tests/test_build_verify.py tests/test_fmt.py
Q4SWE_SKYRL=/path/to/SkyRL Q4SWE_SBX_PREFIX=q4swe-test-sbx- python -m pytest -p no:cacheprovider tests/test_sandbox_docker.py
python test_gitclean.py
```

## Run

```bash
export MODEL=/path/to/Qwen4-35B-A3B TRAIN_DATA=/path/to/train.parquet VAL_DATA=/path/to/heldout.parquet OUT=/path/to/out
pip install docker
DRY=1 bash examples/train/qwen4_rocm_swe/run_swe_qwen4_rocm.sh   # config check only
bash examples/train/qwen4_rocm_swe/run_swe_qwen4_rocm.sh
```

16 tasks x 4 samples per step, 40 steps (2 epochs of 322 tasks), GRPO with std-normalized advantages, dual-clip
(0.2 / 0.28, c = 10), `token_mean_legacy`, no KL, no entropy loss, lr 1e-6, T = 1, top_p 1, `min_tokens=0`;
checkpoint and held-out eval (48 x 4) every 10 steps. `trainer.max_tokens_per_microbatch=32768`; peak trainer memory
was 225.5 GiB per GPU. The plain `RayPPOTrainer` is used: DAPO's soft overlong penalty measures the whole multi-turn
response (observations included) against the per-turn limit.

`Q4SWE_TRAJ_DUMP` writes one JSON line per trajectory (ids, loss mask, rollout log-probs, per-turn context length,
output length, stop reason and seed); the multi-turn gates in
[`cases/qwen4-35b-a3b/rocm/tests/swe`](https://github.com/Inferact/zero-mismatch-rl/tree/main/cases/qwen4-35b-a3b/rocm/tests/swe) read it.

## Resume

`main.py` logs the resumed `global_step` and, with `Q4SWE_EXPECT_RESUME_STEP`, refuses a different one. At an epoch
boundary SkyRL's restored loader can yield an empty first pass (when the checkpoint was saved inside the loop at the
epoch's last batch); `main.py` drains it only in that case. The run also fails, instead of exiting 0, if it stops before
the configured step count.
