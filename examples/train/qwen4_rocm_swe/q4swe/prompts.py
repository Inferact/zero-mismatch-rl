"""Prompt for the `swe` env (mini-swe-agent style protocol: THOUGHT + exactly one ```bash block per reply).

The env builds the first two messages from the task's problem statement (Q4SWE_PROMPT=env, default), so every row
format gets the same protocol text; Q4SWE_PROMPT=row uses the row's `prompt` column as is.
"""

MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

SYSTEM = (
    "You are an autonomous software engineer working in a Linux terminal. You can run shell commands to inspect, run "
    "and edit the repository.\n\n"
    "Every reply must contain a short THOUGHT explaining your reasoning, followed by exactly ONE bash code block with "
    "exactly one command (combine steps with && or ; if needed):\n\n"
    "THOUGHT: <your reasoning>\n\n"
    "```bash\n<command>\n```\n\n"
    "Rules:\n"
    "- Each command runs in a fresh shell starting in the repository root, so `cd` and environment variables do not "
    "persist between commands, but file changes do.\n"
    "- There is no internet access and no interactive input (do not start editors such as vim or nano). Edit files "
    "with sed, a heredoc (cat <<'EOF' > file), or a small python script.\n"
    "- Long outputs are truncated; use head, tail, grep or sed -n to look at parts of files.\n"
    "- Fix the issue by changing the source code. Do not modify existing tests: hidden tests will be run against "
    "your final code.\n"
    f"- When you are done, submit by running exactly this command, alone in its bash block:\n\n"
    f"```bash\necho {MARKER}\n```"
)

INSTANCE = (
    "Please solve this issue in the repository at {workdir}:\n\n"
    "<issue>\n{problem}\n</issue>\n\n"
    "Start by exploring the code to understand the problem, reproduce it if you can, fix it, check your fix, then "
    "submit."
)


def make_prompt(problem: str, workdir: str = "/testbed"):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": INSTANCE.format(problem=problem.strip(), workdir=workdir)}]
