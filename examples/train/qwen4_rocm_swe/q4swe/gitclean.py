"""Git-history cleanup for SWE-bench-format sandboxes 

Why: SWE-bench-style images can still reach commits newer than base_commit, through remote refs, tags, packed refs,
the reflog, stash or unreachable objects. An agent can then `git log --all` / `git show` its way to the fix
(SWE-bench issue #465; the SWE-Gym README warns about the same shortcut). Apply it identically to training, held-out
and evaluation tasks, so every checkpoint sees the same environment. Opt-in (Q4SWE_GIT_CLEAN=1).

What `script()` does, in the agent's sandbox, as the container's default user, BEFORE the agent's first turn (after
the row's setup_cmds, so whatever setup committed is folded in too):
1. checks HEAD^{tree} == base_commit^{tree} (the image really is at base_commit), else exit 92;
2. makes the object store self-contained (alternates -> repack), refuses submodules (.git/modules) (exit 93);
3. writes ONE commit "Initial commit" with base_commit's tree, fixed author/committer and fixed GIT_*_DATE, so its sha
   depends only on the tree (identical across sandboxes, reruns and arms);
4. removes every remote, ref, tag, note, stash, reflog, worktree entry, shallow/FETCH/ORIG/MERGE heads and .keep
   marks, points refs/heads/main (HEAD) at the new commit, then `git gc --prune=now` (reflogs expired first);
5. PROOF: counts every object in the store; the only commit object left must be the new one, and the only ref
   refs/heads/main. The working tree and index are untouched: `git diff HEAD` has the same md5 before and after
   (only the commit hash in front of it changed). Other .git dirs on the filesystem are listed (not touched).
Exit 0 iff the proof holds; then it prints `Q4GIT_HEAD=<sha>` and `Q4GIT_PROOF <json>`.

The official SWE-bench eval script refers to base_commit (`git diff <base>`, `git checkout <base> <test files>`).
After folding, that object is gone, so `eval_script_for()` substitutes the folded sha (same tree, so the restored test
files are byte-identical) and asserts it replaced at least one occurrence.
"""
import json
import re

FIXED_ENV = {
    "GIT_AUTHOR_NAME": "q4", "GIT_AUTHOR_EMAIL": "q4@sandbox.invalid",
    "GIT_COMMITTER_NAME": "q4", "GIT_COMMITTER_EMAIL": "q4@sandbox.invalid",
    "GIT_AUTHOR_DATE": "2000-01-01T00:00:00+0000", "GIT_COMMITTER_DATE": "2000-01-01T00:00:00+0000",
}
_SHA = re.compile(r"^[0-9a-f]{40}$")


def script(workdir: str, base_commit: str) -> str:
    if not _SHA.match(base_commit or ""):
        raise ValueError(f"base_commit must be a 40-hex sha, got {base_commit!r}")
    if not re.match(r"^/[A-Za-z0-9_./-]+$", workdir):
        raise ValueError(f"bad workdir {workdir!r}")
    env = " ".join(f"{k}='{v}'" for k, v in FIXED_ENV.items())
    return f"""set -u
fail() {{ echo "Q4GIT_FAIL $1 $2"; exit $1; }}
cd {workdir} || fail 90 no_workdir
export {env}
git config --global --add safe.directory {workdir} >/dev/null 2>&1
git rev-parse --git-dir >/dev/null 2>&1 || fail 91 not_a_repo
BT=$(git rev-parse --verify -q "{base_commit}^{{tree}}") || fail 91 base_commit_missing
HT=$(git rev-parse --verify -q "HEAD^{{tree}}") || fail 91 no_head
[ "$HT" = "$BT" ] || fail 92 head_tree_ne_base_tree
[ -d .git/modules ] && [ -n "$(ls -A .git/modules)" ] && fail 93 submodules
D0=$(git -c core.fileMode=false diff HEAD | md5sum | cut -c1-32)
N0=$(git cat-file --batch-all-objects --batch-check='%(objecttype)' | grep -c '^commit$')
if [ -s .git/objects/info/alternates ]; then git repack -a -d -q || fail 94 repack; rm -f .git/objects/info/alternates; fi
C=$(git commit-tree "$BT" -m "Initial commit") || fail 95 commit_tree
for r in $(git remote); do git remote remove "$r" >/dev/null 2>&1; done
git symbolic-ref HEAD refs/heads/main
git for-each-ref --format='%(refname)' | while read -r r; do git update-ref -d "$r"; done
git update-ref refs/heads/main "$C" || fail 95 update_ref
rm -rf .git/logs .git/refs/original .git/refs/stash .git/FETCH_HEAD .git/ORIG_HEAD .git/MERGE_HEAD .git/CHERRY_PICK_HEAD \\
  .git/REVERT_HEAD .git/BISECT_LOG .git/rebase-merge .git/rebase-apply .git/shallow .git/worktrees
rm -f .git/objects/pack/*.keep
git reflog expire --expire=now --all >/dev/null 2>&1
git -c gc.reflogExpire=now -c gc.reflogExpireUnreachable=now -c gc.pruneExpire=now -c gc.auto=0 gc --prune=now -q || fail 96 gc
git prune --expire=now >/dev/null 2>&1
H=$(git rev-parse HEAD)
NC=$(git cat-file --batch-all-objects --batch-check='%(objecttype)' | grep -c '^commit$')
ONLY=$(git cat-file --batch-all-objects --batch-check='%(objecttype) %(objectname)' | awk '$1=="commit"{{print $2}}')
NOBJ=$(git cat-file --batch-all-objects --batch-check='%(objectname)' | wc -l)
NREACH=$(git rev-list --objects --all | wc -l)
REFS=$(git for-each-ref --format='%(refname)' | tr '\\n' ' ')
NTAG=$(git cat-file --batch-all-objects --batch-check='%(objecttype)' | grep -c '^tag$')
D1=$(git -c core.fileMode=false diff HEAD | md5sum | cut -c1-32)
OTHER=$(timeout 20 find / -xdev -maxdepth 6 -name .git -not -path '{workdir}/.git' -not -path '/proc/*' 2>/dev/null | head -20 | tr '\\n' ' ')
echo "Q4GIT_HEAD=$H"
echo "Q4GIT_PROOF {{\\"head\\": \\"$H\\", \\"commit_objects_before\\": $N0, \\"commit_objects_after\\": $NC, \\"tag_objects\\": $NTAG, \\"objects\\": $NOBJ, \\"reachable_objects\\": $NREACH, \\"refs\\": \\"$REFS\\", \\"diff_md5_before\\": \\"$D0\\", \\"diff_md5_after\\": \\"$D1\\", \\"other_git_dirs\\": \\"$OTHER\\"}}"
[ "$NC" = 1 ] && [ "$ONLY" = "$H" ] && [ "$H" = "$C" ] && [ "$REFS" = "refs/heads/main " ] && [ "$NTAG" = 0 ] || fail 97 proof
[ "$D0" = "$D1" ] || fail 98 worktree_diff_changed
exit 0
"""


def parse(output: str):
    """-> (head_sha or None, proof dict or {})"""
    m = re.search(r"^Q4GIT_HEAD=([0-9a-f]{40})$", output, re.M)
    p = re.search(r"^Q4GIT_PROOF (\{.*\})$", output, re.M)
    proof = {}
    if p:
        try:
            proof = json.loads(p.group(1))
        except ValueError:
            proof = {"unparsable": p.group(1)[:300]}
    return (m.group(1) if m else None), proof


def eval_script_for(task: dict, head_sha: str) -> dict:
    """Copy of `task` whose eval_script refers to the folded commit instead of base_commit."""
    base = task["base_commit"]
    es = task["eval_script"]
    n = es.count(base)
    if n < 1:
        raise ValueError(f"{task.get('instance_id')}: base_commit not in eval_script")
    if not _SHA.match(head_sha or ""):
        raise ValueError(f"bad head sha {head_sha!r}")
    return dict(task, eval_script=es.replace(base, head_sha))
