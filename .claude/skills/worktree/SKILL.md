---
name: worktree
description: Enter an isolated git worktree and do the task there. Use when the user wants to avoid polluting the main working tree.
---

# Worktree

Do the task in a git worktree, not in the main checkout. Stay in the worktree you are already in, or reuse the one that exists for this task, or create one. No extra ceremony.

## 1. Pick the name

Derive one `name` from `<description>` before you touch any tool. It names the worktree directory and its branch, and the branch name later shows on the pull request. Write it for a reader who has never seen the task.

- Say what the change does in two to five kebab-case words: `pilot-ctrl-c-quit`, `mcap-topic-walk`.
- Use full words that a newcomer can read. Start with the area when that helps (`pilot-`, `ci-`, `meshtool-`).
- A tracking number alone says nothing. When `<description>` gives only an issue or PR number, read it first (`gh issue view <n>`, `gh pr view <n>`) and append what the work is: `1729-lint-ci-failure`, not `1729`. If you cannot read it, ask the user what the work is. Do not pad the number with filler such as `1729-issue-fix`.
- Never let a tool pick the name. The tool uses its own name or an opaque session id.

These branch names come from real solvcon pull requests and local checkouts. Do not write names like them:

| Bad name | What is wrong | Better |
| --- | --- | --- |
| `codex/opendrive-reader` | Names the tool that did the work | `opendrive-reader` |
| `worktree-pilot-sigint-exit` | Prefix that the tool added | `pilot-sigint-exit` |
| `copilot/worktree-2026-05-22T03-18-05` | Tool name and a timestamp | name the work |
| `worktree-agent-a59f23cc95167dcb9` | Opaque agent id | name the work |
| `fix/ci-1729` | Only a tracking number | `app-test-widget-cleanup` |
| `gui/fixes` | Which fixes? | name the defects it fixes |
| `new-console` | "New" goes stale, and says nothing | `python-command-dock` |
| `solvcon-release` | Repeats the repository name | `release-workflow-pilot-bundle` |
| `sa-abs-traversal` | Private abbreviation | `simplearray-strided-traversal` |
| `pr1395-review` | Only a tracking number | add what the PR changes |

## 2. Enter or create

Check in this order and stop at the first that applies. Create a worktree only when the first two do not apply.

1. **A worktree is already provided.** Run `git rev-parse --path-format=absolute --git-dir --git-common-dir`. If the two lines differ, the agent or session already put you in a worktree: stay in it. If the two lines are the same, you are in the main checkout. It is never a provided worktree, and its branch stays as it is.
2. **A worktree for this task already exists.** Run `git worktree list`. Look for `<name>`, or for a path or branch that clearly names the same work. The same issue or PR number names the same work. So does the same subject under a tool prefix such as `worktree-<name>`. If one exists, enter it and continue the work there. Do not create a second worktree for the same task, and keep its branch as it is: earlier work may depend on that name. In Claude Code, pass its path to `EnterWorktree` as `path`. In other agents, run all commands from that path. If you cannot tell whether a worktree is for the same task, ask the user.
3. **Otherwise create one**, based on the agent type:
    - **Claude Code:** use Claude's builtin `EnterWorktree` and always pass `name`.
    - **Cursor:** use Cursor's builtin `/worktree` command. If the built-in command is unavailable, fall back like Codex below.
    - **Codex, otherwise:** run `git worktree add -b <name> .claude/worktrees/<name> HEAD`, then run all commands from it.

Then remove the prefix that the tool put on the branch. The branch must be exactly `<name>`, but the tools do not create it that way: `EnterWorktree` always creates `worktree-<name>`, and the Codex app creates `codex/...`. Both are bad names from the table in step 1, so never keep them. A provided worktree can also be on a detached HEAD. Do this check for a worktree that you created or that the session provided. Run `git branch --show-current` in the worktree:

- It prints `<name>`: done.
- It prints anything else: `git branch -m <name>`.
- It prints nothing (detached HEAD): `git switch -c <name>`.

Skip the rename only when the branch already has pushed commits or an open pull request. If a branch for different work already has `<name>`, make the name more specific. Do not add a number or a tool prefix.

## 3. Do the task

Implement `<description>` in the worktree. Follow normal project rules. Stop when done; do not auto-commit, open a PR, or remove the worktree unless asked.

Run every command from the worktree, never from the original checkout. Before the first build, test, edit, or git command (and after anything that may reset the shell's directory), confirm the working directory with `git rev-parse --show-toplevel` and expect the worktree path. If it points at the main checkout, change into the worktree before continuing.

<!-- vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79: -->
