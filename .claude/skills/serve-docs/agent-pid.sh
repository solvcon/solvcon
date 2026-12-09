#!/bin/sh
# Print the PID of the coding-agent session that runs this script: the
# nearest ancestor that is Claude Code (`claude`), Codex (`codex`), or the
# Cursor CLI (`cursor-agent`, or its `agent` alias). Pass it to
# `doc/contrib/serve-docs.sh --launcher-pid`, whose watchdog stops the server
# when that process exits. Uses `ps`, so it works on Linux and macOS alike.
#
# It fails rather than return a process that outlives the session. The
# Cursor app and the shared hosts (`codex app-server`, `codex agents`,
# `cursor-agent worker`, `claude mcp serve`, ...) keep running after a chat
# ends, and the search stops at one of them instead of climbing past it to
# an outer agent.
#
# Usage: .claude/skills/serve-docs/agent-pid.sh
# Exit status: 0 found, 1 no agent session, 2 `ps` denied (a sandbox).

set -f

CODEX_HOST="agents app app-server exec-server remote-control"
CURSOR_HOST="worker"
CLAUDE_HOST="mcp remote-control"

# Usage: is_host <host-words> <words...>
# Succeed when any word after the executable is a host subcommand. `ps`
# flattens the arguments, so a path or a prompt with spaces loses its
# boundaries and the real subcommand cannot be told apart from a word in a
# path or a prompt. Refuse on doubt: a prompt that names a host subcommand
# makes the session unusable here.
is_host() {
    host=$1
    shift 2
    for word in "$@"; do
        case " $host " in *" $word "*) return 0 ;; esac
    done
    return 1
}

# Usage: classify_name <name> <args>
# Return 0 for an agent session, 1 for any other process, and 2 for a shared
# agent host or the Cursor editor, which outlive a chat and end the search.
classify_name() {
    case $1 in
        claude)
            is_host "$CLAUDE_HOST" $2 && return 2
            return 0 ;;
        Cursor|cursor) return 2 ;;
        codex)
            is_host "$CODEX_HOST" $2 && return 2
            return 0 ;;
        cursor-agent)
            is_host "$CURSOR_HOST" $2 && return 2
            return 0 ;;
        agent)
            case $2 in
                */cursor-agent/*)
                    is_host "$CURSOR_HOST" $2 && return 2
                    return 0 ;;
            esac ;;
    esac
    return 1
}

# Usage: is_session <pid> <comm> <args>
# Classify a process as classify_name does. Match the executable, never the
# rest of the argument list: a shell's command line can name anything,
# including the agents. For a `node` process, check the first argument too,
# because a launcher that runs `exec -a` (the Cursor CLI on Linux) leaves
# `node` as the command name.
is_session() {
    pid=$1 exe=$2 args=$3
    first=${args%% *}
    # Linux keeps the argument boundaries, so a path with spaces survives.
    if [ -r "/proc/$pid/cmdline" ]; then
        first=$(tr '\0' '\n' < "/proc/$pid/cmdline" | head -n 1)
    fi
    case $first in */Cursor.app/*) return 2 ;; esac
    classify_name "${exe##*/}" "$args"
    rc=$?
    if [ $rc = 1 ] && [ "${exe##*/}" = node ]; then
        classify_name "${first##*/}" "$args"
        rc=$?
    fi
    return $rc
}

pid=$PPID
while [ "${pid:-0}" -gt 1 ]; do
    if ! exe=$(ps -o comm= -p "$pid" 2>/dev/null) || [ -z "$exe" ]; then
        echo "agent-pid.sh: cannot inspect process $pid; run outside the" \
            "agent sandbox" >&2
        exit 2
    fi
    is_session "$pid" "$exe" "$(ps -ww -o args= -p "$pid")"
    case $? in
        0) echo "$pid"; exit 0 ;;
        2) echo "agent-pid.sh: process $pid is a shared agent host, or its" \
               "command line is ambiguous; no session PID" >&2
           exit 1 ;;
    esac
    pid=$(ps -o ppid= -p "$pid" | tr -d ' ')
done

echo "agent-pid.sh: no claude, codex, or cursor-agent session ancestor" >&2
exit 1

# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
