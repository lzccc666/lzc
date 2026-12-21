# Source this file from Bash. Accepted devices: cuda (default), cpu.
_follow_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "${1:-cuda}" in
    cuda) source "$HOME/.qwen3-text-runtime/bin/activate" ;;
    cpu) source "$HOME/.qwen3-text-cpu-runtime/bin/activate" ;;
    *) unset _follow_root; return 2 ;;
esac
export PYTHONPATH="$_follow_root:$HOME/.local/share/qwen3-text-project-deps${PYTHONPATH:+:$PYTHONPATH}"
unset _follow_root
