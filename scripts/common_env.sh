set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

# shellcheck source=paths_defaults.sh
source "${SCRIPT_DIR}/paths_defaults.sh"
if [[ -f "${SCRIPT_DIR}/paths_local.sh" ]]; then
  # shellcheck source=paths_local.sh
  source "${SCRIPT_DIR}/paths_local.sh"
fi

export TORCH_HOME="$(pwd)/cache/torch"
export HF_HOME="$(pwd)/cache/huggingface"
export XDG_CACHE_HOME="$(pwd)/cache/xdg"
mkdir -p "$TORCH_HOME" "$HF_HOME" "$XDG_CACHE_HOME"
