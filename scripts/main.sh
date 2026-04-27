# Project's root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Extend system PATH with custom development hotkeys
export PATH=$SCRIPT_DIR:$PATH
export PATH=$SCRIPT_DIR/hotkeys:$PATH

# NAVSIM Paths
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="$PROJECT_ROOT/3rd_party/navsim_workspace/dataset/maps"
export NAVSIM_EXP_ROOT="$PROJECT_ROOT/3rd_party/navsim_workspace/exp"
export NAVSIM_DEVKIT_ROOT="$PROJECT_ROOT/3rd_party/navsim_workspace/navsim"
export OPENSCENE_DATA_ROOT="$PROJECT_ROOT/3rd_party/navsim_workspace/dataset"

# Activate conda environment
conda activate alpasim_metric

# Hydra settings
export HYDRA_FULL_ERROR=1
