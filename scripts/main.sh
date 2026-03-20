# System PATH
export PATH=$ALPASIM_METRIC_PROJECT_ROOT/scripts:$PATH
export PATH=$ALPASIM_METRIC_PROJECT_ROOT/scripts/hotkeys:$PATH

# Aliases
alias reset='git reset --hard'
alias switch='git switch'
alias pull='git pull'
alias log='git log --oneline'
alias diff='git diff'
alias checkout='git checkout'
alias fetch='git fetch'
alias add='git add .'
alias status='git status'

commit() {
	add
	if [ -z "$1" ]; then
		git commit -m "Update"
	else
		git commit -m "$1"
	fi
}

push() {
	add
	if [ -z "$1" ]; then
		git commit -m "Update"
	else
		git commit -m "$1"
	fi
	git push
}

# NAVSIM Stuff
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="$ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/dataset/maps"
export NAVSIM_EXP_ROOT="$ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/exp"
export NAVSIM_DEVKIT_ROOT="$ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/navsim"
export OPENSCENE_DATA_ROOT="$ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/dataset"
