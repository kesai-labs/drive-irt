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