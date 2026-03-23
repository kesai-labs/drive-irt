# AlpaSim Metric Development

## Setup Repository

### 1. Human Part

```bash
git clone git@github.com:ln2697/alpasim-metric.git alpasim-metric
cd alpasim-metric
git submodule update --init --recursive
```

And add those lines to `~/.bashrc`

```bash
export ALPASIM_METRIC_PROJECT_ROOT="$HOME/Desktop/code/alpasim-metric"
source "$ALPASIM_METRIC_PROJECT_ROOT/scripts/main.sh"
```

### 2. Claude Part

See [setup-project](.claude/skills/setup-project/SKILL.md) skill.
