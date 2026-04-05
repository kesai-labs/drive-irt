# AlpaSim Metric Development

## Setup Repository

### 1. Human Part

```bash
git clone git@github.com:ln2697/alpasim-metric.git alpasim-metric
cd alpasim-metric
git submodule update --init --recursive
```

Source the hook in `~/.bashrc`:

```bash
echo 'source '"$(pwd)"'/scripts/main.sh' >> ~/.bashrc
```

### 2. Claude Part

See [setup-project](.claude/skills/setup-project/SKILL.md) skill.
