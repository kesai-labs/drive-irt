# Development

We use Miniconda as container and [`uv`](https://docs.astral.sh/uv/) for Python dependency management.

```bash
git clone https://github.com/kesai-labs/drive-irt.git
cd drive-irt

# Create the environment with Python + system tools.
conda create -n drive_irt python=3.10 -y
conda activate drive_irt
conda install -c conda-forge parallel tree zip unzip git-lfs uv

# Point uv at the active conda env as its virtualenv.
mkdir -p $CONDA_PREFIX/etc/conda/activate.d $CONDA_PREFIX/etc/conda/deactivate.d
echo 'export VIRTUAL_ENV=$CONDA_PREFIX' > $CONDA_PREFIX/etc/conda/activate.d/uv.sh
echo 'unset VIRTUAL_ENV'                > $CONDA_PREFIX/etc/conda/deactivate.d/uv.sh
conda activate drive_irt  # reactivate so the export takes effect

# Install runtime + dev + docs dependencies and the git hooks.
uv sync --active
pre-commit install
```
