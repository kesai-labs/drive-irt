---
name: setup-project
description: Setup instructions for the alpasim-metric project
---

### Environments

| Conda env               | Python | Purpose                                      |
|-------------------------|--------|----------------------------------------------|
| `alpasim_metric`        | 3.10   | Main metric development (this repo)          |
| `alpasim_metric_navsim` | 3.9    | NavSim evaluation — route-wise EPDMS scoring |

### 1. Main environment (`alpasim_metric`)

```bash
conda env create -f environment.yaml
conda activate alpasim_metric
pip install -e .
```

### 2. NavSim environment (`alpasim_metric_navsim`)

```bash
conda env create -n alpasim_metric_navsim \
    -f 3rd_party/navsim_workspace/navsim/environment.yml
conda activate alpasim_metric_navsim
pip install -e 3rd_party/navsim_workspace/navsim/
```

### 3. Download nuPlan maps

> Check the [nuPlan LICENSE](https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/LICENSE) before downloading.

```bash
mkdir -p $ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/dataset/
cd $ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/dataset/
bash $ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/navsim/download/download_maps.sh
bash $ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/navsim/download/download_test_parallel.sh
bash $ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/navsim/download/download_navhard_two_stage.sh
```

and restructure

```bash
mkdir -p $ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/dataset/navsim_logs/

mv $ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/dataset/test_navsim_logs/test \
   $ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/dataset/navsim_logs/test

mkdir -p $ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/dataset/sensor_blobs/

mv $ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/dataset/test_sensor_blobs/test \
   $ALPASIM_METRIC_PROJECT_ROOT/3rd_party/navsim_workspace/dataset/sensor_blobs/test
```

### 4. Cache EPDMS metrics

Run once before any evaluation. Caches map-based sub-metrics for each scene.

```bash
conda activate alpasim_metric_navsim

# If on slurm
sbatch 3rd_party/navsim_workspace/navsim/scripts/evaluation/run_metric_caching_navhard_two_stage.sh

# Otherwise
bash 3rd_party/navsim_workspace/navsim/scripts/evaluation/run_metric_caching_navhard_two_stage.sh
```

Expected: `Completed dataset caching! All 5912 features and targets were cached successfully.`