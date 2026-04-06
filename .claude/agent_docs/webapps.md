# Ranking & Difficulty Visualization Webapp

## Data Sources

### File Structure

```
outputs/multirun/2026.04.06.11.10.26/    # 2-PL IRT multirun (9 threshold sweeps)
├── multirun.yaml
├── 0/                                    # threshold=0.1
│   ├── ranking.csv                       # cols: submission_id, score
│   ├── item_params.csv                   # cols: scene_token, difficulty, discrimination
│   ├── loss.txt                          # single float (NLL)
│   └── .hydra/
├── 1/                                    # threshold=0.2
│   └── ...
└── 8/                                    # threshold=0.9

outputs/ranking/avg_epdms/2026.04.06.09.05.15/   # Avg EPDMS baseline
├── ranking.csv                           # cols: submission_id, score
├── item_params.csv                       # cols: scene_token, difficulty (no discrimination)
└── .hydra/
```

- **ranking.csv**: 72 submissions, pre-sorted by score descending. Rank = row order.
- **item_params.csv**: 225 scenes. IRT has `difficulty` + `discrimination`; avg_epdms has only `difficulty`.
- **loss.txt**: NLL loss for that IRT fit (one float).
- **submission_id** format: `{team_uuid}-{commit_hash}__{run_uuid}`
- **teams.json** (`data/navhard/teams.json`): maps team_uuid → team name (may contain HTML/markdown).
- **submission_info/** (`data/navhard/submission_info/*.json`): maps sub_hash → `submission_repo`, `datetime`.

### Enrichment Logic (from notebook)

```python
team_id   = "-".join(submission_id.split("-")[:5])   # first 5 dash-segments
team_name = teams.json[team_id]["name"]               # clean HTML tags
sub_hash  = submission_id.split(team_id + "-", 1)[1]  # remainder after team_id
model     = submission_info[sub_hash]["submission_repo"]
date      = submission_info[sub_hash]["datetime"][:10]
```

---

## Views

### View 1: Model Ranking Comparison

Compare rankings between 2-PL IRT (at a selected threshold) and avg EPDMS.

**Controls:**
- Threshold slider/dropdown: 0.1–0.9 (selects which IRT run to compare)

**Table columns:**
| team | model | date | rank (2PL) | rank (avg EPDMS) | delta_rank | score (2PL) | score (avg EPDMS) |
|------|-------|------|------------|-------------------|------------|-------------|-------------------|

- Default sort: by `delta_rank` ascending (biggest rank drops first), user-sortable by any column.

**Summary stats** (shown above or beside table):
- Spearman rho, Kendall tau between the two rankings
- Mean |rank diff|, Max |rank diff|
- Count of submissions with |rank diff| > 5

**Threshold sweep summary table** (always visible, like notebook cell 1):
| threshold | spearman_rho | kendall_tau | mean_abs_rank_diff | max_abs_rank_diff | rank_change_gt5 | nll |
|-----------|-------------|-------------|-------------------|-------------------|-----------------|-----|

**Optional chart ideas:**
- Bump chart: rank (IRT) vs rank (avg) per submission, lines connecting same submission
- Scatter plot: score (2PL) vs score (avg EPDMS), colored by rank change magnitude

### View 2: Difficulty / Item Analysis

Visualize scene difficulty and discrimination parameters.

**Controls:**
- Threshold slider/dropdown (same as view 1, selects IRT run)
- Toggle between IRT and avg_epdms difficulty

**Visualizations:**
- Scatter plot: difficulty (x) vs discrimination (y) for 2PL-IRT (225 scenes)
- Histogram: difficulty distribution, overlay IRT vs avg_epdms
- Sorted bar chart: scenes ranked by difficulty, colored by discrimination

**Table:**
| scene_token | difficulty (2PL) | discrimination (2PL) | difficulty (avg) | diff_delta |
|-------------|-----------------|---------------------|-----------------|------------|

---

## Tech Stack Suggestion

- **Streamlit** or **Panel** — fast Python-based, reuses pandas/scipy logic from notebook
- Data is small (72 submissions, 225 scenes, 9 thresholds) — all fits in memory, no backend needed
