# Data ID Conventions

## Submission & Evaluation Naming

Both `data/navhard/submissions/` (`.pkl` files) and `outputs/navhard_evaluations/` (directories) use the same naming scheme:

```
{team_id}-{submission_id}.pkl   (submissions)
{team_id}-{submission_id}/      (evaluation outputs)
```

where `submission_id` itself is a compound ID from the HuggingFace competition platform:

```
{commit_sha}__{eval_run_uuid}
```

### Full example

```
1ec8c5e5-7c41-400a-a6e1-76057f2af49e-00c73e8f8872e3164363ce45804118ea3f1a3674__8b4a9797-12e3-4712-8a4a-ffce2c05a9fe
|______________________________________| |________________________________________|  |____________________________________|
             team_id (UUID)                 commit_sha (HF model repo git SHA)          eval_run_uuid (HF platform UUID)
```

### ID breakdown

| Segment         | Format      | Source                                                                                            | Example                                    |
| --------------- | ----------- | ------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| `team_id`       | UUID v4     | HuggingFace competition platform, assigned when a team registers                                  | `1ec8c5e5-7c41-400a-a6e1-76057f2af49e`     |
| `commit_sha`    | 40-char hex | Git commit SHA of the HuggingFace model repo (`submission_repo`) that was submitted               | `00c73e8f8872e3164363ce45804118ea3f1a3674` |
| `eval_run_uuid` | UUID v4     | Unique evaluation run ID assigned by the HF competition Space each time a submission is evaluated | `8b4a9797-12e3-4712-8a4a-ffce2c05a9fe`     |

The separator between `team_id` and `commit_sha` is `-` (hyphen). The separator between `commit_sha` and `eval_run_uuid` is `__` (double underscore).

> **Note:** The same `commit_sha` can appear with different `eval_run_uuid`s — this happens when the same model repo is re-submitted (e.g. after a platform re-evaluation or re-submission).

## Associating a submission back to a team

### Lookup chain

1. **Extract `team_id`** — the UUID prefix before the first 40-char hex segment.
2. **`teams.json`** — maps `team_id` → team name, member list, and leader.
3. **`user_team.json`** — maps HuggingFace `user_id` → `team_id` (reverse lookup).
4. **`submission_info/{team_id}.json`** — contains all submissions for that team, including:
   - `submission_id` (the `{commit_sha}__{eval_run_uuid}` part)
   - `submission_repo` (HuggingFace model repo, e.g. `Yihong520/DrivoR`)
   - `datetime`, `status`, `public_score`, `private_score`
   - `submitted_by` (HuggingFace user ID)

### Example

```
Directory:  1ec8c5e5-7c41-400a-a6e1-76057f2af49e-00c73e8f8872e3164363ce45804118ea3f1a3674__8b4a9797-12e3-4712-8a4a-ffce2c05a9fe
team_id:    1ec8c5e5-7c41-400a-a6e1-76057f2af49e
→ teams.json["1ec8c5e5-..."]["name"] = "DrivoR"
→ submission_info/1ec8c5e5-....json → submission_repo = "Yihong520/DrivoR"
```

## File structure summary

```
data/navhard/
├── teams.json                  # team_id → {name, members, leader}
├── user_team.json              # hf_user_id → team_id
├── submission_info/
│   └── {team_id}.json          # All submissions for a team (scores, repos, status)
├── submissions/
│   └── {team_id}-{commit_sha}__{eval_run_uuid}.pkl   # Submitted trajectory pickle
└── submission_error/
    └── {team_id}-{commit_sha}__{eval_run_uuid}.json   # Error info for failed evals

outputs/navhard_evaluations/
└── {team_id}-{commit_sha}__{eval_run_uuid}/
    ├── {timestamp}.csv             # Per-scene EPDMS scores
    ├── {timestamp}_alpasim.csv     # AlpaSim re-evaluation scores
    ├── log.txt
    ├── local_eval.out
    └── local_eval.err
```
