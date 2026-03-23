# Overview

Coding task. Most scripting.

# Evaluate All NavHard Submissions

Evaluate every submission `.pkl` in `data/navhard/submissions/` using NavSim EPDMS scoring on local computer.

Run this command

```bash
bash scripts/evaluation/submit_all_navhard_evaluations.sh
```

Which will take a while and produces outputs at `outputs/navhard_evaluations` of following format

```
outputs/navhard_evaluations/{submission_stem}/
├── {timestamp}.csv       # EPDMS scores per token + 3 summary rows
├── slurm_{job_id}.out
└── slurm_{job_id}.err
```

The CSV contains per-token scores for all EPDMS sub-metrics (collision, drivable area, progress, TTC, lane-keeping, comfort) split by stage one / stage two, plus summary rows `extended_pdm_score_stage_one`, `extended_pdm_score_stage_two`, `extended_pdm_score_combined`.

#### Results: 72/92 valid CSVs produced

20 submissions failed. Failures grouped by root cause:

**`KeyError: 'first_stage_predictions'`** — single-stage submission evaluated against two-stage split (6)

| Submission | Log |
|---|---|
| `06a903da...57b9ef19__09d96dc3` | [local_eval.err](../../outputs/navhard_evaluations/06a903da-0c97-43f5-90f1-11c51bc25844-57b9ef19bc3c8635021503d72d388e49939d8e50__09d96dc3-d6ca-47e4-b6e2-312ead8d50e5/local_eval.err) |
| `1ec8c5e5...55c78e34__5dadd120` | [local_eval.err](../../outputs/navhard_evaluations/1ec8c5e5-7c41-400a-a6e1-76057f2af49e-55c78e34d487faf1e15df682e2cf8ac6f026771b__5dadd120-6429-4cbf-b369-869ac36bdcba/local_eval.err) |
| `87764d0a...dcc93aad__094ee939` | [local_eval.err](../../outputs/navhard_evaluations/87764d0a-0f11-4476-ae00-af760b3b3ab2-dcc93aad05481f50cc39e135087e6dfd7c54c5d4__094ee939-1be7-4ef4-9a1c-4c0aeb1df83b/local_eval.err) |
| `8f0c318e...1937ed61__6c60f3c4` | [local_eval.err](../../outputs/navhard_evaluations/8f0c318e-83f5-40c9-a820-e10b73ae4ecf-1937ed61b1cf8c45eec4551daab15409e9692dad__6c60f3c4-493a-49e4-80d3-bb74f2db3a52/local_eval.err) |
| `bb46a775...5e49c99f__63571824` | [local_eval.err](../../outputs/navhard_evaluations/bb46a775-7c6d-4cf2-a0af-ba15ddc89c91-5e49c99f9a21f8e2a031dd292dac0cc931dd3c88__63571824-b7c0-4dd3-bcdb-fa5a066e2470/local_eval.err) |
| `bb46a775...f687e3fe__b9ee71e5` | [local_eval.err](../../outputs/navhard_evaluations/bb46a775-7c6d-4cf2-a0af-ba15ddc89c91-f687e3fe7a5f8ede7e324f42caf2c4a7fac8c751__b9ee71e5-c4ca-428c-8fe1-b5e6fea6a0cf/local_eval.err) |

**`KeyError: 'frame_type'`** — old/incompatible submission format (8)

| Submission | Log |
|---|---|
| `23dc26e5...c3c4dc13__99a9bf6a` | [local_eval.err](../../outputs/navhard_evaluations/23dc26e5-7eef-4cc3-89d1-bc8ac491b54c-c3c4dc1394a2aab6e335b2b6f66560793c2175db__99a9bf6a-e3d4-4670-a05e-244ea7946df9/local_eval.err) |
| `48cb35eb...8e909595__7ef7e8cf` | [local_eval.err](../../outputs/navhard_evaluations/48cb35eb-af04-4ea1-bff1-7ec00c2e2c45-8e90959502c75e48dc29d8812773d380ef2fc42f__7ef7e8cf-5651-4341-a125-808296d292b1/local_eval.err) |
| `8b4aa439...bcd8e697__47752326` | [local_eval.err](../../outputs/navhard_evaluations/8b4aa439-53bb-4cc6-86f9-612e5a0374a3-bcd8e697bc99e8ceab53da92ece11892ea39f655__47752326-3e95-4dfe-8241-3b5b7792a1a3/local_eval.err) |
| `8b4aa439...e2aeaf08__9ddc7645` | [local_eval.err](../../outputs/navhard_evaluations/8b4aa439-53bb-4cc6-86f9-612e5a0374a3-e2aeaf0835a04781ac62e4dfdb32f828c7b92c31__9ddc7645-8d26-430d-a646-64043242268c/local_eval.err) |
| `db2b1592...08c294a9__82a0f6be` | [local_eval.err](../../outputs/navhard_evaluations/db2b1592-5b43-49eb-a54a-2a99618aa8b9-08c294a9b6e3b193f8ce7372929c1648e9515575__82a0f6be-f806-4dc7-bf5e-573bca8512d5/local_eval.err) |
| `e11e1bed...0fb36f4e__899927b8` | [local_eval.err](../../outputs/navhard_evaluations/e11e1bed-e6cc-4002-b9b2-d02679040a27-0fb36f4e769f39cef25249d6b5a0dccdda72b2b6__899927b8-0734-4647-84cf-097ac1e1e448/local_eval.err) |
| `e11e1bed...818bc814__8b217fbc` | [local_eval.err](../../outputs/navhard_evaluations/e11e1bed-e6cc-4002-b9b2-d02679040a27-818bc814b7b36274085ea4104c52f96b4e2c6810__8b217fbc-e496-4b5d-a2cb-249316589897/local_eval.err) |
| `e11e1bed...ad1bcb21__c8fb3cd4` | [local_eval.err](../../outputs/navhard_evaluations/e11e1bed-e6cc-4002-b9b2-d02679040a27-ad1bcb217a6f7d50bce66ce8a7e41a17e7c1f1c2__c8fb3cd4-5f38-462b-be33-dd3aaa71e161/local_eval.err) |

**`TypeError: Could not convert NaN arrays to numeric`** — degenerate all-NaN predictions (3)

| Submission | Log |
|---|---|
| `87764d0a...db2abf8e__d7843854` | [local_eval.err](../../outputs/navhard_evaluations/87764d0a-0f11-4476-ae00-af760b3b3ab2-db2abf8e9f55c3f7d2c6703a8becc8d1f34f095a__d7843854-6afd-48b4-a579-06176190459f/local_eval.err) |
| `9f098842...76bf86be__ec4fe3df` | [local_eval.err](../../outputs/navhard_evaluations/9f098842-b69c-43df-bc74-70125d8f2699-76bf86be707b51afea2314c8785e70f9b0ee24f7__ec4fe3df-d389-430d-9bc5-d70239f80fa8/local_eval.err) |
| `9f098842...b85596e4__656d008b` | [local_eval.err](../../outputs/navhard_evaluations/9f098842-b69c-43df-bc74-70125d8f2699-b85596e49e14b8db4025fdcc80c30fe06fe379de__656d008b-1129-41a6-b637-53339b0e7787/local_eval.err) |

**`AssertionError: Multi-seed evaluation not supported`** (2)

| Submission | Log |
|---|---|
| `9f098842...1e8a546e__64ee36e1` | [local_eval.err](../../outputs/navhard_evaluations/9f098842-b69c-43df-bc74-70125d8f2699-1e8a546e189fab998e7c426ef445631563f2144b__64ee36e1-9ffd-463d-be35-9d6e68a52f1a/local_eval.err) |
| `9f098842...3e182638__76492d1b` | [local_eval.err](../../outputs/navhard_evaluations/9f098842-b69c-43df-bc74-70125d8f2699-3e182638e7b3c0d13641c676c32e10dfeb2f131e__76492d1b-2345-4e27-9ddd-0bfe0319e7c0/local_eval.err) |

**`ModuleNotFoundError: No module named 'numpy._core'`** — numpy version mismatch in submission (1)

| Submission | Log |
|---|---|
| `e5153ac5...f88173de__8ff9e361` | [local_eval.err](../../outputs/navhard_evaluations/e5153ac5-f836-47cb-9c10-3eb489fa194b-f88173de1a31ee942e92145e5d95309c19164a74__8ff9e361-3ec7-4eaf-87eb-af3f4fc5affd/local_eval.err) |
