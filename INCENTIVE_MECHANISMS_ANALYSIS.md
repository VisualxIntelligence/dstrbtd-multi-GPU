# Distributed Training Subnet - Incentive Mechanisms Analysis

## Overview

This document provides a comprehensive analysis of all methods and functions related to incentive mechanisms in the Bittensor distributed training subnet. The incentive system is designed around four key pillars:

1. **Gradient Quality** (75% of total incentive)
2. **All-Reduce Participation** (25% of total incentive)
3. **Upload Validity** (Binary multiplier: 0 or 1)
4. **Data Diversity** (Built into gradient quality assessment)

---

## Scoring Formula Summary

```
total_score = (TRAIN_SCORE_WEIGHT × train_score + ALL_REDUCE_SCORE_WEIGHT × all_reduce_score) × is_valid

Where:
- TRAIN_SCORE_WEIGHT = 0.75 (75%)
- ALL_REDUCE_SCORE_WEIGHT = 0.25 (25%)
- is_valid = 0 or 1 (Upload validity multiplier)
- train_score = train.random.score × train.assigned.score
```

---

## File-by-File Analysis

### 1. `distributed_training/validator/reward.py`

**Primary incentive calculation file - 752 lines**

| Line(s) | Function/Constant | Description | Impact |
|---------|-------------------|-------------|--------|
| 61 | `TRAIN_SCORE_WEIGHT = 0.75` | Weight for training score in total | **CRITICAL** - 75% of incentive |
| 62 | `ALL_REDUCE_SCORE_WEIGHT = 0.25` | Weight for all-reduce participation | **HIGH** - 25% of incentive |
| 63 | `MAX_UPLOAD_INTERVAL = 2400` | Max seconds for valid upload (40 min) | **HIGH** - Affects validity |
| 68-119 | `fetch_training_data()` | Fetches data for gradient evaluation | **MEDIUM** - Data source for scoring |
| 122-173 | `evaluate_model()` | Evaluates model loss on training data | **CRITICAL** - Core loss measurement |
| 176-256 | `evaluate_with_gradient()` | Applies gradient and measures loss before/after | **CRITICAL** - Gradient quality core |
| 259-268 | `compute_loss_improvement()` | Calculates absolute & relative loss improvement | **CRITICAL** - Quality metric |
| 271-294 | `get_uids_blocks()` | Gets miner's assigned data blocks for evaluation | **HIGH** - Data diversity check |
| 297-314 | `reset_uid_train_scores()` | Penalizes UID by zeroing train scores | **HIGH** - Penalty mechanism |
| 317-476 | `score_uids()` | Main scoring function for gradient quality | **CRITICAL** - Primary scoring |
| 404-427 | → Step 1: Random data eval | Evaluates gradient on unseen random data | **CRITICAL** - 50% of train score |
| 430-458 | → Step 2: Assigned data eval | Evaluates gradient on miner's assigned data | **CRITICAL** - 50% of train score |
| 479-499 | `score_repo()` | Checks R2 bucket for recent gradients.pt | **HIGH** - Upload validity |
| 502-525 | `benchmark_uids()` | Sets is_valid flag for all UIDs | **HIGH** - Validity multiplier |
| 528-592 | `display_rankings()` | Displays ranking table with OpenSkill stats | **LOW** - Display only |
| 595-664 | `update_train_scores()` | Updates train scores using OpenSkill ratings | **CRITICAL** - Score calculation |
| 623-628 | → OpenSkill rating update | Updates ratings via PlackettLuce model | **CRITICAL** - Comparative ranking |
| 645-654 | → Assigned score calculation | Moving average with alpha blending | **HIGH** - Score smoothing |
| 655-658 | → Final train score | `random.score × assigned.score` | **CRITICAL** - Final train score |
| 667-686 | `update_all_reduce_scores()` | Updates all_reduce.score from status | **HIGH** - Participation scoring |
| 689-751 | `update_total_scores()` | Combines all scores into total.score | **CRITICAL** - Final score |
| 700-706 | → Score extraction | Gets train, all_reduce, and is_valid scores | **HIGH** |
| 708-722 | → L1 normalization | Normalizes scores using L1 norm | **HIGH** - Fair distribution |
| 734-748 | → Total score formula | Applies weights and validity multiplier | **CRITICAL** - Final calculation |

---

### 2. `distributed_training/validator/forward.py`

**Validator main loop orchestrating scoring - 416 lines**

| Line(s) | Function/Constant | Description | Impact |
|---------|-------------------|-------------|--------|
| 57-416 | `forward()` | Main validator forward pass | **CRITICAL** - Orchestration |
| 73 | `benchmark_uids(self)` | Calls upload validity checking | **HIGH** |
| 77-80 | All-reduce decision | Determines if all-reduce should run | **HIGH** - Timing |
| 132-146 | Miner ranking | Ranks miners by `total.score × is_valid` | **CRITICAL** - Selection |
| 184-197 | `run_validator_allreduce()` | Executes all-reduce operation | **HIGH** |
| 234-248 | `calculate_allreduce_scores()` | Scores all-reduce participation | **HIGH** - 25% of incentive |
| 280 | `update_total_scores(self)` | Updates total scores after all-reduce | **CRITICAL** |
| 374 | `score_uids(self, self.miner_uids)` | Scores UIDs during training rounds | **CRITICAL** - 75% of incentive |
| 378 | `update_train_scores()` | Updates train scores | **CRITICAL** |
| 381 | `update_total_scores()` | Updates total scores after training | **CRITICAL** |
| 407 | `self.update_scores(self.miner_uids)` | Applies exponential moving average | **HIGH** |

---

### 3. `distributed_training/averaging/avg_handler.py`

**All-reduce participation handling - 513 lines**

| Line(s) | Function/Constant | Description | Impact |
|---------|-------------------|-------------|--------|
| 21-57 | `AveragingHandler.__init__()` | Initializes averaging handler | **MEDIUM** |
| 59-61 | `_get_weights_sample()` | Gets weight sample for validation | **MEDIUM** |
| 63-78 | `_validate_weight_update()` | Validates weight updates (NaN check) | **HIGH** - Model integrity |
| 125-252 | `run_validator_allreduce()` | Runs validator-side all-reduce | **CRITICAL** - Coordination |
| 164-170 | → Gradient averaging step | Initiates gradient averaging | **CRITICAL** |
| 217-224 | → Outer optimizer step | Applies outer optimizer | **HIGH** |
| 254-382 | `calculate_allreduce_scores()` | **Main all-reduce scoring function** | **CRITICAL** - 25% of incentive |
| 279-289 | → UID mode mapping | Maps peer modes/bandwidths to UIDs | **MEDIUM** |
| 296 | → Success count | Calculates successful peers | **HIGH** |
| 314-316 | → Max bandwidth | Finds max bandwidth for normalization | **MEDIUM** |
| 323-351 | → Score assignment | Assigns scores based on participation | **CRITICAL** |
| 325-326 | → Base score = 1.0 | Successful participation base | **HIGH** |
| 331-333 | → Mode penalty | CLIENT mode = 0.0 score | **HIGH** - Penalizes wrong mode |
| 344-345 | → Bandwidth bonus | `0.5 × (bandwidth / max_bandwidth)` | **MEDIUM** - Rewards bandwidth |
| 353-355 | → Fail score = 0.0 | Failed peers get zero | **HIGH** - Failure penalty |
| 356-359 | → Non-participating = 1.0 | Selected but didn't participate | **MEDIUM** |
| 360-362 | → Not alive = 0.0 | Unavailable peers | **HIGH** |
| 384-462 | `run_miner_allreduce()` | Runs miner-side all-reduce | **HIGH** - Miner participation |

---

### 4. `distributed_training/utils/progress_tracker.py`

**Data structures for score tracking - 161 lines**

| Line(s) | Class/Field | Description | Impact |
|---------|-------------|-------------|--------|
| 30-32 | `SkillRating` | OpenSkill mu/sigma rating | **HIGH** - Rating storage |
| 35-40 | `LossProfile` | Stores before/after/absolute/relative/score | **CRITICAL** - Score data |
| 43-44 | `Chaindata` | Tracks last updated block | **LOW** |
| 47-50 | `ScoreAllReduce` | All-reduce scoring data | **HIGH** |
| 49 | → `score: float` | All-reduce score (0.0 or 1.0) | **HIGH** |
| 50 | → `count: int` | Successful participation count | **LOW** |
| 53-68 | `ScoreTrain` | Training score data | **CRITICAL** |
| 59 | → `is_valid: bool` | Upload validity flag | **HIGH** - Multiplier |
| 60 | → `random: LossProfile` | Random data evaluation scores | **HIGH** |
| 61 | → `assigned: LossProfile` | Assigned data evaluation scores | **HIGH** |
| 63 | → `score: float` | Final train score | **CRITICAL** |
| 66-67 | → `openskill_rating: SkillRating` | OpenSkill rating (mu=25, sigma=8.333) | **HIGH** |
| 71-72 | `ScoreTotal` | Total combined score | **CRITICAL** |
| 75-80 | `UidTracker` | Complete UID tracking | **CRITICAL** - Master data |

---

### 5. `distributed_training/utils/uids.py`

**UID selection and availability checking - 313 lines**

| Line(s) | Function | Description | Impact |
|---------|----------|-------------|--------|
| 17-41 | `check_uid()` | Checks if UID is alive and responsive | **HIGH** - Availability |
| 44-73 | `check_uid_availability()` | Validates miner eligibility | **HIGH** - Selection |
| 61-62 | → Serving check | Must be serving | **HIGH** |
| 65-67 | → Stake limit check | Filters high-stake validators | **MEDIUM** |
| 70-71 | → IsAlive check | Must respond to alive check | **HIGH** |
| 76-137 | `get_random_uids()` | Selects available UIDs | **HIGH** - Miner selection |
| 118-122 | → Failed counter update | Tracks failed alive checks | **HIGH** - Penalty tracking |
| 140-154 | `get_next_uids_manual()` | Manual UID selection by score | **MEDIUM** |
| 143-150 | → Sorting logic | Sorts by `is_valid` then `updated_time` | **HIGH** - Selection order |
| 160-176 | `get_next_uid_api()` | Gets UIDs from external API | **MEDIUM** |
| 211-215 | `decode_metadata()` | Decodes commitment metadata | **LOW** |
| 218-220 | `hash_r2_creds()` | Hashes R2 credentials | **MEDIUM** - Verification |
| 223-312 | `map_uid_to_peerid()` | Maps UIDs to peer IDs via chain | **HIGH** - Identity |
| 255-264 | → Credential extraction | Extracts R2 credentials from chain | **HIGH** |

---

### 6. `distributed_training/base/validator.py`

**Base validator with scoring infrastructure - 532 lines**

| Line(s) | Function/Field | Description | Impact |
|---------|----------------|-------------|--------|
| 62 | `self.scores = np.zeros()` | Initializes score array | **CRITICAL** |
| 65-72 | OpenSkill initialization | Sets up PlackettLuce model | **HIGH** - Rating system |
| 66-67 | → `openskill_beta/tau` config | Rating model parameters | **HIGH** |
| 74-77 | `self.uid_tracker` | Initializes UID tracking | **CRITICAL** |
| 295-371 | `set_weights()` | Sets on-chain weights | **CRITICAL** - Final incentive |
| 309-316 | → L1 normalization | Normalizes scores to weights | **HIGH** |
| 322-332 | → Weight processing | Processes weights for netuid | **HIGH** |
| 348-356 | → Chain submission | Submits weights to chain | **CRITICAL** |
| 373-414 | `resync_metagraph()` | Resyncs and handles hotkey changes | **HIGH** |
| 391-397 | → Hotkey change penalty | Zeros score on hotkey change | **HIGH** - Reset |
| 416-476 | `update_scores()` | Exponential moving average update | **CRITICAL** |
| 422-424 | → Score extraction | Gets `total.score` from uid_tracker | **CRITICAL** |
| 460-468 | → Failed alive penalty | Sets score to 0 if above threshold | **HIGH** - Penalty |
| 474-475 | → EMA formula | `alpha × new + (1-alpha) × old` | **HIGH** - Smoothing |
| 478-492 | `save_state()` | Saves scores and tracker | **MEDIUM** |
| 494-528 | `load_state()` | Loads saved state | **MEDIUM** |
| 524-528 | → OpenSkill restore | Restores ratings from state | **HIGH** |

---

### 7. `distributed_training/data/dataset.py`

**Data loading for diversity - 556 lines**

| Line(s) | Function | Description | Impact |
|---------|----------|-------------|--------|
| 226-244 | `DatasetLoader.next_pages()` | Generates random pages with seed | **HIGH** - Data diversity |
| 231-234 | → RNG seeding | Seeds RNG with block hash | **HIGH** - Determinism |
| 237-243 | → Page selection | Randomly selects config and offset | **HIGH** - Diversity |
| 334-404 | `_fetch_data_for_page()` | Fetches and tokenizes data | **MEDIUM** |

---

## Impact Classification Legend

| Level | Description |
|-------|-------------|
| **CRITICAL** | Directly determines incentive calculations. Changes here fundamentally alter reward distribution. |
| **HIGH** | Significantly affects incentive outcomes. Key decision points or multipliers. |
| **MEDIUM** | Indirectly affects incentives. Supporting functions or secondary checks. |
| **LOW** | Minimal direct impact. Display, logging, or auxiliary functions. |

---

## Incentive Mechanism Deep Dive

### 1. Gradient Quality Assessment (75% of Total Incentive)

The gradient quality assessment uses a two-stage evaluation:

#### Stage 1: Random Data Evaluation (`reward.py:404-427`)
- Evaluates gradient quality on **unseen random data**
- Measures loss before and after applying miner's pseudo-gradient
- Uses `compute_loss_improvement()` to calculate relative improvement
- Score stored in `uid_tracker[uid].train.random.relative`

#### Stage 2: Assigned Data Evaluation (`reward.py:430-458`)
- Evaluates gradient on **miner's assigned data blocks**
- Checks if loss improvement on assigned data exceeds random data
- Binary indicator: 1 if assigned > random, 0 otherwise
- Uses moving average with `assigned_loss_score_moving_average_alpha`

#### OpenSkill Rating System (`reward.py:623-643`)
- Uses PlackettLuce model from openskill library
- `mu` represents skill estimate (default: 25.0)
- `sigma` represents uncertainty (default: 8.333)
- Comparative ranking updates ratings based on relative performance
- Final `train.random.score = rating.ordinal()`

#### Final Train Score (`reward.py:655-658`)
```python
train.score = train.random.score * train.assigned.score
```

### 2. All-Reduce Participation Scoring (25% of Total Incentive)

Located primarily in `avg_handler.py:254-382`:

| Status | Score | Description |
|--------|-------|-------------|
| SUCCESS | 1.0 | Successful participation |
| NON_PARTICIPATING | 1.0 | Selected but didn't need to participate |
| FAIL | 0.0 | Failed during all-reduce |
| NOT_ALIVE | 0.0 | Not available |
| WRONG_MODE | 0.0 | Used CLIENT mode (penalty) |

**Bandwidth Bonus** (`avg_handler.py:336-348`):
```python
bandwidth_bonus = 0.5 * (uid_bandwidth / max_bandwidth)
final_score += bandwidth_bonus
```

### 3. Upload Validity (Binary Multiplier)

Located in `reward.py:479-525`:

**Validation Criteria:**
1. `gradients.pt` file must exist in R2 bucket
2. File must be less than `MAX_UPLOAD_INTERVAL` (2400 seconds / 40 minutes) old
3. R2 credentials must be valid and committed to chain

**Impact:** Multiplies total score by 0 if invalid:
```python
total_score = (train_weighted + allreduce_weighted) * is_valid  # is_valid = 0 or 1
```

### 4. Data Diversity

Enforced through the data assignment system in `dataset.py:226-244`:

- Each miner receives deterministically seeded data based on block + UID
- Random pages selected across FineWeb-Edu dataset configs
- Validators verify gradients improve loss on BOTH:
  - Random unseen data (prevents memorization)
  - Miner's assigned data (ensures actual training)

---

## Scoring Pipeline Flow

```
1. benchmark_uids() → Sets is_valid flag for all UIDs
   ↓
2. score_uids() → For each UID:
   ├── evaluate_with_gradient() on random blocks
   │   └── compute_loss_improvement()
   ├── evaluate_with_gradient() on assigned blocks
   │   └── compute_loss_improvement()
   └── Store results in uid_tracker
   ↓
3. update_train_scores() →
   ├── Update OpenSkill ratings (PlackettLuce)
   ├── Calculate train.random.score (ordinal)
   ├── Calculate train.assigned.score (moving avg)
   └── train.score = random.score × assigned.score
   ↓
4. calculate_allreduce_scores() →
   └── Assign 0.0 or 1.0 based on participation status
   ↓
5. update_all_reduce_scores() →
   └── Store participation scores in uid_tracker
   ↓
6. update_total_scores() →
   ├── Normalize train_scores (L1)
   ├── Normalize all_reduce_scores (L1)
   └── total.score = (0.75 × train + 0.25 × allreduce) × is_valid
   ↓
7. update_scores() →
   └── Apply EMA: scores = α × new + (1-α) × old
   ↓
8. set_weights() →
   ├── Normalize scores
   ├── Process for netuid
   └── Submit to chain
```

---

## Key Configuration Parameters

| Parameter | Location | Default | Purpose |
|-----------|----------|---------|---------|
| `TRAIN_SCORE_WEIGHT` | reward.py:61 | 0.75 | Training score weight |
| `ALL_REDUCE_SCORE_WEIGHT` | reward.py:62 | 0.25 | All-reduce score weight |
| `MAX_UPLOAD_INTERVAL` | reward.py:63 | 2400s | Max age for valid upload |
| `openskill_beta` | config | - | PlackettLuce beta param |
| `openskill_tau` | config | - | PlackettLuce tau param |
| `moving_average_alpha` | config | - | EMA smoothing factor |
| `assigned_loss_score_moving_average_alpha` | config | - | Assigned score smoothing |
| `failed_is_alive_counter_threshold` | validator.py | - | Failed check threshold |
| `blocks_per_allreduce` | config | - | All-reduce frequency |

---

## Summary Table: All Incentive-Related Functions

| Function | File | Lines | Impact |
|----------|------|-------|--------|
| `score_uids()` | reward.py | 317-476 | CRITICAL |
| `evaluate_with_gradient()` | reward.py | 176-256 | CRITICAL |
| `update_train_scores()` | reward.py | 595-664 | CRITICAL |
| `update_total_scores()` | reward.py | 689-751 | CRITICAL |
| `calculate_allreduce_scores()` | avg_handler.py | 254-382 | CRITICAL |
| `update_scores()` | validator.py | 416-476 | CRITICAL |
| `set_weights()` | validator.py | 295-371 | CRITICAL |
| `score_repo()` | reward.py | 479-499 | HIGH |
| `benchmark_uids()` | reward.py | 502-525 | HIGH |
| `update_all_reduce_scores()` | reward.py | 667-686 | HIGH |
| `evaluate_model()` | reward.py | 122-173 | CRITICAL |
| `compute_loss_improvement()` | reward.py | 259-268 | CRITICAL |
| `get_random_uids()` | uids.py | 76-137 | HIGH |
| `check_uid_availability()` | uids.py | 44-73 | HIGH |
| `map_uid_to_peerid()` | uids.py | 223-312 | HIGH |
| `run_validator_allreduce()` | avg_handler.py | 125-252 | HIGH |
| `run_miner_allreduce()` | avg_handler.py | 384-462 | HIGH |

---

*Generated: 2025-12-06*
*Codebase Version: Based on commit 445eff0*
