# CLARE Stage 2 — Reject Inference Walkthrough

Dec 6, 2026 · @Ashvik Mishra

> **Update, Dec 7, 2026 (after Stage 5) [S1-19].** State was removed from the shared features, which are now **FICO, DTI, amount and purpose**. On the re-run the pseudo-reject experiment chose uplift again, with **k = 1.732** (was 1.753). Uplift's bias on 2014 pseudo-rejects is −0.9 pts (accepts-only −10.3). Rejected applicants' mean PD goes from 16.0% (accepts-only) to **27.8%**; the KGB 2015 AUC is still 0.630. This walkthrough keeps the original run's figures. Current figures are in [README.md](README.md).

## The big picture

Stage 2 gives rejected applicants a PD that corrects for selection bias: reject PD = min(1.753 × accepts-only PD, 0.95). A model trained on approved loans alone gives in-policy rejects a mean PD of 15.5%; after correction it is 27.2%.

Stage 1 learned only from loans Lending Club approved, because only those have outcomes. Rejected applicants were turned down for looking riskier, partly on information we cannot see. A model trained on approved loans is therefore too optimistic about anyone who looks like a reject. Correcting that is called **reject inference**.

### The approach in three steps

1. **Shared-feature model.** Build a PD model on the only five fields both the accepted and rejected files record the same way: FICO, DTI, loan amount, state and purpose.
2. **Pseudo-reject experiment.** Real rejects have no outcomes, so the riskiest 30% of *approved* loans are treated as rejects and their outcomes hidden. This measures how much the accepts-only model under-predicts them, and tests which correction recovers the truth.
3. **Apply the winner to real rejects.** Direct uplift won: it cut the bias on hidden rejects from −10.6 to −1.0 points.

### Four design rules

1. **Same fields, same definitions.** Both populations pass through matching functions that build identically named and typed columns. A field recorded differently in the two files (employment length) is excluded, because the model would learn the recording difference as risk.
2. **Measure the bias, don't assume it.** The uplift factor k is estimated from data where outcomes are known, then checked across reject rates and FICO bands.
3. **Out-of-time, vault untouched.** The experiment trains on 2007–2013 and is judged on 2014. The 2015 test set is used only for reporting, never to choose a method.
4. **No post-hoc calibration.** The only outcomes available for calibration are accepted-loan outcomes, and calibrating to them would pull reject PDs back down and undo the correction.

### Where Stage 2 sits in CLARE

| Applicant | PD used downstream | Source |
| --- | --- | --- |
| Approved, full bureau data | Stage 1 PD (68 features, AUC 0.685) | `artifacts/pd_model.joblib` |
| Rejected, in policy | Reject PD (uplift on 5 shared features) | `artifacts/stage2/ri_model.joblib` |
| Rejected, outside hard rules | None: hard decline in Stage 3 | — |

Stages 3–5 use the reject PDs to estimate what approving some rejected applicants would earn. The candidate pool is the 152,790 in-policy rejects from Jan–Oct 2013.

## Reject inference primer

Reject inference estimates how rejected applicants would have performed had they been approved. Stage 1's primer covers PD, AUC, decile ECE, calibration and monotonic constraints; this section adds the terms Stage 2 needs.

### Selection bias

A lender's approved book is not a random sample of applicants. The lender approved people who looked safe on everything it knew, including fields not in our shared set. Among applicants who look identical on the five shared fields, the ones Lending Club rejected were riskier on the fields we cannot see. A model trained on approved loans assigns them the default rate of their approved look-alikes, which is too low.

### Terms

| Term | Meaning | In this project |
| --- | --- | --- |
| Through-the-door population | Everyone who applied, approved or not | Accepted loans plus in-policy rejects, Jan 2007–Oct 2013 |
| KGB, known good/bad model | A model trained only on applicants with known outcomes, i.e. approved loans | XGBoost on 5 shared features; 2015 AUC 0.630 |
| Shared features | Fields both files record the same way | `fico`, `dti`, `loan_amnt`, `addr_state`, `purpose_group` |
| In-policy reject | A reject who passes the lender's hard rules, so a different model could have approved them | FICO 660–850, DTI under 35, $1k–$35k: 362,501 applications |
| Pseudo-reject | An approved loan treated as a reject: its outcome is hidden in training and revealed for scoring | The riskiest 30% of approved loans by a 68-feature score |
| Pseudo-accept | The approved loans left after pseudo-rejects are removed | The other 70% |
| k (uplift factor) | Actual default rate of pseudo-rejects ÷ mean PD the KGB gives them | 1.753 at the 30% rate |
| Bias | Mean predicted PD minus actual default rate. Negative = too optimistic | The main selection metric, measured on 2014 pseudo-rejects |
| Population weight | A weight on each reject so that rejects : accepted in training matches the real applicant mix | 0.751 |
| VantageScore 2.0 | A competing credit score on a 501–990 scale | Lending Club's reject file switches to it from Nov 2013, so later rejects are excluded |
| Policy code | Lending Club's flag for product type | 0 = public products, kept |

### The four correction methods

| Method | How rejects enter | Retrains? | What it assumes |
| --- | --- | --- | --- |
| Accepts-only | They don't | — | Rejects behave like approved look-alikes (no correction) |
| Fuzzy augmentation | Each reject twice: bad with weight PD, good with weight 1 − PD | Yes | Same as accepts-only, so it adds no information |
| Parceling | As fuzzy, but bad weight = min(k × PD, 0.95) | Yes | Rejects are k times riskier, applied through retraining |
| Direct uplift | Not in training: reject PD = min(k × KGB PD, 0.95) | No | Rejects are k times riskier, applied only to known rejects |

Two industry methods were ruled out. Inverse-probability reweighting assumes rejection depended only on the shared fields, which is false here. A hard cutoff (label every reject bad, or all below a score bad) is known to be biased.

## Code map

Stage 2 adds two modules to the `clare/` package; the notebook `stage-2/stage2-reject-inference.ipynb` calls them in order.

| Module | What it holds | Key functions and constants |
| --- | --- | --- |
| `clare/rejects.py` | Loading, filtering and shared features for both files | `FICO_ERA_START/END` (Jan 2007, Oct 2013); `MIN_SCORE, MAX_SCORE = 660, 850`; `MAX_DTI = 35`; `MIN_AMOUNT, MAX_AMOUNT = 1000, 35000`; `SHARED_FEATURES`; `PURPOSE_CODES`; `load_rejects()`; `filter_rejects()`; `shared_from_rejects()`; `shared_from_accepted()`; `title_to_purpose()`; `count_accepted_issued()`; `band()`; `FICO_BANDS`; `DTI_BANDS` |
| `clare/reject_inference.py` | Models, correction methods and the experiment | `SHARED_MONOTONE`; `MAX_BAD_PROB = 0.95`; `AUC_TOLERANCE = 0.005`; `make_shared_pipeline()`; `SharedPD`; `UpliftPD`; `augment()`; `fit_method()`; `estimate_k()`; `riskiest_mask()`; `evaluate()`; `k_by_band()`; `run_pseudo_reject_experiment()`; `choose_winner()` |
| `clare/config.py` (changed) | Adds the Stage 2 output folder and shared XGBoost settings | `STAGE2_DIR`; `XGB_PARAMS` (300 trees, learning rate 0.05, depth 5) |
| `clare/artifacts.py` (changed) | Adds generic save and load helpers | `save_bundle()`; `load_model()` |

### How the pieces connect

- **`shared_from_rejects` / `shared_from_accepted`** return the same five columns with the same names and types. Accepted FICO is the midpoint of `fico_range_low` and `fico_range_high`; reject FICO is `Risk_Score`. Accepted purpose codes outside the known 14 become `other`.
- **`_map_title`** maps a reject's free-text loan title to a purpose code. An exact code is used as-is. Otherwise regex rules are tried in order and the first match wins, so specific rules come first: "credit card consolidation" is `credit_card`, not `debt_consolidation`. `title_to_purpose` maps unique titles only, then broadcasts, for speed.
- **`make_shared_pipeline`** passes numeric columns through, imputes and one-hot encodes the categoricals (`handle_unknown="ignore"`, so an unseen state doesn't crash scoring), then fits XGBoost with monotonic constraints: `fico: -1`, `dti: +1`, `loan_amnt: +1`.
- **`SharedPD`** wraps that pipeline. `.fit()` passes `sample_weight` through to XGBoost; `.predict_pd()` selects the five features itself and clips to \[0.0005, 0.9995\]. It has no calibrator, by design.
- **`UpliftPD`** holds a fitted KGB and a k. `.predict_pd()` returns `min(k × kgb.predict_pd(X), 0.95)`. Nothing is trained.
- **`augment`** builds each method's training set. Accepted rows get weight 1. For fuzzy and parceling, the reject frame is stacked twice: once labelled 1 with weight `reject_weight × p_bad`, once labelled 0 with weight `reject_weight × (1 − p_bad)`. `p_bad` is the PD (fuzzy) or `min(k × PD, 0.95)` (parceling).
- **`riskiest_mask`** marks exactly round(frac × n) rows with the highest score, using a stable sort so results repeat.
- **`save_bundle`** writes models as joblib, dicts as JSON (numpy scalars converted) and frames as parquet, then returns file sizes.
- Tags such as `[S2-01]` point to decisions in `docs/stage2-reject-inference-PRD.md`.

## Notebook walkthrough

The notebook has 19 cells in 8 sections and runs in about 2 minutes on a laptop GPU. Each part below gives what the cell does, the code behind it, why, and what it printed on the last run.

&#91;embedded content: Stage 2 pipeline · 2 inputs, 1 experiment, 1 output\]

The top row measures the bias on approved loans; the bottom row prepares the real rejects; the two meet in the reject PD.

### Cell 0: title and scope

Markdown only. It states the problem (an accepts-only model is too optimistic about rejects) and the role split: Stage 1's PD stays the scorer for applicants with full bureau data, and Stage 2's reject PD scores rejected applicants only.

### Cell 1: setup and loading

- `REPO_ROOT = next(...)` walks up to the folder holding `clare/` and adds it to `sys.path`, as in Stage 1.
- `get_xgb_device()` printed `cuda`.
- Loads Stage 1's outputs: `scored_loans.parquet` (every accepted loan with its Stage 1 `pd` and `split`), the 68-feature list, and the calibrated PD model.
- Output: train **172,988** · validation **162,570** · test **283,026** accepted loans.

### Cells 2–3: rejected applications

`filter_rejects(load_rejects())` parses the application date and strips `%` from DTI, then filters in three steps, logging the count after each:

| Step | Rule | Why | Rows left |
| --- | --- | --- | --- |
| Raw | — | — | 27,648,741 |
| FICO era | Application date Jan 2007–Oct 2013 | From Nov 2013 `Risk_Score` is VantageScore 2.0 (up to 990), not comparable with FICO | 1,391,044 |
| Public products | `Policy Code == 0` | Code 2 marks non-public products; none were present | 1,391,044 |
| In-policy | FICO 660–850, 0 ≤ DTI < 35, $1k–$35k, state present | Lending Club's hard rules as seen in accepted loans. Anyone outside them would be declined by any policy | **362,501** (26.1%) |

`shared_from_rejects` then builds the five shared columns plus `app_date`. Purpose mapping results: 70.1% of titles are already a purpose code, 19.4% are keyword-mapped to a specific code, and 10.5% become `other`.

The comparison tables confirm rejects differ from accepted loans:

| Feature | Accepted (train) mean | In-policy rejects mean |
| --- | --- | --- |
| FICO | 702.0 | 698.8 |
| DTI | 16.1 | 17.2 (wider spread: 75th percentile 26.2 vs 21.5) |
| Loan amount | $11,903 | $16,220 |

Rejects also ask for more `other` (19.2% vs 5.9%), `small_business` (5.2% vs 1.9%) and `car` (5.0% vs 1.5%), and less `debt_consolidation` (39.7% vs 54.9%) and `credit_card` (13.5% vs 22.7%).

**Employment length is excluded.** 65% of in-policy rejects say "< 1 year", against 8% of accepted loans. That is a recording artifact; a model using it would learn "this row came from the reject file".

### Cells 4–5: population weights

Stage 1 kept only matured, resolved, 36-month loans, so the accepted pool is smaller than what Lending Club actually issued. Counting each reject as one row would over-represent rejects.

```latex
w_{reject} = \frac{\text{accepted loans in training, same window}}{\text{all loans issued in the window}} = \frac{151{,}001}{200{,}976} = 0.751
```

- `count_accepted_issued()` reads only `issue_d` from the raw accepted CSV and counts every loan issued Jan 2007–Oct 2013, any term or status: 200,976.
- The real in-policy ratio is 362,501 rejects to 200,976 loans, **1.80 : 1**.
- Training keeps 151,001 of those loans. Weighting each reject 0.751 gives 272,361 weighted rejects, which is 1.80 × 151,001: the real mix is preserved.
- The weight is used only for the final parceling model. In the experiment, pseudo-rejects come from the training pool itself, so they already sit in their natural proportion.

### Cells 6–7: accepts-only baseline (KGB)

`fit_method("accepts_only", acc_train, y_train)` trains XGBoost on the five shared features of accepted loans, with Stage 1's settings and monotonic constraints.

| Model | Split | AUC | Decile ECE | Mean PD | Actual default rate |
| --- | --- | --- | --- | --- | --- |
| Stage 1 (68 features) | 2015 | 0.6845 | 0.0105 | 13.9% | 14.9% |
| KGB (5 features) | 2014 | 0.6259 | 0.0039 | 13.6% | 13.7% |
| KGB (5 features) | 2015 | 0.6299 | 0.0112 | 13.8% | 14.9% |

- With 5 fields instead of 68 the KGB ranks worse (0.63 vs 0.68). That is why Stage 1 stays the scorer for approved applicants.
- On accepted loans the KGB is well calibrated.
- It gives in-policy rejects a mean PD of 15.5%, against 12.4% for accepted loans. It sees rejects as riskier; the rest of the notebook asks whether it sees them as risky enough.

### Cells 8–10: pseudo-reject experiment

This is the core of the stage. Real rejects have no outcomes, so the correction methods are tested on approved loans whose outcomes are hidden on purpose.

**Step A: an honest risk ranking for the training window.**

```python
oof_stage1 = cross_val_predict(clone(stage1_model.pipeline), train_acc[stage1_features], y_train,
                               cv=KFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
```

- Lending Club saw far more than five fields, so the 68-feature Stage 1 spec stands in for its richer view when choosing who to "reject".
- The predictions are **out-of-fold**: each loan is scored by a model trained on the other four folds. Stage 1's own in-sample scores partly memorise outcomes, which would leak them into the pseudo-reject choice.
- Out-of-fold AUC was 0.6817, close to Stage 1's true out-of-sample 0.685, which confirms the scores are honest.
- For 2014, Stage 1's saved `pd` is already out-of-sample (trained on 2007–2013) and is used directly.

**Step B: `run_pseudo_reject_experiment`, once per reject rate (20%, 30%, 40%).**

1. `riskiest_mask` marks the riskiest share of the training window (by the out-of-fold score) and of 2014 (by Stage 1's PD) as pseudo-rejects.
2. Fit the KGB on pseudo-accepts only; pseudo-reject outcomes stay hidden.
3. Estimate k by revealing the hidden outcomes: `k = mean(y_hidden) / mean(kgb.predict_pd(X_rejects))`. This measures the selection bias directly.
4. Fit fuzzy and parceling on pseudo-accepts plus pseudo-rejects. Uplift needs no fitting: on 2014 it gives `min(k × KGB PD, 0.95)` to pseudo-rejects and the KGB PD to everyone else.
5. `evaluate` scores each method on 2014: bias on pseudo-rejects, plus AUC and decile ECE on the whole 2014 population.
6. `k_by_band` recomputes k within each FICO band.

**Step C: `choose_winner`.** Keep methods whose 2014 population AUC is no more than 0.005 below accepts-only; of those, pick the smallest |bias| on pseudo-rejects. The decision uses the 30% run; 20% and 40% are sensitivity checks.

**Results at the 30% reject rate** (2014 pseudo-rejects actually defaulted at 23.2%, pseudo-accepts at 9.7%):

| Method | Mean PD, pseudo-rejects | Bias, pseudo-rejects | Mean PD, pseudo-accepts | Population AUC | Population decile ECE |
| --- | --- | --- | --- | --- | --- |
| Accepts-only | 12.7% | −10.6 pts | 9.3% | 0.617 | 0.034 |
| Fuzzy | 12.7% | −10.6 pts | 9.4% | 0.618 | 0.034 |
| Parceling (k = 1.753) | 18.4% | −4.9 pts | 11.7% | 0.624 | 0.012 |
| **Uplift (k = 1.753), winner** | **22.2%** | **−1.0 pts** | 9.3% | 0.653 | 0.015 |

Why each method behaves as it does:

- **Accepts-only** under-predicts pseudo-rejects by about 10 points: they default at 23% and it says 13%. This is the selection bias.
- **Fuzzy changes nothing.** Its soft labels are the KGB's own predictions, so retraining on them repeats what the model already believes.
- **Parceling helps but leaks onto good applicants.** A model on five fields cannot tell a reject from an approved look-alike, so pushing rejects' PDs up pushes look-alikes up too. Pseudo-accepts go from 9.3% to 11.7% against an actual 9.7%, and 4.9 points of reject bias remain.
- **Uplift works because it uses one more fact: who was rejected.** The decision engine always knows that, so the correction lands only on rejects.

**Stability.** k was 1.735 / 1.753 / 1.800 at 20 / 30 / 40%, and uplift's bias stayed at −1.0 / −1.0 / −0.9 points (parceling: −6.4 / −4.9 / −3.8).

**k by FICO band (30% run):**

| FICO band | Pseudo-rejects | Actual default rate | Mean KGB PD | k |
| --- | --- | --- | --- | --- |
| 660–680 | 25,736 | 22.6% | 12.7% | 1.78 |
| 680–700 | 18,128 | 20.2% | 11.9% | 1.70 |
| 700–720 | 5,699 | 19.7% | 11.3% | 1.74 |
| 720–750 | 1,855 | 19.2% | 10.7% | 1.79 |
| 750–800 | 456 | 22.6% | 8.9% | 2.53 |
| 800+ | 20 | 5.0% | 7.1% | 0.71 |

k sits at 1.70–1.79 in the four bands that hold 99% of pseudo-rejects, so one multiplier is defensible. The 750+ bands are too thin to estimate.

**Cell 10** plots |bias| by method and reject rate; uplift's bar is the smallest at every rate.

### Cells 11–12: final reject-inferred model

Both correction methods are now built on the 362,501 real in-policy rejects, using k = 1.753 from the 30% run, with k × 0.8 and k × 1.2 as sensitivity checks.

```python
parcel_models = {label: fit_method("parcel", acc_train, y_train, rej, pd_kgb_rej,
                                   k=m * k_hat, reject_weight=reject_weight) ...}
uplift_models = {label: UpliftPD(kgb, m * k_hat) ...}
```

- **Parceling** retrains on all accepted training loans plus rejects, each carrying the 0.751 population weight times its bad or good share.
- **Uplift** wraps the existing KGB; nothing is retrained.

2015 accepted loans (actual default rate 14.9%) are used only to report what each model does to approved applicants:

| Model | k | 2015 accepted AUC | 2015 accepted decile ECE | 2015 accepted mean PD | Rejects' mean PD |
| --- | --- | --- | --- | --- | --- |
| KGB (accepts-only) | — | 0.630 | 0.011 | 13.8% | 15.5% |
| Parceling, k × 0.8 | 1.40 | 0.630 | 0.019 | 16.8% | 20.2% |
| Parceling, k × 1.0 | 1.75 | 0.628 | 0.045 | 19.4% | 24.3% |
| Parceling, k × 1.2 | 2.10 | 0.627 | 0.072 | 22.0% | 28.3% |
| Uplift, k × 0.8 | 1.40 | 0.630 | 0.011 | 13.8% | 21.8% |
| **Uplift, k × 1.0 (selected)** | **1.75** | **0.630** | **0.011** | **13.8%** | **27.2%** |
| Uplift, k × 1.2 | 2.10 | 0.630 | 0.011 | 13.8% | 32.6% |

- Parceling repeats its experiment side effect: at k × 1.0 it predicts 19.4% for accepted loans that defaulted at 14.9%.
- Uplift leaves accepted applicants on the KGB PD by construction, so its accepted-loan metrics equal the KGB's.
- The selected model is `ri_model = uplift_models["k x 1.0"]`. Parceling's PDs are kept as `pd_parcel` for comparison.

**Key assumption:** real rejects are at least as much riskier than their approved look-alikes as pseudo-rejects are. Lending Club declined real rejects using information we never see, so the true gap is plausibly larger, which makes 27.2% a likely lower bound.

### Cells 13–14: PD shift report

Reject inference raises every reject's PD by the same factor, 1.753, so the shift in points is largest where risk is highest. The cell adds `fico_band` and `dti_band` with `band()` (a left-closed `pd.cut`), then `shift_table` reports the mean of each PD, the shift in points and the ratio per band.

&#91;embedded content: stage2-reject-inference.ipynb, cell 14 · 362,501 in-policy rejects, Jan 2007–Oct 2013\]

- **By DTI band** the reject-inferred PD rises from 21.3% (DTI 0–10) to 34.1% (DTI 30–35), a shift of +9.2 to +14.7 points.
- The ratio is 1.753 in every band; it dips to 1.752 at the riskiest end where the 0.95 cap binds. Ranking among rejects is therefore exactly the KGB's; only the level changes.
- **Expansion pool:** the 152,790 in-policy rejects from Jan–Oct 2013, the latest FICO-era applicants. Their reject-inferred PD has a median of 26.4% and a 10th–90th percentile range of 14.2%–43.3% (KGB: median 15.0%).
- The cell's histogram overlays 2015 accepted loans under the KGB, 2013 rejects under the KGB, and 2013 rejects under the reject-inferred PD, which sits visibly further right.

### Cells 15–16: acceptance criteria

All five PRD checks pass:

| Check | Result |
| --- | --- |
| Winner (uplift) has lower \|bias\| than accepts-only on 2014 pseudo-rejects | Pass: −1.0 vs −10.6 pts |
| Reject-PD method keeps 2015 accepted AUC within 0.01 of the KGB | Pass: 0.630 vs 0.630 |
| Mean reject-inferred PD ≥ mean KGB PD for rejects | Pass: 27.2% vs 15.5% |
| Reject-inferred PD falls across FICO bands (bands with n ≥ 500) | Pass |
| Reject-inferred PD rises across DTI bands | Pass |

The monotonicity checks use `np.all(np.diff(...) <= 0)` (or `>= 0`) on the band means.

### Cells 17–18: saving artifacts

`save_bundle(STAGE2_DIR, ...)` writes to `artifacts/stage2/` (gitignored; re-running the notebook recreates it):

| File | Contents | Size |
| --- | --- | --- |
| `ri_model.joblib` | Selected reject PD: `UpliftPD` (KGB × 1.753, capped at 0.95). **Rejected applicants only.** | 0.62 MB |
| `kgb_model.joblib` | Accepts-only `SharedPD` | 0.62 MB |
| `parcel_model.joblib` | Parceling model at k × 1.0, kept for comparison | 0.71 MB |
| `scored_rejects.parquet` | 362,501 rejects: shared features, `pd_kgb`, `pd_ri`, `pd_parcel`, `app_date`, `expansion_pool` | 6.84 MB |
| `experiment.json` | All experiment rows, k by reject rate and FICO band, winner | 0.01 MB |
| `metrics.json` | Filtering counts, reject weight, baseline and final tables, acceptance checks | <0.01 MB |

A reload check loads `ri_model` fresh and rescores 5,000 rejects: max PD difference 0.00. Every model is called as `.predict_pd(df)` on a frame with `fico, dti, loan_amnt, addr_state, purpose_group`.

## Decision log

Stage 2's design decisions are recorded in `docs/stage2-reject-inference-PRD.md`; the one follow-up change, S2-01, switched the selected method from parceling to direct uplift.

| Decision | Why | Evidence |
| --- | --- | --- |
| Stage 1 stays the scorer for approved applicants; Stage 2 scores rejects only | Five shared fields rank far worse than 68 | 2015 AUC 0.630 vs 0.685 |
| Rejects limited to the FICO era (Jan 2007–Oct 2013) | Later reject scores are VantageScore 2.0, not comparable with FICO | 1,391,044 rows kept of 27.6M |
| In-policy rejects only | Applicants outside the hard rules would be declined by any policy; Stage 3 treats them as hard declines | 362,501 kept, 26.1% of FICO-era rejects |
| Expansion pool = Jan–Oct 2013 in-policy rejects | Latest applicants with a comparable score | 152,790 applicants |
| Employment length excluded | Recorded differently in the two files | "< 1 year": 65% of rejects vs 8% of accepted |
| Zip code and dates excluded | Fair-lending proxy risk (as S1-13); application date is not issue date | — |
| Monotonic constraints on FICO, DTI, amount | Economic sense, consistent with Stage 1 | All 5 acceptance checks pass |
| No post-hoc calibration on shared-feature models | Calibrating to accepted outcomes would undo the correction | — |
| Population weight 0.751 on rejects (parceling) | Keep rejects : accepted at the real 1.80 : 1 mix | 151,001 ÷ 200,976 |
| k estimated from data, not assumed | Pseudo-rejects have known outcomes | k = 1.753; 1.735–1.800 across rates |
| Out-of-fold Stage 1 scores to pick pseudo-rejects | In-sample scores would leak outcomes into the selection | Out-of-fold AUC 0.682 |
| Winner rule: smallest \|bias\|, AUC within 0.005 of accepts-only | Bias on rejects is the target; the AUC rule guards ranking | `AUC_TOLERANCE = 0.005` |
| Inverse-probability reweighting and hard cutoff not used | IPW assumes rejection depended only on shared fields; hard cutoff is known to be biased | — |
| **S2-01:** direct uplift added and selected | Parceling left −4.9 pts of bias and raised look-alikes' PDs | Bias −1.0 / −1.0 / −0.9 pts at 20 / 30 / 40% |
| Bad probability capped at 0.95 | No applicant treated as a certain default | `MAX_BAD_PROB = 0.95` |

## Known limitations

- **k transfer.** k is measured on pseudo-rejects, whom Lending Club in fact approved. Real rejects were declined on information we can't see, so their gap may be larger and 27.2% is likely a lower bound. Stage 3 should also test k × 1.2 (32.6%).
- **One k for everyone.** Supported where data is sufficient (1.70–1.79 across the main FICO bands); the 750+ bands are too thin to estimate separately.
- **Ranking within rejects comes from the 5-field KGB** (AUC about 0.63). Uplift fixes the level of reject PDs, not their order.
- **Uplift's population AUC is flattering.** Pseudo-rejects were chosen by Stage 1's ranking, so the reject flag itself carries risk information and lifts AUC to 0.653. The AUC rule only guards against a method that damages ranking.
- **Some acceptance checks are easy for uplift.** Accepted AUC equals the KGB's by construction, and the FICO and DTI checks follow from the KGB's monotonic constraints times a constant.
- **Unknown term.** Rejected applications have no term field; they are treated as 36-month requests.
- **Repeat applicants.** The reject file has no ID to deduplicate people who applied more than once.
- **Score mismatch.** Accepted FICO is a range midpoint; reject FICO is a single score (about 2 points apart on average).
- **Out-of-period.** The expansion pool is scored as of 2013, while Stages 3–5 backtest on 2015.

## Questions to expect

**Why not just use Stage 1's model on rejects?** Stage 1 needs 68 bureau fields; the reject file has five of them. It would also carry the same selection bias.

**Why does fuzzy augmentation do nothing?** Its soft labels are the KGB's own predictions, so retraining on them teaches the model what it already believes. Showing this is itself a finding reviewers expect.

**Why does parceling over-predict approved applicants?** With five fields the model cannot tell a reject from an approved look-alike, so raising one raises both: 19.4% predicted vs 14.9% actual on 2015 accepted loans.

**Isn't uplift cheating by using the reject flag?** No. In production the decision engine always knows whether an applicant was rejected by the current policy, so the flag is available at decision time.

**Why out-of-fold predictions for the training window?** Stage 1 was trained on those loans, so its in-sample scores partly memorise outcomes. Out-of-fold scores (AUC 0.682) behave like true out-of-sample ones.

**Why is the 2015 test set in Section 5 at all?** Only to report what each model does to approved applicants. Every choice was made on 2014.

**Why not calibrate the reject model?** The only outcomes to calibrate against are accepted-loan outcomes, which would pull reject PDs back to accepted-loan levels.

**Why weight rejects by 0.751?** Stage 1 kept only matured 36-month loans, so the accepted pool is smaller than what was issued. The weight restores the real 1.80 rejects per issued loan.

**Why exclude employment length?** 65% of rejects say "< 1 year" against 8% of accepted loans, a recording difference the model would mistake for risk.

**What does a reject PD of 27% mean in money?** On an $8,000 exposure with 70% loss given default, expected loss is 0.27 × 0.70 × $8,000 = $1,512, against $868 at the uncorrected 15.5%.

**How would someone use the model?** Through the Stage 4 engine: `DecisionEngine.load().decide(applicant, route="shared")` with `fico`, `dti`, `loan_amnt` and `purpose_group` (state is no longer used). Directly, `load_model("ri_model", STAGE2_DIR).predict_pd(df)` on those four fields, for rejected applicants only. Applied to approved applicants it would wrongly multiply their PD by 1.73.

## Changes from the fixes PRD

A code review of all five stages ([docs/fixes-PRD.md](../docs/fixes-PRD.md), Dec 7, 2026) changed nothing in the Stage 2 model or its results (k = 1.732). It added:

| Fix | What it means for Stage 2 |
| --- | --- |
| k is the top model risk [F-09] | The root README's model risk register lists k first. It is measured on pseudo-rejects (the riskiest 30% by Stage 1), while Lending Club also rejected for reasons the data doesn't show (verification, fraud, policy), so the real gap may be larger. Mitigation: rejected applicants must stay profitable at k × 1.2, and a PD ceiling keeps the combined book at Lending Club's default rate. Validation needs outcomes from a small test-and-learn sample of approved rejects |
| Explicit route [F-01] | The engine never sends an applicant to this model on its own: the caller must say `route="shared"`. Before, a full application missing one field was silently scored here, at 1.73× the PD |
| DTI limit [F-21] | The engine accepts rejected applicants only with DTI < 35, the range k was measured on (full applications: < 40) |
| Model version [F-04, F-19] | Stage 2's `provenance.json` records the Stage 1 model it was built from; Stage 4 records a hash of Stage 2's outputs. Re-running Stage 2 means re-running Stages 4–5 |
