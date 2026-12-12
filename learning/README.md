# Learning and training experiments

This pipeline runs the report's R4, R5, R7, and R11 experiments on the fork's prepared FI-2010 data. Run it from the repository root. The original `train.py` and `compare_heads.py` entry points remain available.

## Reproduce

```bash
python -m pip install -r requirements.txt
python -m learning.train --suite R4 --device cpu --smoke --epochs 2 --train-limit 2048 --val-limit 1024
python -m learning.train --suite R4 --device cuda
python -m learning.train --suite R5 --device cuda
python -m learning.train --suite R7 --device cuda
python -m learning.train --suite R11 --device cuda
python -m learning.analyze research-results
```

Use repeated `--experiment` flags to queue specific candidates. For rolling validation use `--val-day 4`, `5`, `6`, or `7`. Training ends the day before validation. Keep seeds and configuration matched between candidates and their controls. Use `--horizon 20`, `50`, or `100` for the single-target suites. R5 and REG2 always use all four horizons.

Each experiment writes its own best checkpoint, epoch-level resume checkpoint, validation predictions, and metrics. Repeated invocations skip completed runs under the same configuration. An interrupted run resumes from its last completed epoch when the output folder has been preserved. Use a different output root when changing configuration outside the horizon, seed or rolling-day arguments. The Colab notebook packages results and supports restoring a previous ZIP. Keep the full run and smoke results in their respective folders.

## Controls and decisions

| ID | Implementation | Decision |
|---|---|---|
| HD0 | Matched categorical CE. Seed-0 H10 day-7 full run verifies and reuses the fork's saved checkpoint by default. Use `--retrain-hd0` for a fresh matched run. | Recover movement and conditional direction from the joint distribution. |
| HD1–HD3 | Shared encoder. Train with direction loss weights 1, 2 and 4 and full-batch averaging of the masked term. | Compare joint NLL and calibrated deployable three-class MCC, movement ROC/PR and direction AUC on actual movers. |
| HD4–HD5 | Two independent encoders at weight 1. HD4 gives each encoder F3. HD5 selects seven F3 channels for activity/spread/volatility and seven for imbalance/OFI/microprice. | Test whether specialization pays for the additional encoder. |
| HD6 | Gradient-boosted movement on endpoint activity channels, with direction from a full-F3 minGRU. Includes tree nodes and upper-bound comparisons in the cost record. | Count the tree and minGRU together at deployment. |
| MH0 | Four independent minGRUs, each using the joint suite's identical H100-support endpoints. | Baseline per horizon and sum the four inference graphs for total cost. |
| MH1 | Shared minGRU, four classification heads, equal CE weights. | Compare each head with MH0 on every matched fold. |
| MH2 | Weight CE by inverse training-prior entropy. Rescale weights to mean one. | Inspect negative transfer and per-head calibration. |
| MH3 | Equal CE plus prediction of H10 absolute return and the next spread, OFI and volatility features. Weight the mean auxiliary Huber by 0.25. | Evaluate the four deployed categorical heads. Strip training heads. |
| REG0 | Huber on forward return in basis points. Scale by the training-only 75th percentile of genuine absolute moves. Use a 0.01 bp floor. | Compare MAE, RMSE, rank correlation, sign accuracy and a half-spread entry proxy with zero/Ridge controls. |
| REG1 | CE plus Huber. Try 0.25×, 1× and 4× the training-batch encoder gradient matching ratio. | Compare categorical performance with matched HD0 and auxiliary forecasts with regression controls. Strip the regression head for classification-only deployment. |
| REG2 | Direct 0.1, 0.5 and 0.9 quantiles at four horizons, selected by validation pinball loss. | Report crossing, marginal coverage and central interval coverage with unconditional training quantiles and zero/Ridge point controls. |
| SSL0 | Random-initialisation supervised control. | Match its architecture and fine-tuning budget to SSL1–SSL4. |
| SSL1 | Causal reconstruction of 10-row masked patches in the 40 relative-book features. | Measure downstream validation and extra training time. |
| SSL2 | Predict the next spread, imbalance and OFI features from the current history. | Measure downstream validation under the same endpoints. |
| SSL3 | Contrast two historical masked views. Mask overlapping input windows out of the in-batch negative set. | Measure downstream validation under the same endpoints. |
| SSL4 | Use SSL1 reconstruction on an independent, segmented development dataset. | Requires independent provenance and a held-out-free source, described below. |

For screening, use H10, seed 0 and validation day 7. Advance candidates based on cross-fitted MCC, macro-F1, NLL and cost together. Compare R5 per horizon against MH0 to detect negative transfer. Examine paired differences across rolling days and at least three seeds before choosing a deployable architecture. Final comparisons require frozen choices and an independent holdout.

## Protocol and outputs

- Corrected forward labels use the mean of the next 1, 2, 5 or 10 stored mid-prices relative to the final observed mid. Horizon names H10–H100 follow the repository's raw-event naming. Thresholds match the shipped training stationary share as closely as the discrete return distribution permits. Normalisation and scales use training observations only.
- Stock-day windows use exact segmentation in development. The oldest input is 99 stored rows before the endpoint. The conservative purge uses 10, 20, 50 or 100 stored rows at each stock-day end. Common-support controls fit their thresholds on the same eligible training endpoints as joint models.
- Models use Conv4, two 64-channel minGRU blocks, expansion 2, dropout 0.1 and no MLP. Optimisation uses AdamW, 10% linear warm-up, cosine decay, batch 256, gradient clipping 1, initial LR 0.001 and weight decay 0.01. Full budgets cap at 20 epochs with patience five. Classification checkpoints use categorical validation NLL, averaged over applicable heads. Pure regression uses Huber or pinball.
- Offset and temperature fitting cross stocks 0–2 vs 3–4. Offset selection maximises macro-F1 using the repository's full grid from −1 to +3 in steps of 0.05. Smoke uses a coarser grid. The raw distributions supply probability metrics. The offsets only change the deployed class decision.
- Historical evaluation is optional. Freeze the development selection, then repeat the chosen experiment command with `--historical` to score the saved checkpoint using the all-validation fitted offsets and temperature. Results cover days 8–9. Day 10's boundaries in the fork are heuristic and are omitted from this exact-boundary evaluation. All three historical days were previously inspected.
- MACs count linear and convolution layers. Tree nodes and comparisons are reported separately. Recurrent scan, activations, normalisation, features, comparisons, sigmoid probability reconstruction and board-level latency/power are outside the MAC estimate.
- The half-spread entry proxy uses the sign of the predicted return when its magnitude exceeds half the observed spread. It subtracts half of that entry spread from the signed realised return. This is a diagnostic in basis points and excludes execution, fees and exit costs.
- Paired comparison intervals use fixed fitted predictions and resample 500-row validation blocks within stock. They measure exploratory within-fold uncertainty. Generalisation still requires rolling validation and an independent holdout.

## External SSL4 data

The pinned public LOBSTER AAPL 2012-06-21 academic sample provides one independent market day. Stage it with
`python -m learning.lobster_sample --out data/lobster-ssl4` and pass its manifest using
`--external data/lobster-ssl4/manifest.json`. The converter checks event/snapshot counts and ordering,
splits at invalid or halt rows, and harmonises LOBSTER fixed-point prices and share counts to F3 inputs.

For another verified independent dataset, supply `--external path/to/manifest.json`. Each segment file must contain one stock-day in `[rows, 10, 4]` format with ask price, ask volume, bid price and bid volume. Use no held-out observations. The manifest should record the data source, period, licence and reason it is independent of FI-2010.

```json
{
  "provenance": "Source, dates, instruments, licence and independence evidence",
  "independent_development_data": true,
  "segments": [{"file": "stock_day.npy", "sha256": "<sha256>"}]
}
```

The runner verifies file digests and basic quote validity, checks for detectable reuse of development price-ratio sequences, and rejects known FI-2010 file digests. A distinct source and auditable source dates are required to establish independence.

## Colab

Open `notebooks/learning_workstream.ipynb`, choose the GPU runtime, and run all cells. The notebook starts in R4 smoke mode. To launch an experiment after the smoke checks, set `MODE` and `EXPERIMENTS` in the configuration cell. Optional ZIP restore and ZIP export operate through the browser without mounting Drive.
