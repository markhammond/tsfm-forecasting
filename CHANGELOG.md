# Changelog

## 0.3.0

One API over every model. It changes the interfaces all the packages are built on, so this time
update them together: a model package from 0.2.0 does not load with this `Tsfm.Forecasting`.

### Every model

- `IBarForecaster` (new): quantiles of the close's return from `BarSeries`, with each model's
  `MaxContext`, `MaxHorizon`, `ReadsBarTimes`, `MaxRowsPerPass` and `CheckpointName`. All four
  implement it. `IQuantileForecaster` extends it with joint forecasts of any series, and is
  implemented by TimesFM, t0 and Timestral as before.
- `BarSeries` (new) carries the bars, their close times and those of the bars to come, for
  markets that close.
- What a model cannot do it refuses, alike for each: a context or horizon past its limit, a missing
  value it cannot represent, an infinite one, times that do not run on. TimesFM used to read NaN
  as 0, Kronos to forecast from a window that one NaN had emptied of information, and t0 to
  answer one infinite value with a price of 0 at every quantile.
- Entries of a joint batch that differ in their target alone share one pass. Six targets of one
  context cost 2 to 6% more than one, where they cost 3.5 to 4 times as much.
- Forecasters are disposable, which frees the model. Layers free their inputs as they go, which
  nearly halves what a TimesFM pass of 64 windows holds.
- Forecasts are those of 0.2.0 bit for bit, but for Kronos's cache and entries that now share a
  pass, which agree to float32 rounding, and for what is listed below.

| 0.2.0 | 0.3.0 |
|---|---|
| `Forecast(ohlcva, horizon)` | `Forecast(new(ohlcva), horizon)`, an extension: needs `using Tsfm.Forecasting` |
| `ForecastBatch` of `ReadOnlyMemory<float>` | of `BarSeries` |
| `ForecastJoint`, `BatchOutputLength` | the same calls, now extensions |
| `ICheckpoint`, `DirectoryCheckpoint`, `EmbeddedCheckpoint` | `KronosWeights`: two `IModelWeights` and the context limit; `KronosMini.Instance` is one |
| `EmbeddedWeights`, abstract | concrete, its members now constructor arguments |
| TimesFM `MaxBatchPerPass`, entries | `MaxRowsPerPass`, variates |
| `new TimesFmForecaster(model, config, device)`, `new T0Forecaster(…)` | without the config, which the model holds |
| `TimesFmModel.Load(dir, …)`, `T0Model.Load(dir, …)` | `Load(new DirectoryWeights(dir), …)` |
| `T0Model.Load(config, stream, …)` | `Load` of your own `IModelWeights` |
| `TimesFmConfig.Load(path)`, `T0Config.Load(path)` | `Parse(json)` |
| `T0Forecaster.MaxHorizon`, a constant | a property |
| Kronos `Infer`, `InferBatch` | `ForecastBatch`, or `SamplePaths` for the share of rising paths and the like |
| Kronos `InferPath`, `RolloutAggregator` | `SamplePaths`: every rollout, to reduce as you like |
| `rollouts`, `greedy`, `temperature`, `topP`, `batch` | properties; `Temperature = 0` is greedy |
| `OutputCount`, `PathLength`, `KronosForecaster.Channels` | `BatchOutputLength`, `BarSeries.Channels` |
| `KronosSeries` | `BarSeries` |
| `KronosSeries.SeriesKey` | none: `SamplingSeeds.PerSeries` tells series apart by their last bar, and draws anew |
| `KronosModel.FromCheckpoint(ICheckpoint)`, the tokenizer's too | of `IModelWeights` |

### Tsfm.Forecasting.Kronos

- Kronos decodes through a key-value cache. A series' context is run once and shared by its
  rollouts, and each further bar costs one bar rather than the whole sequence: with 30
  rollouts about 40 times faster one bar ahead and 100 times eight ahead for Kronos-small on
  Metal, and 30 to 60 times for Kronos-mini on CPU. It agrees with 0.2.0 to float32 rounding:
  with the same draws about one sampled token in 20,000 differs, and its path from there on.
- `BarSeries.FutureTimeMs` takes the close times of the bars to forecast, as the reference's
  `y_timestamp`. Without it a series that is not evenly spaced is refused beyond one bar ahead;
  its first interval used to be taken for all of them.
- Quantiles are read off the sampled paths, at any levels.
- A negative or NaN temperature or nucleus cutoff is refused. It used to leave no token a
  probability, and to forecast all the same.
- Tests cover every step's logits against the full pass on tiny random-init models, so they
  bite in CI without weights, and whole paths on Kronos-mini.

### Tsfm.Forecasting.TimesFm

- A context of any length is accepted: it is left-padded onto the patch grid and the padding
  masked, as in the reference. One beyond the reference's 15,360 steps is refused. Nothing need
  follow the context unless a series is known into the future.
- Values known past the horizon are ignored, as t0 and Timestral do. They used to be read up to
  the end of what was supplied, and moved the forecast.
- Joint forecasts are detrended, as the reference's are: a series that mostly follows a straight
  line is forecast around it. `LinearDetrending = false` gives the forecasts of 0.2.0, which are
  better for a price. Bars are never detrended.
- `TimesFmConfig` has two more members, `UseLinearDetrending` and `LinearDetrendingThreshold`.

### Tsfm.Forecasting.Timestral

- Forecasts on Metal work. Every one used to throw: the scaler converted to float64, which Metal
  does not have, before leaving the device.

### Testing

- `Tsfm.Forecasting.Tests` holds every model to the shared interfaces, on random-init models.

## 0.2.0

### Tsfm.Forecasting.T0 (Apache-2.0) — new

- Inference for The Forecasting Company's **t0-alpha** (102M) and **t0-beta** (256M), ported
  from `tfc-t0` 0.6.0: causal scaler, patch encoder, alternating time/group transformer
  with xPos rotary embedding, residual decoder, monotone quantile head.
- `T0Forecaster` takes the TimesFM shape: `ForecastJoint` over variate-major series with
  known-future flags and a target index, and `Forecast` over OHLCVA for forward returns.
  Unlike TimesFM, any context length is accepted (left-padded onto the patch grid and
  masked), and up to 1024 steps are decoded in one pass.
- Each checkpoint's scaler convention is read from its `config.json`. t0-beta's differs
  from alpha's, and running it under alpha's loads cleanly and forecasts worse.
- Verified stage by stage against the reference, both checkpoints, including the
  quickstart notebook's electricity-price and M4 examples (`tests/Tsfm.Forecasting.T0.Parity`,
  `reference/dump_t0_parity.py`).
- Weights are Apache-2.0 but not packaged: each exceeds nuget.org's 250 MB limit.
  `scripts/fetch-t0-checkpoint.sh` fetches pinned revisions and checks their SHA-256.
- Not ported: autoregressive rollout past 1024 steps, quantile interpolation and tail
  extrapolation to levels off the trained grid, and the optional symmetric averaging,
  clipping and integer snapping.

- Weights are not bundled. The README gives pinned download commands with checksums for
  projects that only reference the package, and `Load` names them when files are missing.

### Tsfm.Forecasting.Timestral (Apache-2.0) — new

- Inference for Mistral AI's Timestral family — 5M, 28M, 123M, 209M — ported from
  `mistralai/timestral` 1.0.0: causal per-patch scaler, gated time/variate transformer with
  partial RoPE, Decoupled Horizon Forecasting decoder tokens, monotone 21-quantile head.
- `TimestralForecaster` takes the shared shape (`ForecastJoint`, `Forecast`, both batches)
  and applies the reference forecaster's defaults — symmetric averaging, non-negative
  clipping, advancing refine frame, quantile cap — so published numbers are reproduced.
  The mirrored input of symmetric averaging rides in the same forward pass.
- Verified stage by stage against the reference on all four sizes, with and without the
  defaults, including the covariate path and the shared notebook examples. Faster than the
  reference on CPU at every size.
- Context up to 32,768 steps, refused beyond; up to 1,024 steps forecast per pass.

### Tsfm.Forecasting.Timestral.Weights.5M and .28M (Mistral Modified MIT) — new

- Timestral-5M (21 MB) and -28M (111 MB) embedded at pinned revisions; the build checks
  each payload's SHA-256 and refuses one that differs.
- **Revenue-restricted, not open source**: the licence withholds all rights from companies
  above USD 20M monthly revenue. It ships verbatim as the package licence file, is
  readable at run time (`Timestral5M.License`), and must be accepted on install.
- 123M and 209M are fetched by `scripts/fetch-timestral-checkpoint.sh`, not packaged.

### Tsfm.Forecasting

- `IModelWeights`, `DirectoryWeights`, `EmbeddedWeights`: a tokenizer-free checkpoint
  abstraction beside `ICheckpoint`, used by the Timestral weights packages.

### Batching, across all the models

- `IQuantileForecaster` (new, in `Tsfm.Forecasting`): the shared `ForecastJoint` /
  `Forecast` / `Quantiles` shape, plus `ForecastJointBatch` and `ForecastBatch` over many
  entries sharing a horizon, written `[entry][step][quantile]` into a caller-sized span
  (`BatchOutputLength`). Entries are `JointSeries` / `ReadOnlyMemory<float>`, so anchors
  sliced from one history copy nothing. `TimesFmForecaster` and `T0Forecaster` implement it.
- t0 batches any entries in one pass — differing variates, contexts and known-future
  patterns — each its own attention group, shorter contexts left-padded and masked. Entries
  are ordered by context before being cut into passes of `MaxRowsPerPass` series. Verified
  against the reference in the parity harness.
- TimesFM stacks entries of one shape on the model's batch axis, `MaxBatchPerPass` at a
  time. The single calls now run as a batch of one; outputs are bit-identical to 0.1.3.
- `KronosForecaster.InferBatch` forecasts the final window of many series in one pass of
  `batch × rollouts` rows; row `i` equals the last row `InferPath` gives for series `i`
  alone, sampling included. `Infer` and `InferPath` share the refactored loop and are
  bit-identical to 0.1.3.
- `KronosForecaster.Seed` makes the sampling seed a host policy over the anchor bar and a
  series key (`KronosSeries.SeriesKey`, or `seriesKey:` on `Infer`/`InferPath`).
  `SamplingSeeds.AnchorTime`, the default, is the 0.1.x behaviour: series anchored on one bar
  share draws (common random numbers). `PerSeries` gives each key its own stream, and
  `Salted` derives a fresh reproducible run from any policy. Batch invariance holds under
  all of them; the default is bit-identical to 0.1.3.

### Packaging

`scripts/pack.sh` builds the whole set in one command — fetch, pack, verify — and prints
the order to upload in by hand.

All packages move to 0.2.0: the core gains the interface the model packages implement,
and a project reference packs an exact-version dependency.

### Samples and testing

- `samples/GroceryCovariates` runs on TimesFM, t0 or Timestral (`-- t0-beta`,
  `-- Timestral-28M`) through the interface.
- Batch tests for TimesFM and t0 run on small random-init models, so they bite in CI
  without weights; Kronos's run with the integration tests.
- `Tsfm.Forecasting.T0.Tests` checks structural invariants on a tiny random-init model, so
  they run in CI without weights: a target never reads its own future, known-future rows
  never read targets, time attention is causal, any context length is accepted. Behaviour
  on the published checkpoints is covered too, gated on their presence.

## 0.1.3 — 2026-09-02

### Joint forecasting with known-future covariates

- `TimesFmForecaster.ForecastJoint` takes several series at once (up to 32), attends over
  them jointly, and lets any of them carry values known into the future. Series are
  normalised per variate, so mixing a price in the thousands with a flag in {0,1} needs no
  scaling. There is no variate identity or ordering — the model sees anonymous series and
  infers their relationship from co-movement in the supplied window.
- A variate marked known-future is by construction not a forecast target; marking the
  target is refused, since that would hand a series its own future.
- The known future is gathered by rolling whole patches forward, so the context must be a
  positive multiple of the patch length and leave at least one patch after it. Both are
  now validated rather than producing a silently wrong anchor.
- The variate ceiling is read from the checkpoint rather than hardcoded: it sits in the
  same config block as the layer and head counts, so another checkpoint may declare a
  different figure. `TimesFmForecaster.MaxVariates` reports what the loaded one states.
- `samples/GroceryCovariates` reproduces the scenario from Google's covariates notebook —
  ice cream and sunscreen, with temperature and promotion known for both weeks. Its
  numbers are NOT comparable: the notebook uses the XReg path, which regresses covariates
  on forecast residuals, whereas 3.0 attends over them as variates.

### Packaging

Only `Tsfm.Forecasting.TimesFm` changed. The other four are republished at the same
version because a project reference packs an exact-version dependency, so TimesFm 0.1.3
requires a core 0.1.3 to resolve against.

### Testing

- `Tsfm.Forecasting.TimesFm.IntegrationTests` covers the joint API, including that
  changing a known-future variate actually moves the forecast, and that identical input
  does not. These are **local only**: the TimesFM checkpoint is ~1.2 GB and
  non-commercially licensed, so CI never fetches it and the tests pass vacuously there.
  CI runs them regardless, which proves they compile and start.

## 0.1.2 — 2026-09-02

Names two things that were previously literals a caller had to know.

- `KronosForecaster.Channels` replaces the bare `6` at every call site, and carries the
  row-major layout, the channel order and the amount derivation in its own documentation.
- `ICheckpoint.MaxContext` states the longest context a checkpoint can attend over: 2048
  for Kronos-mini, 512 for Kronos-small and -base. It varies by checkpoint, so it is not
  a constant of the architecture.
- `Infer` now refuses a context beyond that limit. Upstream truncates silently, which
  reads as a working call that quietly ignored the bars beyond the ceiling.
- The sample takes its context from the checkpoint rather than a hard-coded number, and
  selects its device through `DeviceType` rather than a string.

No change to inference; the ports remain parity-verified.

## 0.1.1 — 2026-09-02

### Projected paths

- `KronosForecaster.InferPath` writes the projected OHLCVA as `rows x horizon x 6`,
  sized by `PathLength`. The decode always produced all six channels; only the close
  was surfaced.
- Rollouts are reduced per channel per step by a caller-supplied `RolloutAggregator`
  (`ReadOnlySpan<float> -> float`), which is the shape the reference uses internally
  (`np.mean(preds, axis=1)`). `Mean` is the default, matching it; `Median`,
  `AtQuantile` and `Rollout` are provided. Samples are ordered by rollout index.
- Paths are frequently not well-formed candles, and this is the model rather than the
  port: channels decode independently with nothing tying `high` to `close`. A single
  rollout broke ordering in roughly 30% to 70% of candles depending on the checkpoint,
  smaller ones being worse; averaging across rollouts reduces that severalfold, cancelling
  the noise rather than enforcing anything.
  The reference does no post-processing either, and its headline example runs
  `sample_count=1`. Clamp if you need valid candles.

### Documentation reaches consumers

- `GenerateDocumentationFile` was never set, so 0.1.0 shipped no `.xml` and gave
  consumers no IntelliSense beyond signatures. All five packages now carry it.
- `Infer` documents every parameter, including which channels are filled rather than
  ignored — the model reads six and has no mask, and the reference derives amount as
  `volume * mean(open, high, low, close)`.
- Both forecasters record that inference is not thread safe.

### Allocation and API shape

- Per-window scratch is rented once and passed in pre-sliced rather than allocated per
  window, and the per-batch `ToArray()` in the sampler is gone.
- **Breaking:** `WriteStamp` takes `Span<float>` rather than `float[]`. Source-compatible
  for array callers, binary-breaking against 0.1.0.

The Kronos and TimesFM inference paths are otherwise unchanged and still parity-verified.

## 0.1.0 — 2026-08-30

First release of the family.

Supersedes `Kronos.Forecasting` 0.1.0, which was published under the previous name and
is deprecated in favour of `Tsfm.Forecasting.Kronos`. The Kronos code is unchanged; only
the package identity and namespace moved.

### Tsfm.Forecasting (MIT)

- `Safetensors` reader — checkpoints load without Python at build or run time
- `ICheckpoint`: weights as streams, from embedded resources or a directory

### Tsfm.Forecasting.Kronos (MIT)

- Kronos tokenizer (encode and decode) and autoregressive model, ported to TorchSharp
- `Tsfm.Forecasting.Kronos.Weights.Small` and `.Mini`, checkpoints embedded at pinned
  revisions
- Verified stage by stage against the reference on CPU and Metal

### Tsfm.Forecasting.TimesFm (Apache-2.0)

- TimesFM 3.0 inference: patch embedding, the mixing transformer stack (sequence
  attention, variate attention, feed-forward), quantile head, and the surrounding
  preprocessing — cumulative running statistics, RevIN, future-covariate rolling
- OHLCVA supplied as variates; one forward pass yields 64 steps at nine quantiles
- Verified stage by stage against the reference on CPU and Metal
- **No weights, and none can be published.** The checkpoints are non-commercial; see
  README and NOTICE

Licences differ per package because the ports derive from differently licensed sources.
Neural modules are deliberately not shared between the two adapters: RmsNorm, RoPE and
attention differ in exactly the details that parity checking exposed, and unifying them
would put a verified port at risk to save little.

Known limitations, all deliberate and documented in the README: neither model has a
key-value cache, so attention is recomputed per decode step to preserve checkable
parity; results are not bit-identical across devices; and Kronos's sampling stream
diverges from its reference in order to be batch-invariant, which the reference is not.
