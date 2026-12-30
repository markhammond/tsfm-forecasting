using static TorchSharp.torch;

namespace Tsfm.Forecasting.Timestral;

/// <summary>
/// Quantile forecasts from a Timestral checkpoint: of the close from OHLCVA bars, or jointly
/// over any series, some of which may be known into the future. NaN is a missing observation.
///
/// <para>Around the network it applies what the reference forecaster applies by default,
/// so published numbers are reproduced: each horizon patch is moved into the advancing
/// refine frame it was trained in, forecasts are capped at 10⁴ context scales beyond the
/// observed range, the forecast of the negated input is reflected and averaged in
/// (<see cref="SymmetricAveraging"/>), and series whose context is non-negative are
/// clipped at zero (<see cref="ClipNonNegative"/>). The mirrored input rides in the same
/// forward pass as the original, as further groups, rather than costing a second call.</para>
///
/// <para>Every series not marked known is a target, forecast jointly. Known-future series
/// are conditioned on, not forecast, and never read a target.</para>
/// </summary>
/// <remarks>Inference is not thread safe. The forecaster owns <paramref name="model"/>.</remarks>
public sealed class TimestralForecaster(TimestralModel model, Device device, string name = "")
    : IQuantileForecaster
{
    private const int CloseChannel = 3;    // open, high, low, close, volume, amount
    private const int Channels = BarSeries.Channels;
    private const double QuantileCap = 1e4;

    private readonly TimestralConfig _c = model.Config;

    public TimestralConfig Config => _c;

    public TimestralModel Model => model;

    /// <inheritdoc/>
    public string CheckpointName => name;

    /// <inheritdoc/>
    public IReadOnlyList<double> Quantiles => _c.Quantiles;

    /// <summary>Longest horizon decoded, one block: 1024 steps for the published checkpoints.
    /// The reference continues block by block, feeding medians back; that is not ported.</summary>
    public int MaxHorizon => _c.MaxHorizon;

    /// <summary>Longest context, the trained length: 32768 for the published checkpoints.
    /// The reference silently keeps the most recent steps; a longer context is refused here.</summary>
    public int MaxContext => _c.ContextLength;

    /// <inheritdoc/>
    public bool ReadsBarTimes => false;

    /// <summary>Average with the reflected forecast of the negated input — every series,
    /// covariates included. On by default, as in the reference.</summary>
    public bool SymmetricAveraging { get; set; } = true;

    /// <summary>Clip at zero the forecast of a series whose observed context is all
    /// non-negative. On by default, as in the reference.</summary>
    public bool ClipNonNegative { get; set; } = true;

    /// <summary>Rows — series, summed over entries and doubled under
    /// <see cref="SymmetricAveraging"/> — in one forward pass. Variate masks grow with its
    /// square and time masks with the square of the context, so long contexts want less.</summary>
    public int MaxRowsPerPass { get; set; } = 64;

    public static TimestralForecaster Load(IModelWeights weights, Device device)
        => new(TimestralModel.Load(weights, device), device, weights.Name);

    /// <summary>Load from a snapshot directory holding <c>config.json</c> and
    /// <c>model.safetensors</c>.</summary>
    public static TimestralForecaster Load(string checkpointDir, Device device)
        => Load(new DirectoryWeights(checkpointDir, howToFetch:
            "Fetch the weights with scripts/fetch-timestral-checkpoint.sh, or download config.json and "
            + "model.safetensors from https://huggingface.co/mistralai/Timestral-209M (or another size); "
            + "5M and 28M also ship in Tsfm.Forecasting.Timestral.Weights.*."), device);

    /// <inheritdoc/>
    /// <remarks>Contexts may differ in length: shorter ones are left-padded with unobserved
    /// patches, which are neither keys nor positions.</remarks>
    public void ForecastJointBatch(ReadOnlySpan<JointSeries> batch, int horizon, Span<double> quantiles)
    {
        Entries.CheckHorizon(this, horizon);
        Entries.CheckOutput(this, batch.Length, horizon, quantiles.Length, nameof(quantiles));
        var totals = new int[batch.Length];
        for (var i = 0; i < batch.Length; i++)
        {
            totals[i] = Entries.CheckJoint(this, batch, i, horizon, missing: true);
            if (!_c.CovariateEnabled && batch[i].KnownFuture.Span.Contains(true))
                throw new ArgumentException($"batch[{i}]: {CheckpointName} was not trained with covariates", nameof(batch));
        }

        var shared = Entries.Contexts(batch);
        var (contexts, widths) = (new int[shared.Count], new int[shared.Count]);
        for (var g = 0; g < shared.Count; g++)
            (contexts[g], widths[g]) = (batch[shared[g][0]].ContextBars, batch[shared[g][0]].Variates);

        foreach (var pass in Passes(contexts, widths))
        {
            var layout = new Layout(_c.PatchSize, pass.Max(g => contexts[g]), horizon, pass.Sum(g => widths[g]), Mirrored);
            var (targets, slots) = (new List<int>(), new List<int>());
            foreach (var g in pass)
            {
                var rows = AddJoint(layout, batch[shared[g][0]], totals[shared[g][0]]);
                foreach (var i in shared[g])
                {
                    targets.Add(rows[batch[i].TargetVariate]);
                    slots.Add(i);
                }
            }
            Run(layout, [.. targets], [.. slots], quantiles);
        }
    }

    /// <inheritdoc/>
    public void ForecastBatch(ReadOnlySpan<BarSeries> bars, int horizon, Span<double> returns)
    {
        Entries.CheckHorizon(this, horizon);
        Entries.CheckOutput(this, bars.Length, horizon, returns.Length, nameof(returns));
        var lengths = new int[bars.Length];
        for (var i = 0; i < bars.Length; i++) lengths[i] = Entries.CheckBars(this, bars, i, horizon, missing: true);

        foreach (var pass in Passes(lengths, [.. lengths.Select(_ => Channels)]))
        {
            var layout = new Layout(_c.PatchSize, pass.Max(i => lengths[i]), horizon, pass.Length * Channels, Mirrored);
            var targets = new int[pass.Length];
            for (var j = 0; j < pass.Length; j++) targets[j] = AddBars(layout, bars[pass[j]].Ohlcva.Span);
            Run(layout, targets, pass, returns);
        }

        var block = horizon * _c.NumQuantiles;
        for (var i = 0; i < bars.Length; i++) ToReturns(returns.Slice(i * block, block), bars[i].Ohlcva.Span);
    }

    public void Dispose() => model.Dispose();

    private bool Mirrored => SymmetricAveraging;

    /// <summary>Ordered by context, so that a pass pads to similar widths.</summary>
    private IEnumerable<int[]> Passes(int[] contexts, int[] widths)
        => Entries.Passes(Enumerable.Range(0, contexts.Length).OrderBy(i => contexts[i]),
            i => widths[i] * (Mirrored ? 2 : 1), MaxRowsPerPass);

    /// <summary>Add one context as its own group: targets first, then known-future rows, the
    /// reference's row order. Returns each variate's row.</summary>
    private static int[] AddJoint(Layout layout, in JointSeries entry, int total)
    {
        var group = layout.NextGroup();
        var rows = new int[entry.Variates];
        for (var pass = 0; pass < 2; pass++)
        for (var v = 0; v < rows.Length; v++)
        {
            var known = !entry.KnownFuture.IsEmpty && entry.KnownFuture.Span[v];
            if (known != (pass == 1)) continue;
            var src = entry.Series.Span.Slice(v * total, total);
            rows[v] = layout.AddRow(group, src[..entry.ContextBars],
                known ? src.Slice(entry.ContextBars, layout.Horizon) : default);
        }
        return rows;
    }

    /// <summary>Add one OHLCVA window as a group of six targets; returns the close's row.</summary>
    private static int AddBars(Layout layout, ReadOnlySpan<float> ohlcva)
    {
        var group = layout.NextGroup();
        var bars = ohlcva.Length / Channels;
        Span<float> column = bars <= 1024 ? stackalloc float[bars] : new float[bars];
        var close = -1;
        for (var c = 0; c < Channels; c++)
        {
            for (var t = 0; t < bars; t++) column[t] = ohlcva[t * Channels + c];
            var row = layout.AddRow(group, column, default);
            if (c == CloseChannel) close = row;
        }
        return close;
    }

    private static void ToReturns(Span<double> prices, ReadOnlySpan<float> ohlcva)
    {
        var anchorClose = ohlcva[^(Channels - CloseChannel)];
        for (var i = 0; i < prices.Length; i++) prices[i] = prices[i] / anchorClose - 1.0;
    }

    /// <summary>
    /// One forward pass over every row of the layout — the originals and, under symmetric
    /// averaging, their negations — then the reference's post-processing per target row. Writes
    /// row <c>targetRows[j]</c> at slot <c>slots[j]</c> of <paramref name="destination"/>.
    /// </summary>
    private void Run(Layout layout, int[] targetRows, ReadOnlySpan<int> slots, Span<double> destination)
    {
        using var scope = NewDisposeScope();
        using var _ = no_grad();
        var (p, q, h) = (_c.PatchSize, _c.NumQuantiles, layout.Horizon);
        var hp = layout.HorizonPatches;

        long[] dims = [layout.TotalRows, layout.Width];
        var values = tensor(layout.Values, dims).to(device);
        var observed = tensor(layout.Observed, dims).to(device);
        var groups = tensor(layout.Groups).to(device);
        var roles = tensor(layout.Roles).to(device);

        var raw = model.PredictBlock(values, observed, groups, roles, layout.ContextPatches, hp);

        // Only target rows are post-processed and read, so only their context is needed.
        var picked = targetRows.SelectMany(r => Mirrored ? new long[] { r, r + layout.Rows } : new long[] { r }).ToArray();
        var index = tensor(picked).to(device);
        var context = layout.ContextWidth;
        var ctx = values.index_select(0, index).narrow(1, 0, context);
        var ctxObs = observed.index_select(0, index).narrow(1, 0, context);
        var preds = Refine(raw.index_select(0, index), ctx, ctxObs, hp);
        preds = Cap(preds, ctx, ctxObs);
        if (preds.isnan().any().item<bool>())
            throw new InvalidOperationException("forecast produced NaN; the input is degenerate");

        // (picked, h·p, Q) -> host; the horizon rounds up to whole patches, so trim.
        var host = preds.narrow(1, 0, h).to(ScalarType.Float32).cpu().contiguous().data<float>().ToArray();
        var nonNegative = NonNegative(ctx, ctxObs).cpu().data<bool>().ToArray();
        var stride = h * q;
        for (var j = 0; j < targetRows.Length; j++)
        {
            var dst = destination.Slice(slots[j] * stride, stride);
            var a = (Mirrored ? 2 * j : j) * stride;
            var m = a + stride;
            for (var t = 0; t < h; t++)
            for (var k = 0; k < q; k++)
            {
                // The reference averages in float32: 0.5 * (q + flip(-mirrored)).
                var v = Mirrored ? 0.5f * (host[a + t * q + k] + -host[m + t * q + (q - 1 - k)]) : host[a + t * q + k];
                if (ClipNonNegative && nonNegative[Mirrored ? 2 * j : j]) v = MathF.Max(v, 0f);
                dst[t * q + k] = v;
            }
        }
    }

    /// <summary>Whether each row's observed context exists and is all non-negative.</summary>
    private static Tensor NonNegative(Tensor ctx, Tensor ctxObs)
        => ctxObs.any(-1) & (ctx.ge(0) | ~ctxObs).all(-1);

    /// <summary>
    /// Move a decoded block from the frame of the last context patch into the advancing
    /// refine frame it was trained in: horizon patch <c>j</c> is denormalized with the
    /// statistics of the observed context plus the block's medians for patches <c>0..j-1</c>.
    /// The first patch keeps the anchor frame. Welford states in float64, on the host.
    /// </summary>
    private Tensor Refine(Tensor quantiles, Tensor context, Tensor observed, int horizonPatches)
    {
        if (horizonPatches <= 1) return quantiles;
        using var scope = NewDisposeScope();
        var (p, rows) = (_c.PatchSize, (int)quantiles.shape[0]);
        var (loc, scale) = TimestralPreprocess.CausalPatchStats(context, observed, p, _c.MinimumScale);
        var loc0 = loc.select(1, loc.shape[1] - 1);
        var scale0 = scale.select(1, scale.shape[1] - 1);

        var median = quantiles.select(-1, _c.MedianIndex).to(ScalarType.Float64).cpu().data<double>().ToArray();
        var l0 = loc0.to(ScalarType.Float64).cpu().data<double>().ToArray();
        var s0 = scale0.to(ScalarType.Float64).cpu().data<double>().ToArray();
        var x = context.to(ScalarType.Float64).cpu().data<double>().ToArray();
        var w = observed.cpu().data<bool>().ToArray();

        var width = (int)context.shape[1];
        var locs = new float[rows * horizonPatches];
        var scales = new float[rows * horizonPatches];
        var clip = Math.Sqrt(float.MaxValue) / 1e3;
        for (var r = 0; r < rows; r++)
        {
            // The context's state, one patch at a time.
            double cnt = 0, mean = 0, m2 = 0;
            for (var start = 0; start < width; start += p)
            {
                double c = 0, s = 0;
                for (var t = start; t < start + p; t++) if (w[r * width + t]) { c++; s += x[r * width + t]; }
                var pm = c == 0 ? 0 : s / Math.Max(c, 1.0);
                double pm2 = 0;
                for (var t = start; t < start + p; t++)
                    if (w[r * width + t]) pm2 += (x[r * width + t] - pm) * (x[r * width + t] - pm);
                (cnt, mean, m2) = Combine(cnt, mean, m2, c, pm, pm2);
            }

            var offset = mean;   // medians are clamped relative to the context mean, so a large level survives
            for (var j = 0; j < horizonPatches; j++)
            {
                var sd = Math.Max(Math.Sqrt(Math.Max(m2 / Math.Max(cnt - 1.0, 1.0), 0.0)), _c.MinimumScale);
                locs[r * horizonPatches + j] = j == 0 ? (float)l0[r] : (float)mean;
                scales[r * horizonPatches + j] = j == 0 ? (float)s0[r] : (float)sd;

                double bs = 0;
                var folded = new double[p];
                for (var t = 0; t < p; t++)
                {
                    var sinhMedian = (median[(r * horizonPatches + j) * p + t] - l0[r]) / s0[r];
                    folded[t] = Math.Clamp(sinhMedian * sd + mean - offset, -clip, clip) + offset;
                    bs += folded[t];
                }
                var bm = bs / p;
                double bm2 = 0;
                foreach (var f in folded) bm2 += (f - bm) * (f - bm);
                (cnt, mean, m2) = Combine(cnt, mean, m2, p, bm, bm2);
            }
        }

        var lj = tensor(locs, [rows, horizonPatches]).to(quantiles.device).repeat_interleave(p, 1).unsqueeze(-1);
        var sj = tensor(scales, [rows, horizonPatches]).to(quantiles.device).repeat_interleave(p, 1).unsqueeze(-1);
        var norm = (quantiles - loc0.view(rows, 1, 1)) / scale0.view(rows, 1, 1);
        return TimestralPreprocess.ClampNonFinite(norm * sj + lj).MoveToOuterDisposeScope();
    }

    private static (double, double, double) Combine(double wa, double ma, double m2a, double wb, double mb, double m2b)
    {
        var w = wa + wb;
        if (w == 0) return (0, 0, 0);
        var delta = mb - ma;
        return (w, ma + delta * wb / w, m2a + m2b + delta * delta * wa * wb / w);
    }

    /// <summary>Clamp to <c>[min − k·s, max + k·s]</c> of the observed context, <c>s</c> the
    /// scale of its last patch and <c>k</c> 10⁴.</summary>
    private Tensor Cap(Tensor quantiles, Tensor context, Tensor observed)
    {
        using var scope = NewDisposeScope();
        var hi = nan_to_num(context.masked_fill(~observed, float.NegativeInfinity).amax([-1L], keepdim: true), 0, 0, 0);
        var lo = nan_to_num(context.masked_fill(~observed, float.PositiveInfinity).amin([-1L], keepdim: true), 0, 0, 0);
        var (_, scale) = TimestralPreprocess.CausalPatchStats(context, observed, _c.PatchSize, _c.MinimumScale);
        var band = scale.narrow(1, scale.shape[1] - 1, 1) * QuantileCap;
        return quantiles.clamp((lo - band).unsqueeze(-1), (hi + band).unsqueeze(-1)).MoveToOuterDisposeScope();
    }

    /// <summary>
    /// Packed rows for one pass: every row's context right-aligned on a patch boundary, the
    /// longest rounded up to whole patches and the rest left-padded unobserved. A horizon
    /// region follows only when some row is a known-future covariate, carrying its values.
    /// Under symmetric averaging the negated copy of every row follows the originals, each
    /// copied group its own series.
    /// </summary>
    private sealed class Layout
    {
        public readonly int Rows, TotalRows, ContextPatches, HorizonPatches, Horizon, ContextWidth;
        private readonly int _patch, _capacity;
        private readonly bool _mirrored;
        private readonly List<(long Group, float[] Context, float[]? Future)> _rows = [];
        private long _group;

        public Layout(int patch, int maxContext, int horizon, int rows, bool mirrored)
        {
            (_patch, Horizon, Rows, _capacity, _mirrored) = (patch, horizon, rows, rows, mirrored);
            ContextPatches = (maxContext + patch - 1) / patch;
            HorizonPatches = (horizon + patch - 1) / patch;
            ContextWidth = ContextPatches * patch;
            TotalRows = mirrored ? 2 * rows : rows;
        }

        public long NextGroup() => _group++;

        public int AddRow(long group, ReadOnlySpan<float> context, ReadOnlySpan<float> future)
        {
            _rows.Add((group, context.ToArray(), future.IsEmpty ? null : future.ToArray()));
            return _rows.Count - 1;
        }

        private bool AnyKnown => _rows.Any(r => r.Future is not null);

        /// <summary>Patches the encoder spans: the context, and the horizon too when any row
        /// carries known-future values.</summary>
        public int Width => (ContextPatches + (AnyKnown ? HorizonPatches : 0)) * _patch;

        public float[] Values => Build().Values;
        public bool[] Observed => Build().Observed;
        public long[] Groups => Build().Groups;
        public long[] Roles => Build().Roles;

        private (float[] Values, bool[] Observed, long[] Groups, long[] Roles)? _built;

        private (float[] Values, bool[] Observed, long[] Groups, long[] Roles) Build()
        {
            if (_built is { } b) return b;
            if (_rows.Count != _capacity) throw new InvalidOperationException("layout is incomplete");
            var width = Width;
            var values = new float[TotalRows * width];
            var observed = new bool[TotalRows * width];
            var groups = new long[TotalRows];
            var roles = new long[TotalRows];
            for (var copy = 0; copy < (_mirrored ? 2 : 1); copy++)
            for (var i = 0; i < Rows; i++)
            {
                var (group, context, future) = _rows[i];
                var row = copy * Rows + i;
                var sign = copy == 0 ? 1f : -1f;
                groups[row] = group + copy * _group;
                roles[row] = future is null ? Role.Target : Role.KnownCovariate;
                var o = row * width;
                var pad = ContextWidth - context.Length;
                for (var t = 0; t < context.Length; t++) Write(o + pad + t, context[t] * sign);
                if (future is null) continue;
                for (var t = 0; t < future.Length; t++) Write(o + ContextWidth + t, future[t] * sign);
            }
            _built = (values, observed, groups, roles);
            return _built.Value;

            void Write(int at, float v)
            {
                if (!float.IsFinite(v)) return;    // NaN is missing; the reference reads isfinite
                values[at] = v;
                observed[at] = true;
            }
        }
    }
}
