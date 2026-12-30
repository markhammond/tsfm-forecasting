using static TorchSharp.torch;

namespace Tsfm.Forecasting.T0;

/// <summary>
/// Quantile forecasts from a t0 checkpoint: of the close from OHLCVA bars, or jointly over any
/// series, some of which may be known into the future.
///
/// <para>Series are scaled independently — causally for targets, globally for known-future
/// series — so a price in the thousands beside a {0,1} flag needs no manual scaling. They have
/// no identity or order. A context of any length is left-padded onto the patch grid, and the
/// padding is masked out of attention. NaN is a missing observation.</para>
///
/// <para>Every series not marked known is a forecast target, and targets are forecast
/// jointly — so a channel cannot be handed its own future. Known-future series are
/// conditioned on but not forecast, and by construction cannot read the targets: in
/// variate attention a target reads every series of its entry, but a known-future series
/// reads only known-future series, itself included.</para>
/// </summary>
/// <remarks>Inference is not thread safe. The forecaster owns <paramref name="model"/>.</remarks>
public sealed class T0Forecaster(T0Model model, Device device, string name = "") : IQuantileForecaster
{
    private const int CloseChannel = 3;    // open, high, low, close, volume, amount
    private const int Channels = BarSeries.Channels;

    private readonly T0Config config = model.Config;

    public T0Config Config => config;

    public T0Model Model => model;

    /// <inheritdoc/>
    public string CheckpointName => name;

    /// <inheritdoc/>
    public IReadOnlyList<double> Quantiles => config.Quantiles;

    /// <summary>No limit is set, here or by the reference, which evaluates at 8192.</summary>
    public int MaxContext => int.MaxValue;

    /// <summary>Longest horizon decoded in one pass. The reference continues beyond it by an
    /// autoregressive rollout over quantile paths, which is not ported.</summary>
    public int MaxHorizon => 1024;

    /// <inheritdoc/>
    public bool ReadsBarTimes => false;

    /// <summary>Series, summed over entries, attended in one forward pass. Group attention
    /// grows with the square of the rows in a pass. An entry wider than this still runs,
    /// alone.</summary>
    public int MaxRowsPerPass { get; set; } = 256;

    public static T0Forecaster Load(IModelWeights weights, Device device)
        => new(T0Model.Load(weights, device), device, weights.Name);

    /// <summary>Load from a snapshot directory holding <c>config.json</c> and
    /// <c>model.safetensors</c>.</summary>
    public static T0Forecaster Load(string checkpointDir, Device device)
        => Load(new DirectoryWeights(checkpointDir, howToFetch:
            "t0 weights are not bundled: fetch them with scripts/fetch-t0-checkpoint.sh, or download config.json and "
            + "model.safetensors from https://huggingface.co/theforecastingcompany/t0-alpha (or t0-beta) into that "
            + "directory."), device);

    /// <inheritdoc/>
    /// <remarks>Entries are ordered by context length before being split into passes, so a
    /// short one is not padded out to a long one's width. Results are in the caller's order
    /// regardless.</remarks>
    public void ForecastJointBatch(ReadOnlySpan<JointSeries> batch, int horizon, Span<double> quantiles)
    {
        Entries.CheckHorizon(this, horizon);
        Entries.CheckOutput(this, batch.Length, horizon, quantiles.Length, nameof(quantiles));
        var totals = new int[batch.Length];
        for (var i = 0; i < batch.Length; i++) totals[i] = Entries.CheckJoint(this, batch, i, horizon, missing: true);

        var shared = Entries.Contexts(batch);
        var (contexts, widths) = (new int[shared.Count], new int[shared.Count]);
        for (var g = 0; g < shared.Count; g++)
            (contexts[g], widths[g]) = (batch[shared[g][0]].ContextBars, batch[shared[g][0]].Variates);

        foreach (var pass in Passes(contexts, widths))
        {
            var layout = new Layout(config.PatchSize, pass.Max(g => contexts[g]), horizon, pass.Sum(g => widths[g]));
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
    /// <remarks>Batched as <see cref="ForecastJointBatch"/> is.</remarks>
    public void ForecastBatch(ReadOnlySpan<BarSeries> bars, int horizon, Span<double> returns)
    {
        Entries.CheckHorizon(this, horizon);
        Entries.CheckOutput(this, bars.Length, horizon, returns.Length, nameof(returns));
        var lengths = new int[bars.Length];
        for (var i = 0; i < bars.Length; i++) lengths[i] = Entries.CheckBars(this, bars, i, horizon, missing: true);

        foreach (var pass in Passes(lengths, [.. lengths.Select(_ => Channels)]))
        {
            var layout = new Layout(config.PatchSize, pass.Max(i => lengths[i]), horizon, pass.Length * Channels);
            var targets = new int[pass.Length];
            for (var j = 0; j < pass.Length; j++) targets[j] = AddBars(layout, bars[pass[j]].Ohlcva.Span);
            Run(layout, targets, pass, returns);
        }

        var block = horizon * config.NumQuantiles;
        for (var i = 0; i < bars.Length; i++) ToReturns(returns.Slice(i * block, block), bars[i].Ohlcva.Span);
    }

    public void Dispose() => model.Dispose();

    private IEnumerable<int[]> Passes(int[] contexts, int[] rows)
        => Entries.Passes(Enumerable.Range(0, contexts.Length).OrderBy(i => contexts[i]), i => rows[i], MaxRowsPerPass);

    /// <summary>Add one context as its own group: targets first, then known-future rows,
    /// the reference's row order — attention is indifferent to it, but summation order is
    /// not, and parity is checked bit-close. Returns each variate's row.</summary>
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

    /// <summary>One forward pass. Writes target row <c>j</c>'s first <c>horizon</c> steps,
    /// in data units, to <paramref name="destination"/> at slot <c>slots[j]</c>.</summary>
    private void Run(Layout layout, int[] targetRows, ReadOnlySpan<int> slots, Span<double> destination)
    {
        using var scope = NewDisposeScope();
        using var _ = no_grad();

        long[] dims = [layout.Rows, layout.Width];
        var values = tensor(layout.Values, dims).to(device);
        var mask = tensor(layout.Mask, dims).to(device);
        var groups = tensor(layout.Groups, dims).to(device);
        var types = tensor(layout.Types, dims).to(device);

        var (scaled, loc, scale) = T0Preprocess.ScaleInput(values, mask, groups, types, config);
        var quantiles = model.Backbone(scaled, mask, groups, types);
        var data = T0Preprocess.Rescale(quantiles, loc, scale, config.PatchSize, config.ScalerUseArcsinh);

        // The output at patch i forecasts patch i + 1, so the horizon starts at the last
        // context patch.
        var (p, q, h) = (config.PatchSize, config.NumQuantiles, layout.Horizon);
        var forecast = data.index_select(0, tensor(targetRows.Select(r => (long)r).ToArray()).to(device))
            .narrow(1, layout.ContextPatches - 1, layout.ForecastPatches)
            .reshape(targetRows.Length, layout.ForecastPatches * p, q)
            .narrow(1, 0, h);
        forecast = nan_to_num(forecast, 0.0, 0.0, 0.0);   // the reference zeroes non-finite output
        var host = forecast.cpu().contiguous().data<float>();

        var block = h * q;
        for (var j = 0; j < targetRows.Length; j++)
        {
            var dst = destination.Slice(slots[j] * block, block);
            for (var i = 0; i < block; i++) dst[i] = host[j * block + i];
        }
    }

    /// <summary>
    /// The per-step input the model reads, for one or many groups. Every row is right-aligned
    /// on the forecast start, which sits on a patch boundary: its context is left-padded to
    /// the longest in the pass, rounded up to whole patches, and the horizon rounded up after
    /// it. So a row's patch grid is the same alone or batched. Over the horizon a target is
    /// withheld and a known-future row carries its values; padding is inert (value 0, group
    /// and role -1).
    /// </summary>
    private sealed class Layout
    {
        public readonly int Rows, Width, ContextWidth, Horizon, ContextPatches, ForecastPatches;
        public readonly float[] Values;
        public readonly long[] Mask, Groups, Types;
        private int _row;
        private long _group;

        public Layout(int patch, int maxContext, int horizon, int rows)
        {
            (Rows, Horizon) = (rows, horizon);
            ContextPatches = (maxContext + patch - 1) / patch;
            ForecastPatches = (horizon + patch - 1) / patch;
            ContextWidth = ContextPatches * patch;
            Width = ContextWidth + ForecastPatches * patch;
            Values = new float[rows * Width];
            Mask = new long[rows * Width];
            Groups = new long[rows * Width];
            Types = new long[rows * Width];
        }

        public long NextGroup() => _group++;

        /// <param name="group">Rows sharing a group attend to one another.</param>
        /// <param name="context">Observed steps.</param>
        /// <param name="future">Known future values, or empty for a target.</param>
        /// <returns>The row written.</returns>
        public int AddRow(long group, ReadOnlySpan<float> context, ReadOnlySpan<float> future)
        {
            var row = _row++;
            var isFuture = !future.IsEmpty;
            var pad = ContextWidth - context.Length;
            var o = row * Width;
            for (var i = 0; i < Width; i++)
            {
                if (i < pad)
                {
                    (Mask[o + i], Groups[o + i], Types[o + i]) = (MaskType.Pad, -1, -1);
                    continue;
                }
                Groups[o + i] = group;
                Types[o + i] = isFuture ? VariateType.Future : VariateType.Target;

                var t = i - pad;
                var f = t - context.Length;
                if (f < 0) Write(o + i, context[t]);
                else if (!isFuture) Mask[o + i] = MaskType.Withheld;
                else if (f < Horizon) Write(o + i, future[f]);
                else Mask[o + i] = MaskType.Pad;     // the horizon's last patch, beyond what was asked
            }
            return row;
        }

        private void Write(int at, float value)
        {
            if (float.IsNaN(value)) { Mask[at] = MaskType.Missing; return; }
            Values[at] = value;
        }
    }
}
