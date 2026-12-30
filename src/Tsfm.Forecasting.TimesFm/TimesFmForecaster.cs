using static TorchSharp.torch;

namespace Tsfm.Forecasting.TimesFm;

/// <summary>
/// Quantile forecasts from TimesFM 3.0: of the close from OHLCVA bars, or jointly over any
/// series, some of which may be known into the future.
///
/// <para>Variates are attended jointly, so related series inform one another, and normalised
/// independently, so a price in the thousands beside a flag in {0,1} needs no scaling. They have
/// no identity or order. A context of any length is left-padded onto the patch grid and the
/// padding masked, as in the reference.</para>
///
/// <para>Every variate not marked known is a target, all six channels of a bar included. That is
/// not cosmetic: preprocessing withholds the future only of targets, so a channel left
/// non-target would be handed its own.</para>
/// </summary>
/// <remarks>Inference is not thread safe. The forecaster owns <paramref name="model"/>.</remarks>
public sealed class TimesFmForecaster(TimesFmModel model, Device device, string name = "") : IQuantileForecaster
{
    private const int CloseChannel = 3;    // open, high, low, close, volume, amount
    private const int Channels = BarSeries.Channels;

    private readonly TimesFmConfig _c = model.Config;

    public TimesFmConfig Config => _c;

    /// <inheritdoc/>
    public string CheckpointName => name;

    /// <inheritdoc/>
    public IReadOnlyList<double> Quantiles => _c.Quantiles;

    /// <summary>Longest context, 15,360 steps. The reference keeps the most recent of a longer
    /// one without saying so; it is refused here.</summary>
    public int MaxContext => 15360;

    /// <summary>Longest horizon: the steps read off the last context patch, 64 for TimesFM 3.0.
    /// The reference goes further by stitching on later patches, which is not ported.</summary>
    public int MaxHorizon => _c.OutputPatchLen;

    /// <inheritdoc/>
    public bool ReadsBarTimes => false;

    /// <summary>Variates, summed over entries, in one forward pass. Only entries with equal
    /// variates and patches share one.</summary>
    public int MaxRowsPerPass { get; set; } = 384;

    /// <summary>Most series this checkpoint attends over jointly, as it declares. Read
    /// from the checkpoint rather than assumed: it sits in the same config as the layer
    /// and head counts, and another checkpoint may state a different figure.</summary>
    public int MaxVariates => _c.MaxVariates;

    /// <summary>
    /// Whether a joint forecast takes the straight line out of a series that mostly follows one,
    /// out of its known future too, and puts it back on the forecast. On if the checkpoint says
    /// so, as TimesFM 3.0 does.
    /// </summary>
    /// <remarks>It helps a series that keeps to its line. A price does not, so bars are never
    /// detrended, and a joint forecast of a price is better without.</remarks>
    public bool LinearDetrending { get; set; } = model.Config.UseLinearDetrending;

    public static TimesFmForecaster Load(IModelWeights weights, Device device)
        => new(TimesFmModel.Load(weights, device), device, weights.Name);

    /// <summary>Load from a snapshot directory holding <c>config.json</c> and
    /// <c>model.safetensors</c>.</summary>
    public static TimesFmForecaster Load(string checkpointDir, Device device)
        => Load(new DirectoryWeights(checkpointDir, howToFetch:
            "TimesFM weights cannot be bundled: fetch them with scripts/fetch-timesfm-checkpoint.sh, after "
            + "reading their non-commercial licence."), device);

    /// <inheritdoc/>
    public void ForecastBatch(ReadOnlySpan<BarSeries> bars, int horizon, Span<double> returns)
    {
        Entries.CheckHorizon(this, horizon);
        Entries.CheckOutput(this, bars.Length, horizon, returns.Length, nameof(returns));
        var lengths = new int[bars.Length];
        for (var i = 0; i < bars.Length; i++) lengths[i] = Entries.CheckBars(this, bars, i, horizon, missing: false);

        foreach (var pass in Passes(lengths, n => Patches(n), _ => Channels))
        {
            var input = new Input(pass.Length, Channels, Patches(lengths[pass[0]]), 0, _c.InputPatchLen);
            var anchors = new float[pass.Length];
            for (var j = 0; j < pass.Length; j++)
            {
                var ohlcva = bars[pass[j]].Ohlcva.Span;
                for (var c = 0; c < Channels; c++)
                {
                    var column = input.Context(j * Channels + c, lengths[pass[j]]);
                    for (var t = 0; t < column.Length; t++) column[t] = ohlcva[t * Channels + c];
                }
                anchors[j] = ohlcva[^(Channels - CloseChannel)];
            }
            Run(input, [.. pass.Select((_, j) => j * Channels + CloseChannel)], horizon, pass, returns, anchors);
        }
    }

    /// <inheritdoc/>
    /// <remarks>At most <see cref="MaxVariates"/> variates an entry.</remarks>
    public void ForecastJointBatch(ReadOnlySpan<JointSeries> batch, int horizon, Span<double> quantiles)
    {
        Entries.CheckHorizon(this, horizon);
        Entries.CheckOutput(this, batch.Length, horizon, quantiles.Length, nameof(quantiles));
        var totals = new int[batch.Length];
        for (var i = 0; i < batch.Length; i++)
        {
            totals[i] = Entries.CheckJoint(this, batch, i, horizon, missing: false);
            if (batch[i].Variates > MaxVariates)
                throw new ArgumentOutOfRangeException(nameof(batch),
                    $"batch[{i}]: at most {MaxVariates} variates; got {batch[i].Variates}");
        }

        var contexts = Entries.Contexts(batch);
        var shapes = new (int Variates, int Context, int Future)[contexts.Count];
        for (var g = 0; g < shapes.Length; g++)
        {
            var e = batch[contexts[g][0]];
            shapes[g] = (e.Variates, Patches(e.ContextBars), Patches(totals[contexts[g][0]] - e.ContextBars));
        }

        foreach (var pass in Passes(shapes, s => s, s => s.Variates))
        {
            var (variates, context, future) = shapes[pass[0]];
            var input = new Input(pass.Length, variates, context, future, _c.InputPatchLen);
            var (targets, slots) = (new List<int>(), new List<int>());
            for (var j = 0; j < pass.Length; j++)
            {
                var entries = contexts[pass[j]];
                var (e, total) = (batch[entries[0]], totals[entries[0]]);
                for (var v = 0; v < variates; v++)
                {
                    var row = j * variates + v;
                    var series = e.Series.Span.Slice(v * total, total);
                    var past = input.Context(row, e.ContextBars);
                    Span<float> known = !e.KnownFuture.IsEmpty && e.KnownFuture.Span[v] ? input.Future(row, horizon) : [];
                    series[..past.Length].CopyTo(past);
                    series.Slice(past.Length, known.Length).CopyTo(known);
                    if (LinearDetrending) input.Detrend(row, past, known, _c.LinearDetrendingThreshold);
                }
                foreach (var i in entries)
                {
                    targets.Add(j * variates + batch[i].TargetVariate);
                    slots.Add(i);
                }
            }
            Run(input, [.. targets], horizon, [.. slots], quantiles, null);
        }
    }

    public void Dispose() => model.Dispose();

    private int Patches(int steps) => (steps + _c.InputPatchLen - 1) / _c.InputPatchLen;

    /// <summary>Indices grouped by shape, since a pass can hold only one, then cut at
    /// <see cref="MaxRowsPerPass"/>.</summary>
    private IEnumerable<int[]> Passes<T, TShape>(T[] items, Func<T, TShape> shape, Func<T, int> rows)
        => Enumerable.Range(0, items.Length)
            .GroupBy(i => shape(items[i]))
            .SelectMany(g => Entries.Passes(g, i => rows(items[i]), MaxRowsPerPass));

    /// <summary>
    /// One pass. Reads row <c>targets[j]</c> at the last context patch, undoes its
    /// normalisation, puts its line back and writes it to slot <c>slots[j]</c> of
    /// <paramref name="destination"/>, as returns on <paramref name="anchorClose"/> when given.
    /// </summary>
    private void Run(Input input, int[] targets, int horizon, ReadOnlySpan<int> slots, Span<double> destination,
        float[]? anchorClose)
    {
        using var scope = NewDisposeScope();
        using var _ = no_grad();
        var (rows, patches, q) = (input.Rows, input.Patches, _c.NumQuantiles);

        var values = tensor(input.Values, input.Shape).to(device);
        var masks = tensor(input.Masks, input.Shape).to(device);
        var logits = model.forward(values, masks, tensor(input.IsTarget, input.Shape.AsSpan(0, 3)).to(device))
            .view(rows, patches, _c.OutputPatchLen * q);
        var (_, mu, sigma) = TimesFmPreprocess.RunningStats(
            nan_to_num(values, 0.0).clamp(-_c.ValueClip, _c.ValueClip), masks);

        var (index, anchor) = (tensor(targets.Select(t => (long)t).ToArray()).to(device), input.ContextPatches - 1);
        var head = logits.select(1, anchor).index_select(0, index).to(ScalarType.Float32).cpu().contiguous().data<float>();
        var m = mu.reshape(rows, patches).select(1, anchor).index_select(0, index).cpu().data<float>();
        var sd = sigma.reshape(rows, patches).select(1, anchor).index_select(0, index).cpu().data<float>();

        var block = horizon * q;
        for (var j = 0; j < targets.Length; j++)
        {
            var dst = destination.Slice(slots[j] * block, block);
            var line = input.Lines[targets[j]];
            for (var i = 0; i < block; i++)
            {
                var value = head[(long)j * _c.OutputPatchLen * q + i] * sd[j] + m[j] + (float)line.At(i / q + 1);
                dst[i] = anchorClose is null ? value : value / anchorClose[j] - 1.0;
            }
        }
    }

    /// <summary>A straight line through a context, by steps after its last.</summary>
    private readonly record struct Line(double Level, double Slope)
    {
        public double At(int step) => Level + Slope * step;
    }

    /// <summary>
    /// The input of one pass on the patch grid. Contexts end at the forecast start, which sits
    /// on a patch boundary, so a short first patch is padded on its left. Whatever is not
    /// written stays masked, and a series whose future is written is not a target.
    /// </summary>
    private sealed class Input
    {
        public readonly int Rows, Patches, ContextPatches;
        public readonly long[] Shape;
        public readonly float[] Values;
        public readonly bool[] Masks, IsTarget;

        /// <summary>What <see cref="Detrend"/> took out of each row; zero where nothing.</summary>
        public readonly Line[] Lines;
        private readonly int _patch;

        public Input(int entries, int variates, int contextPatches, int futurePatches, int patch)
        {
            (Rows, Patches, ContextPatches, _patch) = (entries * variates, contextPatches + futurePatches, contextPatches, patch);
            Shape = [entries, variates, Patches, patch];
            Values = new float[Rows * Patches * patch];
            Masks = new bool[Values.Length];
            IsTarget = new bool[Rows * Patches];
            Lines = new Line[Rows];
            Masks.AsSpan().Fill(true);
            IsTarget.AsSpan().Fill(true);
        }

        /// <summary>The last <paramref name="steps"/> steps of a row's context, to be filled.</summary>
        public Span<float> Context(int row, int steps) => Open((row * Patches + ContextPatches) * _patch - steps, steps);

        /// <summary>The first <paramref name="steps"/> after it, for a series known into the
        /// future.</summary>
        public Span<float> Future(int row, int steps)
        {
            IsTarget.AsSpan(row * Patches, Patches).Clear();
            return Open((row * Patches + ContextPatches) * _patch, steps);
        }

        /// <summary>Takes the least-squares line of a row's context out of it, and out of its known
        /// future, if less than <paramref name="threshold"/> of the standard deviation is
        /// left.</summary>
        /// <remarks>The spread is taken about the mean. The reference takes it from the mean of the
        /// squares, in float32, and misjudges a series that moves little beside its level.</remarks>
        public void Detrend(int row, Span<float> context, Span<float> known, double threshold)
        {
            double n = context.Length, middle = (n - 1) / 2, mean = 0, tt = 0, ty = 0, yy = 0;
            foreach (var value in context) mean += value / n;
            for (var i = 0; i < context.Length; i++)
            {
                var (t, y) = (i - middle, context[i] - mean);
                (tt, ty, yy) = (tt + t * t, ty + t * y, yy + y * y);
            }
            var slope = ty / tt;      // NaN for a single step, which the test below then leaves alone
            if (!(yy - slope * ty < threshold * threshold * yy)) return;

            var line = Lines[row] = new Line(mean + slope * middle, slope);
            for (var i = 0; i < context.Length; i++) context[i] = (float)(context[i] - line.At(i + 1 - context.Length));
            for (var i = 0; i < known.Length; i++) known[i] = (float)(known[i] - line.At(i + 1));
        }

        private Span<float> Open(int at, int steps)
        {
            Masks.AsSpan(at, steps).Clear();
            return Values.AsSpan(at, steps);
        }
    }
}
