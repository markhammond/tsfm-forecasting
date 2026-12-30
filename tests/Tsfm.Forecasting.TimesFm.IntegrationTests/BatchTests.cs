using Xunit;

using static TorchSharp.torch;

namespace Tsfm.Forecasting.TimesFm.IntegrationTests;

/// <summary>
/// Batched calls against the single calls they batch. Run on a small random-init model,
/// so they need no checkpoint and bite in CI: what is under test is the stacking of
/// entries on the batch axis, not the weights.
///
/// <para>Agreement is to float32 rounding, not bit for bit. Whether a matmul over more
/// rows reproduces one over fewer is up to the BLAS: libtorch's CPU kernels on Linux
/// happen to, Accelerate on macOS does not, and the last bit of a logit then differs. A
/// stacking bug — a transposed entry, a misplaced target — is orders of magnitude larger.</para>
/// </summary>
public class BatchTests
{
    /// <summary>A few float32 ulps of the value, or of 1 for values near zero.</summary>
    private static void Close(double expected, double actual)
        => Assert.True(Math.Abs(expected - actual) <= 1e-5 * Math.Max(1.0, Math.Abs(expected)),
            $"expected {expected:R}, got {actual:R}");

    private static readonly TimesFmConfig Tiny = new(
        InputPatchLen: 8, OutputPatchLen: 16, Quantiles: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        NumLayers: 2, ModelDims: 32, NumHeads: 4, UseVariateAttention: true, MaxVariates: 8, ValueClip: 1000,
        UseLinearDetrending: true, LinearDetrendingThreshold: 0.5);

    private static TimesFmForecaster Forecaster(int maxRowsPerPass)
    {
        manual_seed(11);
        var model = new TimesFmModel(Tiny);
        model.eval();
        return new TimesFmForecaster(model, new Device("cpu")) { MaxRowsPerPass = maxRowsPerPass };
    }

    /// <summary>Series about lines of their own, for a batch to keep apart.</summary>
    private static JointSeries Entry(int variates, int total, int context, bool[] known, int target, int seed)
    {
        var r = new Random(seed);
        var s = new float[variates * total];
        for (var i = 0; i < s.Length; i++) s[i] = 20f * (i / total + 1) + (seed + i / total) * (i % total) + (float)r.NextDouble();
        return new JointSeries(s, variates, context, known, target);
    }

    [Theory]
    [InlineData(384)]
    [InlineData(6)]     // two of the wider entries
    [InlineData(1)]     // every entry wider than the budget, so alone
    public void JointBatchMatchesSingles(int maxRowsPerPass)
    {
        // Two shapes, interleaved; one pass per shape, or several when capped.
        JointSeries[] batch =
        [
            Entry(3, 32, 16, [false, false, true], 0, 1),
            Entry(2, 24, 8, [], 1, 2),
            Entry(3, 32, 16, [false, true, true], 0, 3),
            Entry(3, 32, 16, [], 2, 4),
            Entry(2, 24, 8, [false, true], 0, 5),
        ];
        const int horizon = 6;
        var f = Forecaster(maxRowsPerPass);
        var q = Tiny.Quantiles.Length;
        var batched = new double[f.BatchOutputLength(batch.Length, horizon)];
        f.ForecastJointBatch(batch, horizon, batched);

        for (var i = 0; i < batch.Length; i++)
        {
            var e = batch[i];
            var single = f.ForecastJoint(e.Series.Span, e.Variates, e.ContextBars, horizon, e.KnownFuture.Span, e.TargetVariate);
            for (var h = 0; h < horizon; h++)
            for (var k = 0; k < q; k++)
                Close(single[h, k], batched[(i * horizon + h) * q + k]);
        }
    }

    [Fact]
    public void OhlcvaBatchMatchesSingles()
    {
        var bars = new float[32 * 6];
        for (var i = 0; i < bars.Length; i++) bars[i] = 100f + MathF.Sin(i / 7f);
        BarSeries[] windows = [new(bars.AsMemory(0, 16 * 6)), new(bars.AsMemory(16 * 6)), new(bars), new(bars.AsMemory(8 * 6, 13 * 6))];
        const int horizon = 5;

        var f = Forecaster(384);
        var q = Tiny.Quantiles.Length;
        var batched = new double[f.BatchOutputLength(windows.Length, horizon)];
        f.ForecastBatch(windows, horizon, batched);
        for (var i = 0; i < windows.Length; i++)
        {
            var single = f.Forecast(windows[i], horizon);
            for (var h = 0; h < horizon; h++)
            for (var k = 0; k < q; k++)
                Close(single[h, k], batched[(i * horizon + h) * q + k]);
        }
    }

    /// <summary>A context that does not fill whole patches is padded on its left and the padding
    /// masked, so what the pad holds must not reach the forecast: a scale of its own would.</summary>
    [Fact]
    public void AShortFirstPatchIsPaddedOutOfSight()
    {
        var f = Forecaster(384);
        float[] near = [.. Enumerable.Range(0, 21).Select(t => MathF.Sin(t / 3f))];
        float[] far = [.. near.Select(v => 500f + v)];
        var (a, b) = (f.ForecastJoint(near, 1, near.Length, 6), f.ForecastJoint(far, 1, far.Length, 6));

        // Normalisation takes the level out. Zeros read as data beside 500 would dwarf the
        // series' own spread and leave the two forecasts nothing alike.
        for (var h = 0; h < 6; h++)
        for (var k = 0; k < Tiny.Quantiles.Length; k++)
            Assert.True(Math.Abs(a[h, k] - (b[h, k] - 500)) < 0.02, $"[{h},{k}]: {a[h, k]:F4} against {b[h, k] - 500:F4}");
    }
}
