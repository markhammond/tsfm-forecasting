using Tsfm.Forecasting.Kronos.Weights;

using Xunit;

using static TorchSharp.torch;

namespace Tsfm.Forecasting.Kronos.IntegrationTests;

/// <summary>
/// Batched calls against each series alone. Sampling is seeded by each series, so a sampled
/// batch draws exactly the uniforms its entries do on their own, and reproduces them to float32
/// rounding — not merely in distribution.
/// </summary>
public class BatchTests : IDisposable
{
    /// <summary>Equal to float32 rounding: a few ulps of the value, or of 1 near zero.
    /// Not bit for bit — a matmul over more rows need not reproduce one over fewer, and
    /// runners differ in which BLAS kernels they take. Nor rounded to fixed decimals, which
    /// fails whenever two equal-to-rounding values straddle a rounding boundary.</summary>
    private static void Close(double expected, double actual, double rel = 1e-5)
        => Assert.True(Math.Abs(expected - actual) <= rel * Math.Max(1.0, Math.Abs(expected)),
            $"expected {expected:R}, got {actual:R}");

    private const int Horizon = 3, Rollouts = 5, Block = Rollouts * Horizon * 6;

    private readonly KronosForecaster _forecaster = KronosForecaster.Load(KronosMini.Instance, new Device("cpu"));

    public BatchTests() => (_forecaster.Rollouts, _forecaster.TopP, _forecaster.MaxRowsPerPass) = (Rollouts, 0.9f, 2);

    public void Dispose() => _forecaster.Dispose();

    private float[] Paths(params BarSeries[] bars)
    {
        var paths = new float[bars.Length * Block];
        _forecaster.SamplePaths(bars, Horizon, paths);
        return paths;
    }

    [Fact]
    public void EachEntryEqualsItsSeriesAlone()
    {
        // Instruments of different lengths and levels, on different bar grids.
        BarSeries[] bars = [Synthetic(70, 100f, 0), Synthetic(64, 2500f, 7), Synthetic(90, 0.8f, 3), Synthetic(70, 9f, 5)];
        var paths = Paths(bars);
        var returns = new double[_forecaster.BatchOutputLength(bars.Length, Horizon)];
        _forecaster.ForecastBatch(bars, Horizon, returns);

        for (var i = 0; i < bars.Length; i++)
        {
            // Same draws, same tokens: what differs between pass shapes is matmul rounding.
            var alone = Paths(bars[i]);
            for (var j = 0; j < Block; j++) Close(alone[j], paths[i * Block + j]);

            var single = _forecaster.Forecast(bars[i], Horizon);
            for (var h = 0; h < Horizon; h++)
            for (var q = 0; q < 9; q++) Close(single[h, q], returns[(i * Horizon + h) * 9 + q]);
        }
    }

    /// <summary>One instrument and the same at twice the price. The model reads a normalised
    /// window, so with the same draws the second is the first doubled, and only then.</summary>
    [Fact]
    public void SeedPolicyDecidesWhetherSeriesShareDraws()
    {
        var (a, b) = (Synthetic(70, 100f, 0), Synthetic(70, 200f, 0));
        bool Shared(SamplingSeed seed)
        {
            _forecaster.Seed = seed;
            var paths = Paths(a, b);
            var close = Enumerable.Range(0, Rollouts * Horizon).Select(i => i * 6 + 3).ToArray();
            var same = close.All(i => Math.Abs(paths[Block + i] / paths[i] - 2f) < 1e-4);

            // Batch invariance holds under the policy: B alone reproduces its entry.
            var alone = Paths(b);
            foreach (var i in close) Close(alone[i], paths[Block + i]);
            return same;
        }

        Assert.True(Shared(SamplingSeeds.AnchorTime));
        Assert.False(Shared(SamplingSeeds.PerSeries));
        Assert.True(Shared(SamplingSeeds.Salted(SamplingSeeds.AnchorTime, 1)));
    }

    private static BarSeries Synthetic(int bars, float level, int offsetBars)
    {
        var ohlcva = new float[bars * 6];
        var times = new long[bars];
        var t0 = new DateTimeOffset(2026, 3, 2, 0, 0, 0, TimeSpan.Zero).ToUnixTimeMilliseconds();
        for (var i = 0; i < bars; i++)
        {
            var mid = level * (1f + 0.01f * MathF.Sin((i + offsetBars) / 9f));
            ohlcva[i * 6 + 0] = mid * 0.999f;
            ohlcva[i * 6 + 1] = mid * 1.002f;
            ohlcva[i * 6 + 2] = mid * 0.997f;
            ohlcva[i * 6 + 3] = mid * 1.001f;
            ohlcva[i * 6 + 4] = 50f + i % 5;
            ohlcva[i * 6 + 5] = ohlcva[i * 6 + 4] * mid;
            times[i] = t0 + (i + offsetBars) * 300_000L;
        }
        return new BarSeries(ohlcva, times);
    }
}
