using Tsfm.Forecasting.Kronos.Weights;

using Xunit;

using static TorchSharp.torch;

namespace Tsfm.Forecasting.Kronos.IntegrationTests;

/// <summary>
/// The key-value cache on and off with trained weights. Both draw the
/// same uniforms, so sampled paths agree one by one and not merely on average — all but a stray
/// one, as rounding flips about one token in 20,000. The arithmetic itself is covered, step by
/// step and without weights, in the unit tests.
/// </summary>
public class KeyValueCacheTests : IDisposable
{
    private const int Context = 96, Horizon = 12, Rollouts = 6, Rows = 3;

    private readonly KronosForecaster _forecaster =
        KronosForecaster.Load(KronosMini.Instance, new Device("cpu"));

    public void Dispose() => _forecaster.Dispose();

    [Theory]
    [InlineData(0f, 1f, 0)]
    [InlineData(1f, 1f, 2)]       // of 18 paths, 432 tokens; a fault would part most of them
    [InlineData(1f, 0.9f, 2)]
    public void PathsAgreeOneByOne(float temperature, float topP, int allowed)
    {
        const int bars = Context + Rows - 1;
        var ohlcva = new float[bars * BarSeries.Channels];
        var times = new long[bars];
        var random = new Random(5);
        var close = 60_000f;
        for (var i = 0; i < bars; i++)
        {
            var open = close;
            close *= 1f + 0.004f * (float)(random.NextDouble() - 0.5);
            var o = i * BarSeries.Channels;
            ohlcva[o + 0] = open;
            ohlcva[o + 1] = MathF.Max(open, close) * 1.001f;
            ohlcva[o + 2] = MathF.Min(open, close) * 0.999f;
            ohlcva[o + 3] = close;
            ohlcva[o + 4] = 100f + 50f * (float)random.NextDouble();
            ohlcva[o + 5] = ohlcva[o + 4] * (open + close) / 2f;
            times[i] = 1_772_000_000_000 + i * 300_000L;
        }

        (_forecaster.Rollouts, _forecaster.Temperature, _forecaster.TopP, _forecaster.MaxRowsPerPass) = (Rollouts, temperature, topP, 2);
        BarSeries[] windows = [.. Enumerable.Range(0, Rows).Select(w => new BarSeries(
            ohlcva.AsMemory(w * BarSeries.Channels, Context * BarSeries.Channels), times.AsMemory(w, Context)))];
        float[] Paths(bool cached)
        {
            _forecaster.KeyValueCache = cached;
            var paths = new float[Rows * Rollouts * Horizon * BarSeries.Channels];
            _forecaster.SamplePaths(windows, Horizon, paths);
            return paths;
        }

        var (with, without) = (Paths(true), Paths(false));
        var parted = new HashSet<int>();
        for (var i = 0; i < with.Length; i++)
            if (Math.Abs(with[i] - without[i]) > 1e-5 * Math.Max(1.0, Math.Abs(without[i])))
                parted.Add(i / (Horizon * BarSeries.Channels));
        Assert.True(parted.Count <= allowed, $"{parted.Count} of {Rows * Rollouts} paths differ");
    }
}
