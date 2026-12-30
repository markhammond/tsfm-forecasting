using Tsfm.Forecasting.Kronos.Weights;

using Xunit;

using static TorchSharp.torch;

namespace Tsfm.Forecasting.Kronos.IntegrationTests;

/// <summary>
/// <see cref="KronosForecaster.KeyValueCache"/> on and off with trained weights. Both draw the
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
    [InlineData(true, 1f, 0)]
    [InlineData(false, 1f, 2)]       // of 18 paths, 432 tokens; a fault would part most of them
    [InlineData(false, 0.9f, 2)]
    public void PathsAgreeOneByOne(bool greedy, float topP, int allowed)
    {
        const int bars = Context + Rows - 1;
        var ohlcva = new float[bars * KronosForecaster.Channels];
        var times = new long[bars];
        var random = new Random(5);
        var close = 60_000f;
        for (var i = 0; i < bars; i++)
        {
            var open = close;
            close *= 1f + 0.004f * (float)(random.NextDouble() - 0.5);
            var o = i * KronosForecaster.Channels;
            ohlcva[o + 0] = open;
            ohlcva[o + 1] = MathF.Max(open, close) * 1.001f;
            ohlcva[o + 2] = MathF.Min(open, close) * 0.999f;
            ohlcva[o + 3] = close;
            ohlcva[o + 4] = 100f + 50f * (float)random.NextDouble();
            ohlcva[o + 5] = ohlcva[o + 4] * (open + close) / 2f;
            times[i] = 1_772_000_000_000 + i * 300_000L;
        }

        // The aggregator sees every rollout of every channel and step, in one fixed order.
        List<float> Samples(bool cached)
        {
            _forecaster.KeyValueCache = cached;
            var samples = new List<float>();
            Assert.True(_forecaster.InferPath(ohlcva, times, new float[Rows], new int[Rows], default,
                new float[KronosForecaster.PathLength(bars, Context, Horizon)],
                Context, Horizon, Rollouts, greedy, 1f, topP,
                s => { foreach (var v in s) samples.Add(v); return s[0]; }, batch: 2));
            return samples;
        }

        var (with, without) = (Samples(true), Samples(false));
        Assert.Equal(Rows * Horizon * KronosForecaster.Channels * Rollouts, with.Count);
        var parted = new HashSet<(int row, int rollout)>();
        for (var i = 0; i < with.Count; i++)
            if (Math.Abs(with[i] - without[i]) > 1e-5 * Math.Max(1.0, Math.Abs(without[i])))
                parted.Add((i / (Horizon * KronosForecaster.Channels * Rollouts), i % Rollouts));
        Assert.True(parted.Count <= allowed, $"{parted.Count} of {Rows * Rollouts} paths differ");
    }
}
