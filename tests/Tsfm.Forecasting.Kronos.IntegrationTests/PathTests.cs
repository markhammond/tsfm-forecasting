using Tsfm.Forecasting.Kronos.Weights;

using Xunit;
using Xunit.Abstractions;

using static TorchSharp.torch;

namespace Tsfm.Forecasting.Kronos.IntegrationTests;

/// <summary>
/// Exercises <see cref="KronosForecaster.SamplePaths"/> against real weights. Kronos-mini
/// is used throughout: the path contract does not vary by checkpoint, and Mini costs a
/// fraction of Small to fetch.
/// </summary>
public class PathTests(ITestOutputHelper output) : IDisposable
{
    private const int Bars = 420, Context = 384, Horizon = 8, Rollouts = 16;

    private readonly KronosForecaster _forecaster =
        KronosForecaster.Load(KronosMini.Instance, new Device("cpu"));

    public void Dispose() => _forecaster.Dispose();

    /// <summary>Kronos-mini attends over 2048 bars; asking for more must be refused rather
    /// than silently truncated, which is what upstream does.</summary>
    [Fact]
    public void ContextBeyondTheCheckpointLimitIsRefused()
    {
        Assert.Equal(2048, _forecaster.MaxContext);

        var ex = Assert.Throws<ArgumentOutOfRangeException>(
            () => _forecaster.Forecast(Windows(_forecaster.MaxContext + 1)[0], Horizon));
        Assert.Contains(_forecaster.MaxContext.ToString(), ex.Message);
    }

    [Fact]
    public void WrongSizedOutputThrowsWithTheExpectedCount()
    {
        _forecaster.Rollouts = Rollouts;
        var windows = Windows();
        var ex = Assert.Throws<ArgumentException>(() => _forecaster.SamplePaths(windows, Horizon, new float[7]));
        Assert.Contains((windows.Length * Rollouts * Horizon * 6).ToString(), ex.Message);
    }

    /// <summary>And the paths differ, or every quantile would be the same number.</summary>
    [Fact]
    public void QuantilesAreThoseOfThePathsCloses()
    {
        _forecaster.Rollouts = Rollouts;
        _forecaster.Quantiles = [0, 0.5, 1];
        var window = Windows()[^1];
        var q = _forecaster.Forecast(window, Horizon);
        var paths = Paths([window]);

        for (var h = 0; h < Horizon; h++)
        {
            var closes = Enumerable.Range(0, Rollouts).Select(r => paths[(r * Horizon + h) * 6 + 3] / (double)window.Ohlcva.Span[^3] - 1).Order().ToArray();
            Assert.Equal(closes[0], q[h, 0], 9);
            Assert.Equal((closes[Rollouts / 2 - 1] + closes[Rollouts / 2]) / 2, q[h, 1], 9);
            Assert.Equal(closes[^1], q[h, 2], 9);
            Assert.True(closes[^1] > closes[0]);
        }
    }

    [Fact]
    public void EveryProjectedValueIsFinite()
    {
        _forecaster.Rollouts = Rollouts;
        Assert.All(Paths(Windows()), v => Assert.True(float.IsFinite(v)));
    }

    /// <summary>Records how often independently decoded channels break OHLC ordering. This
    /// is the model's behaviour, not the port's, and the XML docs record it — the test
    /// exists so a change in that behaviour is noticed rather than assumed.</summary>
    [Fact]
    public void OhlcOrderingIsNotGuaranteed()
    {
        _forecaster.Rollouts = Rollouts;
        var windows = Windows();
        var paths = Paths(windows);
        float Mean(int window, int step, int channel)
            => (float)Enumerable.Range(0, Rollouts).Average(r => paths[((window * Rollouts + r) * Horizon + step) * 6 + channel]);

        foreach (var (name, value) in new (string, Func<int, int, int, float>)[]
                 { ("mean", Mean), ("single rollout", (w, s, c) => paths[(w * Rollouts * Horizon + s) * 6 + c]) })
        {
            int bad = 0, total = windows.Length * Horizon;
            for (var w = 0; w < windows.Length; w++)
            for (var s = 0; s < Horizon; s++)
                if (value(w, s, 1) < MathF.Max(value(w, s, 0), value(w, s, 3)) ||
                    value(w, s, 2) > MathF.Min(value(w, s, 0), value(w, s, 3))) bad++;
            output.WriteLine($"{name,-14} {bad}/{total} candles break OHLC ordering ({100.0 * bad / total:F1}%)");
        }
    }

    private float[] Paths(BarSeries[] windows)
    {
        var paths = new float[windows.Length * Rollouts * Horizon * 6];
        _forecaster.SamplePaths(windows, Horizon, paths);
        return paths;
    }

    /// <summary>Every window of <paramref name="context"/> bars along one series.</summary>
    private static BarSeries[] Windows(int context = Context)
    {
        var bars = context + Bars - Context;
        var ohlcva = new float[bars * 6];
        var times = new long[bars];
        var t0 = new DateTimeOffset(2026, 1, 1, 0, 0, 0, TimeSpan.Zero).ToUnixTimeMilliseconds();
        for (var i = 0; i < bars; i++)
        {
            var mid = 60000f + 400f * MathF.Sin(i / 19f) + 3f * i;
            float o = mid - 5f, c = mid + 5f;
            ohlcva[i * 6 + 0] = o;
            ohlcva[i * 6 + 1] = MathF.Max(o, c) + 12f;
            ohlcva[i * 6 + 2] = MathF.Min(o, c) - 12f;
            ohlcva[i * 6 + 3] = c;
            ohlcva[i * 6 + 4] = 1000f + 40f * (i % 7);
            ohlcva[i * 6 + 5] = ohlcva[i * 6 + 4] * mid;
            times[i] = t0 + i * 300_000L;
        }
        return [.. Enumerable.Range(0, bars - context + 1)
            .Select(i => new BarSeries(ohlcva.AsMemory(i * 6, context * 6), times.AsMemory(i, context)))];
    }
}
