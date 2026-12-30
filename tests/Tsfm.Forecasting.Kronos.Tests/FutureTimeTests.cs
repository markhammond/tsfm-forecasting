using System;
using System.Linq;
using Xunit;

using static TorchSharp.torch;

namespace Tsfm.Forecasting.Kronos.Tests;

/// <summary>
/// The times of the forecast bars, on tiny random-init models and weekday bars. Draws depend on the
/// last bar's time alone, so two calls that differ only in later ones differ only through them.
/// </summary>
public class FutureTimeTests : IDisposable
{
    private const int Context = 20, Bars = 24, Horizon = 6, Rollouts = 8, Channels = BarSeries.Channels;
    private const long Day = 86_400_000;

    private readonly KronosForecaster _forecaster = Tiny();
    private readonly float[] _ohlcva = new float[Bars * Channels];
    private readonly long[] _weekdays = Weekdays(Bars + Horizon);

    public FutureTimeTests()
    {
        for (var i = 0; i < Bars; i++)
        for (var c = 0; c < Channels; c++)
            _ohlcva[i * Channels + c] = (c < 4 ? 100f : 900f) + 3f * MathF.Sin(i / 3f + c);
    }

    public void Dispose() => _forecaster.Dispose();

    private static KronosForecaster Tiny()
    {
        manual_seed(7);
        var model = new KronosModel(4, 5, dModel: 32, nHeads: 4, ffDim: 48, nLayers: 3);
        var tokenizer = new KronosTokenizerEncoder(dIn: 6, dModel: 32, nHeads: 4, ffDim: 48, nEncLayers: 3, 4, 5);
        model.eval();
        tokenizer.eval();
        return new KronosForecaster(tokenizer, model, 64, new Device("cpu")) { Rollouts = Rollouts, MaxRowsPerPass = 2 };
    }

    /// <summary>Monday to Friday from Monday 2 March 2026, 21:00 UTC.</summary>
    private static long[] Weekdays(int count)
    {
        var monday = new DateTimeOffset(2026, 3, 2, 21, 0, 0, TimeSpan.Zero).ToUnixTimeMilliseconds();
        return [.. Enumerable.Range(0, count).Select(i => monday + (i / 5 * 7 + i % 5) * Day)];
    }

    /// <summary>The bars up to <paramref name="end"/>, then the times given.</summary>
    private BarSeries Window(int end, ReadOnlyMemory<long> times, ReadOnlyMemory<long> future)
        => new(_ohlcva.AsMemory((end - Context) * Channels, Context * Channels), times.Slice(end - Context, Context), future);

    private float[] Paths(params BarSeries[] bars)
    {
        var paths = new float[bars.Length * Rollouts * Horizon * Channels];
        _forecaster.SamplePaths(bars, Horizon, paths);
        return paths;
    }

    private static void Close(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var i = 0; i < expected.Length; i++)
            Assert.True(MathF.Abs(expected[i] - actual[i]) <= 1e-4f * MathF.Max(1f, MathF.Abs(expected[i])),
                $"[{i}]: expected {expected[i]:R}, got {actual[i]:R}");
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void WithoutTimesBarsGoOnAtTheSeriesInterval(bool cached)
    {
        _forecaster.KeyValueCache = cached;
        long[] daily = [.. Enumerable.Range(0, Bars + Horizon).Select(i => _weekdays[0] + i * Day)];
        Assert.Equal(Paths(Window(Bars, daily, default)), Paths(Window(Bars, daily, daily.AsMemory(Bars))));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TimesCountFromTheSecondStepOn(bool cached)
    {
        _forecaster.KeyValueCache = cached;
        var last = _weekdays[Bars - 1];
        long[] months = [.. Enumerable.Range(1, Horizon).Select(i => last + i * 37 * Day)];
        const int path = Horizon * Channels;
        var (a, b) = (Paths(Window(Bars, _weekdays, _weekdays.AsMemory(Bars))), Paths(Window(Bars, _weekdays, months)));

        for (var r = 0; r < Rollouts; r++) Close(a.AsSpan(r * path, Channels), b.AsSpan(r * path, Channels));
        Assert.False(a.AsSpan().SequenceEqual(b), "later steps ignore the times given");
    }

    /// <summary>A backtest hands each window the rest of its history. Only the first of those
    /// times, one per step, may count.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TimesPastTheHorizonAreNotRead(bool cached)
    {
        _forecaster.KeyValueCache = cached;
        var ends = Enumerable.Range(Context, Bars - Context + 1).ToArray();
        var rest = Paths([.. ends.Select(end => Window(end, _weekdays, _weekdays.AsMemory(end)))]);
        var exact = ends.Select(end => Paths(Window(end, _weekdays, _weekdays.AsMemory(end, Horizon)))).ToArray();
        Close([.. exact.SelectMany(p => p)], rest);
    }

    /// <summary>Weekday bars do not say where the next ones fall, so guessing is refused; the
    /// first bar forecast needs no time of its own.</summary>
    [Fact]
    public void AnUnevenSeriesNeedsTheTimesThatFollow()
    {
        var bars = Window(Bars, _weekdays, default);
        Assert.Contains(nameof(BarSeries.FutureTimeMs), Assert.Throws<ArgumentException>(() => Paths(bars)).Message);
        _forecaster.SamplePaths([bars], 1, new float[Rollouts * Channels]);
    }
}
