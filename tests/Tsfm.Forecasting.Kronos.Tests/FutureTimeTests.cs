using System;
using System.Linq;
using Xunit;

using static TorchSharp.torch;

namespace Tsfm.Forecasting.Kronos.Tests;

/// <summary>
/// The times of the forecast bars, on tiny random-init models and weekday bars. Draws depend on the
/// anchor bar alone, so two calls that differ only in those times differ only through them.
/// </summary>
public class FutureTimeTests : IDisposable
{
    private const int Context = 20, Bars = 24, Horizon = 6, Rollouts = 8, Channels = KronosForecaster.Channels;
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
        return new KronosForecaster(tokenizer, model, new Device("cpu")) { MaxContext = 64 };
    }

    /// <summary>Monday to Friday from Monday 2 March 2026, 21:00 UTC.</summary>
    private static long[] Weekdays(int count)
    {
        var monday = new DateTimeOffset(2026, 3, 2, 21, 0, 0, TimeSpan.Zero).ToUnixTimeMilliseconds();
        return [.. Enumerable.Range(0, count).Select(i => monday + (i / 5 * 7 + i % 5) * Day)];
    }

    /// <summary>One path per window along the series.</summary>
    private float[] Slide(long[] times, long[] future)
    {
        var rows = KronosForecaster.OutputCount(Bars, Context);
        var path = new float[KronosForecaster.PathLength(Bars, Context, Horizon)];
        Assert.True(_forecaster.InferPath(_ohlcva, times, new float[rows], new int[rows], default, path,
            Context, Horizon, Rollouts, greedy: false, 1f, 1f, batch: 2, futureTimeMs: future));
        return path;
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
    public void WithoutTimesBarsAreSpacedByTheFirstInterval(bool cached)
    {
        _forecaster.KeyValueCache = cached;
        long[] daily = [.. Enumerable.Range(0, Bars + Horizon).Select(i => _weekdays[0] + i * Day)];
        Assert.Equal(Slide(daily[..Bars], []), Slide(daily[..Bars], daily[Bars..]));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TimesCountFromTheSecondStepOn(bool cached)
    {
        _forecaster.KeyValueCache = cached;
        var last = _weekdays[Bars - 1];
        long[] months = [.. Enumerable.Range(1, Horizon).Select(i => last + i * 37 * Day)];
        const int row = Horizon * Channels;
        var (a, b) = (Slide(_weekdays[..Bars], _weekdays[Bars..])[^row..], Slide(_weekdays[..Bars], months)[^row..]);

        Close(a.AsSpan(0, Channels), b.AsSpan(0, Channels));
        Assert.False(a.AsSpan(Channels).SequenceEqual(b.AsSpan(Channels)), "later steps ignore the times given");
    }

    /// <summary>A window inside the series is followed by the series' own bars, and only past its
    /// end by the times given: the forecast that window would get as a series of its own.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void EveryWindowIsFollowedByTheRealBars(bool cached)
    {
        _forecaster.KeyValueCache = cached;
        var along = Slide(_weekdays[..Bars], _weekdays[Bars..]);

        KronosSeries[] series = [.. Enumerable.Range(Context, Bars - Context + 1).Select(end =>
            new KronosSeries(_ohlcva.AsMemory(0, end * Channels), _weekdays.AsMemory(0, end))
                { FutureTimeMs = _weekdays.AsMemory(end, Horizon) })];
        var path = new float[series.Length * Horizon * Channels];
        _forecaster.InferBatch(series, new float[series.Length], new int[series.Length], default, path,
            Context, Horizon, Rollouts, greedy: false, 1f, 1f, batch: 2);

        Close(along, path);
        Assert.NotEqual(Slide(_weekdays[..Bars], []), along);
    }

    [Fact]
    public void TimesThatDoNotRunOnAreRefused()
    {
        var (times, next) = (_weekdays[..Bars], _weekdays[Bars..]);
        long[][] wrong = [next[1..], [.. next, next[^1] + Day], [times[^1], .. next[1..]], [.. next[..^1], next[^2]]];
        foreach (var future in wrong)
        {
            Assert.Equal("futureTimeMs", Assert.Throws<ArgumentException>(() => Slide(times, future)).ParamName);
            KronosSeries[] series = [new(_ohlcva, times) { FutureTimeMs = next }, new(_ohlcva, times) { FutureTimeMs = future }];
            Assert.Contains("series[1]", Assert.Throws<ArgumentException>(() => _forecaster.InferBatch(series,
                new float[2], new int[2], default, default, Context, Horizon, Rollouts, greedy: true, 1f, 1f)).Message);
        }
    }
}
