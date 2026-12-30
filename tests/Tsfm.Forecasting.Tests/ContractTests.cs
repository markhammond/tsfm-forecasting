using Tsfm.Forecasting.Kronos;
using Tsfm.Forecasting.T0;
using Tsfm.Forecasting.TimesFm;
using Tsfm.Forecasting.Timestral;

using Xunit;

using static TorchSharp.torch;

namespace Tsfm.Forecasting.Tests;

/// <summary>
/// What the shared interfaces promise, held against every model alike: a caller's loop must not
/// need to know which one it drives. On tiny random-init models, so it bites without weights.
/// </summary>
public class ContractTests
{
    private const int Bars = 40, Horizon = 5, Channels = BarSeries.Channels;

    public static TheoryData<string> Every => ["Kronos", "TimesFM", "t0", "Timestral"];
    public static TheoryData<string> Joint => ["TimesFM", "t0", "Timestral"];

    private static IBarForecaster Model(string name)
    {
        var cpu = new Device("cpu");
        manual_seed(7);
        switch (name)
        {
            case "Kronos":
                var tokenizer = new KronosTokenizerEncoder(dIn: 6, dModel: 32, nHeads: 4, ffDim: 48, nEncLayers: 3, 4, 5);
                var decoder = new KronosModel(4, 5, dModel: 32, nHeads: 4, ffDim: 48, nLayers: 3);
                tokenizer.eval();
                decoder.eval();
                return new KronosForecaster(tokenizer, decoder, maxContext: 64, cpu) { Rollouts = 6 };
            case "TimesFM":
                var timesFm = new TimesFmModel(new TimesFmConfig(InputPatchLen: 8, OutputPatchLen: 16, Quantiles: [0.1, 0.5, 0.9],
                    NumLayers: 2, ModelDims: 32, NumHeads: 4, UseVariateAttention: true, MaxVariates: 8, ValueClip: 1e20,
                    UseLinearDetrending: true, LinearDetrendingThreshold: 0.5));
                timesFm.eval();
                return new TimesFmForecaster(timesFm, cpu);
            case "t0":
                var t0 = new T0Model(new T0Config(EmbedDim: 16, NumLayers: 3, NumHeads: 2, MlpHiddenDim: 32, PatchSize: 4,
                    GroupEveryN: 3, Quantiles: [0.1, 0.5, 0.9], ScalerUseArcsinh: true, ScalerEps: 0.1, ScalerStdClamp: false,
                    XposHalvesLayout: false, ScalerZeroNoValue: true));
                t0.eval();
                return new T0Forecaster(t0, cpu);
            default:
                var timestral = new TimestralModel(new TimestralConfig(PatchSize: 8, DModel: 32, NumHeads: 4, MlpHiddenDim: 64,
                    BlockSchedule: ["time", "time_variate"], Quantiles: [0.1, 0.5, 0.9], BlockSize: 4, ContextLength: 256,
                    RopeTheta: 10000, RopePartialFactor: 0.5, NormEps: 1e-6, AttnBias: false, MlpBias: false,
                    TimeAttnGate: true, VariateAttnGate: true, MinimumScale: 1e-6, UseAsinh: true, CovariateEnabled: true,
                    SplitContextHorizonAttn: true, AttendMissingPatches: true, QuantileWidthFactor: 3.0));
                using (no_grad())
                    foreach (var (_, p) in timestral.named_parameters()) p.normal_(0, 0.05);
                timestral.eval();
                return new TimestralForecaster(timestral, cpu);
        }
    }

    private static readonly float[] Ohlcva = [.. Enumerable.Range(0, Bars * Channels).Select(i =>
        (i % Channels < 4 ? 100f : 900f) + 3f * MathF.Sin(i / Channels / 3f + i % Channels))];

    /// <summary>Monday to Friday from Monday 2 March 2026, 21:00 UTC, on past the last bar.</summary>
    private static readonly long[] Weekdays = [.. Enumerable.Range(0, Bars + 10).Select(i =>
        new DateTimeOffset(2026, 3, 2, 21, 0, 0, TimeSpan.Zero).AddDays(i / 5 * 7 + i % 5).ToUnixTimeMilliseconds())];

    /// <summary>The window ending before bar <paramref name="end"/>, then the rest of the calendar.</summary>
    private static BarSeries Window(int end, int length) => new(Ohlcva.AsMemory((end - length) * Channels, length * Channels),
        Weekdays.AsMemory(end - length, length), Weekdays.AsMemory(end));

    /// <summary>Three series, the last known into the future, with steps to spare.</summary>
    private static JointSeries Entry(int target, float pastHorizon = 0)
    {
        const int context = 21, total = context + Horizon + 4;
        var s = new float[3 * total];
        for (var v = 0; v < 3; v++)
        for (var t = 0; t < total; t++)
            s[v * total + t] = 10 * v + MathF.Cos(t / 2f + v) + (t >= context + Horizon ? pastHorizon : 0);
        return new JointSeries(s, 3, context, new[] { false, false, true }, target);
    }

    private static double[] Forecast(IBarForecaster model, params BarSeries[] bars)
    {
        var returns = new double[model.BatchOutputLength(bars.Length, Horizon)];
        model.ForecastBatch(bars, Horizon, returns);
        return returns;
    }

    private static double[] Forecast(IQuantileForecaster model, params JointSeries[] batch)
    {
        var quantiles = new double[model.BatchOutputLength(batch.Length, Horizon)];
        model.ForecastJointBatch(batch, Horizon, quantiles);
        return quantiles;
    }

    /// <summary>Equal to float32 rounding, as the batch tests of each model have it.</summary>
    private static void Close(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-5 * Math.Max(1.0, Math.Abs(expected[i])),
                $"[{i}]: expected {expected[i]:R}, got {actual[i]:R}");
    }

    [Theory]
    [MemberData(nameof(Every))]
    public void OneLoopDrivesEveryModel(string name)
    {
        using var model = Model(name);
        model.MaxRowsPerPass = 13;
        BarSeries[] bars = [Window(30, 20), Window(Bars, 33), Window(31, 20), Window(35, 7)];
        var returns = Forecast(model, bars);
        Assert.All(returns, r => Assert.True(double.IsFinite(r)));
        Close([.. bars.SelectMany(b => Forecast(model, b))], returns);
        Assert.Equal(model.Quantiles.Order(), model.Quantiles);
    }

    [Theory]
    [MemberData(nameof(Every))]
    public void AnyContextLengthIsAccepted(string name)
    {
        using var model = Model(name);
        for (var length = 1; length <= 18; length++)
            Assert.All(Forecast(model, Window(Bars, length)), r => Assert.True(double.IsFinite(r)));
    }

    [Theory]
    [MemberData(nameof(Every))]
    public void WhatAModelCannotDoItRefuses(string name)
    {
        using var model = Model(name);
        Assert.Throws<ArgumentOutOfRangeException>(() => model.Forecast(Window(Bars, 8), 0));
        if (model.MaxHorizon < int.MaxValue)
            Assert.Contains($"{model.MaxHorizon}", Assert.Throws<ArgumentOutOfRangeException>(
                () => model.Forecast(new(Ohlcva), model.MaxHorizon + 1)).Message);
        if (model.MaxContext < int.MaxValue)
        {
            var steps = model.MaxContext + 1;
            var tooLong = new BarSeries(Enumerable.Repeat(1f, steps * Channels).ToArray(), Enumerable.Range(0, steps).Select(t => (long)t).ToArray());
            Assert.Contains($"{model.MaxContext}", Assert.Throws<ArgumentOutOfRangeException>(() => model.Forecast(tooLong, 1)).Message);
        }
        var size = model.BatchOutputLength(1, Horizon);
        Assert.Contains($"{size}", Assert.Throws<ArgumentException>(
            () => model.ForecastBatch([Window(Bars, 8)], Horizon, new double[size + 1])).Message);
    }

    /// <summary>Times included, whether or not the model reads them: a series that one model
    /// refuses as malformed must not pass another unnoticed.</summary>
    [Theory]
    [MemberData(nameof(Every))]
    public void AMalformedSeriesIsRefusedByEveryModel(string name)
    {
        using var model = Model(name);
        var good = Window(30, 20);
        long[] doubled = [.. good.BarTimeMs.ToArray()[..^1], good.BarTimeMs.Span[^2]];
        float[] unclosed = [.. good.Ohlcva.ToArray()], infinite = [.. unclosed], worthless = [.. unclosed];
        (unclosed[^3], worthless[^3]) = (float.NaN, 0);
        infinite[7 * Channels + 4] = float.PositiveInfinity;
        BarSeries[] wrong =
        [
            good with { Ohlcva = good.Ohlcva[1..] },
            good with { Ohlcva = default },
            good with { Ohlcva = unclosed },
            good with { Ohlcva = infinite },
            good with { Ohlcva = worthless },
            good with { BarTimeMs = good.BarTimeMs[1..] },
            good with { BarTimeMs = doubled },
            good with { BarTimeMs = default },                               // the bars forecast have times, these none
            good with { FutureTimeMs = good.FutureTimeMs[..(Horizon - 1)] },
            good with { FutureTimeMs = Weekdays.AsMemory(29) },              // starts at the last bar
        ];
        foreach (var bad in wrong)
            Assert.Contains("bars[1]", Assert.ThrowsAny<ArgumentException>(() => Forecast(model, good, bad)).Message);
    }

    [Theory]
    [MemberData(nameof(Every))]
    public void BarTimesMatterOnlyToAModelThatReadsThem(string name)
    {
        using var model = Model(name);
        var (closes, bare) = (Window(30, 20), new BarSeries(Window(30, 20).Ohlcva));
        var tuesdayOn = closes with { BarTimeMs = Weekdays.AsMemory(11, 20), FutureTimeMs = Weekdays.AsMemory(31) };
        if (model.ReadsBarTimes)
        {
            Assert.Throws<ArgumentException>(() => Forecast(model, bare));
            Assert.NotEqual(Forecast(model, closes), Forecast(model, tuesdayOn));
        }
        else
        {
            Assert.Equal(Forecast(model, closes), Forecast(model, bare));
            Assert.Equal(Forecast(model, closes), Forecast(model, tuesdayOn));
        }
    }

    [Theory]
    [InlineData("Kronos", false)]
    [InlineData("TimesFM", false)]
    [InlineData("t0", true)]
    [InlineData("Timestral", true)]
    public void AMissingValueIsRepresentedOrRefused(string name, bool represented)
    {
        using var model = Model(name);
        BarSeries Volume(float at7)
        {
            var bars = Window(30, 20);
            var ohlcva = bars.Ohlcva.ToArray();
            ohlcva[7 * Channels + 4] = at7;
            return bars with { Ohlcva = ohlcva };
        }
        if (!represented)
        {
            Assert.Contains("NaN in bar 7", Assert.Throws<ArgumentException>(() => Forecast(model, Volume(float.NaN))).Message);
            return;
        }
        var missing = Forecast(model, Volume(float.NaN));
        Assert.All(missing, r => Assert.True(double.IsFinite(r)));
        Assert.NotEqual(Forecast(model, Volume(0)), missing);
    }

    [Theory]
    [MemberData(nameof(Every))]
    public void ADisposedModelForecastsNoMore(string name)
    {
        var model = Model(name);
        model.Dispose();
        model.Dispose();
        Assert.ThrowsAny<Exception>(() => Forecast(model, Window(30, 20)));
    }

    /// <summary>Grouped by the memory they hold, and the same to rounding as one at a time.</summary>
    [Theory]
    [MemberData(nameof(Joint))]
    public void TargetsOfOneContextShareItsPass(string name)
    {
        using var model = (IQuantileForecaster)Model(name);
        var (a, b) = (Entry(0), Entry(1));
        JointSeries[] batch = [a, b, a with { TargetVariate = 1 }, a];
        Assert.Equal([[0, 2, 3], [1]], Entries.Contexts(batch));

        var together = Forecast(model, batch);
        Close([.. batch.SelectMany(e => Forecast(model, e))], together);
        var block = model.BatchOutputLength(1, Horizon);
        Close(together[block..(2 * block)], together[(2 * block)..(3 * block)]);      // equal values, another array
    }

    [Theory]
    [MemberData(nameof(Joint))]
    public void KnownValuesAreReadUpToTheHorizonAndNoFurther(string name)
    {
        using var model = (IQuantileForecaster)Model(name);
        Assert.Equal(Forecast(model, Entry(0)), Forecast(model, Entry(0, pastHorizon: 1e4f)));
        Assert.Equal(Forecast(model, Entry(0)), Forecast(model, Entry(0, pastHorizon: float.PositiveInfinity)));

        var last = Entry(0).Series.ToArray();
        last[^5] = float.PositiveInfinity;      // four steps from the end, the horizon's last
        Assert.Contains("step 25 of variate 2", Assert.Throws<ArgumentException>(
            () => Forecast(model, Entry(0) with { Series = last })).Message);
    }
}
