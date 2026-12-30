using Xunit;

using static TorchSharp.torch;

namespace Tsfm.Forecasting.TimesFm.IntegrationTests;

/// <summary>
/// The reference's linear detrending: a series that mostly follows a straight line is forecast
/// around it. Held against the forecast without it of what is left once the test has fitted the
/// line itself. On a small random-init model, so no checkpoint is needed.
/// </summary>
public class DetrendingTests
{
    private const int Context = 45, Horizon = 11;      // neither fills its patches

    private static readonly TimesFmForecaster Detrending, Plain;

    static DetrendingTests()
    {
        var model = new TimesFmModel(new TimesFmConfig(InputPatchLen: 8, OutputPatchLen: 16, Quantiles: [0.1, 0.5, 0.9],
            NumLayers: 2, ModelDims: 32, NumHeads: 4, UseVariateAttention: true, MaxVariates: 8, ValueClip: 1e20,
            UseLinearDetrending: true, LinearDetrendingThreshold: 0.5));
        model.eval();
        Detrending = new TimesFmForecaster(model, new Device("cpu"));
        Plain = new TimesFmForecaster(model, new Device("cpu")) { LinearDetrending = false };
    }

    /// <summary>A wave about a line. Over the context the wave has no line of its own, so
    /// without the line it keeps 1 / sqrt(1 + steepness^2) of the standard deviation.</summary>
    private static float[] Series(double steepness, double level = 0)
    {
        double[] t = [.. Enumerable.Range(0, Context + Horizon).Select(i => i - (Context - 1) / 2.0)];
        double[] wave = [.. t.Select(v => Math.Cos(v / 2))];
        var mean = wave[..Context].Average();
        var scale = Math.Sqrt(wave[..Context].Average(v => (v - mean) * (v - mean)) / t[..Context].Average(v => v * v));
        return [.. t.Select((v, i) => (float)(level + wave[i] + steepness * scale * v))];
    }

    /// <summary>What is left of a series without the line through its context, and that line.</summary>
    private static (float[] Left, double[] Line) Without(float[] series)
    {
        double n = Context, t = 0, tt = 0, y = 0, ty = 0;
        for (var i = 0; i < Context; i++) (t, tt, y, ty) = (t + i, tt + (double)i * i, y + series[i], ty + (double)i * series[i]);
        var slope = (n * ty - t * y) / (n * tt - t * t);
        double[] line = [.. series.Select((_, i) => (y - slope * t) / n + slope * i)];
        return ([.. series.Select((v, i) => (float)(v - line[i]))], line);
    }

    /// <summary>The last series, after one that is not forecast and one known into the future.</summary>
    private static double[,] Forecast(TimesFmForecaster f, params float[][] series)
        => f.ForecastJoint(series.SelectMany(s => s).ToArray(), series.Length, Context, Horizon,
            [.. series.Select((_, v) => v == series.Length - 2)], targetVariate: series.Length - 1);

    private static void Close(Func<int, int, double> expected, double[,] actual, double tolerance)
    {
        for (var h = 0; h < Horizon; h++)
        for (var q = 0; q < actual.GetLength(1); q++)
            Assert.True(Math.Abs(expected(h, q) - actual[h, q]) <= tolerance, $"[{h},{q}]: expected {expected(h, q):R}, got {actual[h, q]:R}");
    }

    /// <summary>One series follows no line, one falls and is known into the future, and the target
    /// climbs: each is judged alone, and a known future loses the line of its past.</summary>
    [Fact]
    public void ASeriesThatFollowsALineIsForecastAroundIt()
    {
        var (flat, falls, climbs) = (Series(0.1), Series(-6), Series(4, level: 50));
        var (known, target) = (Without(falls), Without(climbs));

        var around = Forecast(Plain, flat, known.Left, target.Left);
        Close((h, q) => around[h, q] + target.Line[Context + h], Forecast(Detrending, flat, falls, climbs), 1e-4);
        Assert.NotEqual(Forecast(Plain, flat, falls, climbs), Forecast(Detrending, flat, falls, climbs));
    }

    /// <summary>Half the standard deviation is left at a steepness of 1.73.</summary>
    [Theory]
    [InlineData(1.65, false)]
    [InlineData(1.8, true)]
    public void OnlyALineThatHoldsMostOfTheSpreadIsTakenOut(double steepness, bool taken)
    {
        var (plain, detrending) = (Forecast(Plain, Series(steepness)), Forecast(Detrending, Series(steepness)));
        if (taken) Assert.NotEqual(plain, detrending);
        else Assert.Equal(plain, detrending);
    }

    /// <summary>In float32 a level of 300,000 hides a spread of 6.</summary>
    [Fact]
    public void TheLevelOfASeriesDoesNotDecide()
    {
        var low = Forecast(Detrending, Series(8));
        Close((h, q) => low[h, q] + 3e5, Forecast(Detrending, Series(8, level: 3e5)), 0.1);
    }

    /// <summary>A running day count is all line. What rounding would leave of it is not scaled up
    /// into a series.</summary>
    [Fact]
    public void ALineAloneLeavesNothing()
    {
        float[] days = [.. Enumerable.Range(20_000, Context + Horizon).Select(day => (float)day)];
        var none = Forecast(Plain, new float[Context + Horizon], Series(0.1));
        Close((h, q) => none[h, q], Forecast(Detrending, days, Series(0.1)), 1e-6);
    }

    /// <summary>Though four of their six series follow a line.</summary>
    [Fact]
    public void BarsAreForecastAsTheyAre()
    {
        var columns = Enumerable.Range(0, BarSeries.Channels).Select(c => Series(c < 4 ? 4 + c : 0.2, level: 100)[..Context]).ToArray();
        float[] ohlcva = [.. Enumerable.Range(0, Context).SelectMany(t => columns.Select(c => c[t]))];
        var close = Plain.ForecastJoint(columns.SelectMany(c => c).ToArray(), columns.Length, Context, Horizon, targetVariate: 3);
        Close((h, q) => close[h, q] / columns[3][^1] - 1, Detrending.Forecast(new BarSeries(ohlcva), Horizon), 1e-6);
    }

    [Theory]
    [InlineData("true")]
    [InlineData("false")]
    public void TheCheckpointSetsTheDefault(string detrends)
    {
        var config = TimesFmConfig.Parse($$"""
            {
              "input_patch_len": 32, "output_patch_len": 64, "quantiles": [0.5], "use_variate_attention": true, "value_clip": 1e20,
              "transformer_config": { "num_layers": 1, "transformer": { "model_dims": 32, "num_heads": 4, "max_variates": 32 } },
              "use_linear_detrending": {{detrends}}, "linear_detrending_threshold": 0.4
            }
            """);
        Assert.Equal(0.4, config.LinearDetrendingThreshold);
        using var f = new TimesFmForecaster(new TimesFmModel(config), new Device("cpu"));
        Assert.Equal(detrends == "true", f.LinearDetrending);
    }
}
