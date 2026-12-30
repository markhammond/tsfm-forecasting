// Projects candles from OHLC history. Mirrors prediction_example.py in the upstream repository.
//
//   dotnet run --project samples/CandleForecast

using TorchSharp;

using Tsfm.Forecasting;
using Tsfm.Forecasting.Kronos;
using Tsfm.Forecasting.Kronos.Weights;

using static TorchSharp.torch;

// Lookback matches the upstream example.
const int lookback = 400, horizon = 12;

// A caller's own candle type, to show the conversion rather than assume a layout.
var history = BuildHistory(lookback);

Device device;
try { device = new Device(DeviceType.MPS); using (ones(1).to(device)) { } }
catch { device = new Device(DeviceType.CPU); }

using var forecaster = KronosForecaster.Load(KronosMini.Instance, device);

// The checkpoint states its own ceiling, so no context length is hard-coded here.
var context = history.TakeLast(forecaster.MaxContext).ToArray();
Console.WriteLine($"{forecaster.CheckpointName} on {device.type}, "
                  + $"{context.Length} of {forecaster.MaxContext} context bars\n");

var ohlcva = new float[context.Length * BarSeries.Channels];
var timeMs = new long[context.Length];
for (var i = 0; i < context.Length; i++)
{
    var c = context[i];
    float[] bar = [c.Open, c.High, c.Low, c.Close, c.Volume, c.Volume * (c.Open + c.High + c.Low + c.Close) / 4f];
    bar.CopyTo(ohlcva, i * BarSeries.Channels);
    timeMs[i] = c.CloseTime.ToUnixTimeMilliseconds();
}
var bars = new BarSeries(ohlcva, timeMs);

// Any model answers this call: quantiles of the close's return.
var last = context[^1];
var q = forecaster.Forecast(bars, horizon);
Console.WriteLine($"close in {horizon} bars: {q[horizon - 1, 0]:+0.00%;-0.00%} to {q[horizon - 1, 8]:+0.00%;-0.00%} "
                  + $"(10% to 90%), median {q[horizon - 1, 4]:+0.00%;-0.00%}");

// Kronos also hands over the paths themselves, for whatever quantiles of the close do not say.
var paths = new float[forecaster.Rollouts * horizon * BarSeries.Channels];
forecaster.SamplePaths([bars], horizon, paths);
float Value(int rollout, int step, int channel) => paths[(rollout * horizon + step) * BarSeries.Channels + channel];

var rollouts = Enumerable.Range(0, forecaster.Rollouts).ToArray();
var touched = rollouts.Count(r => Enumerable.Range(0, horizon).Any(s => Value(r, s, 1) > last.High));
Console.WriteLine($"{touched}/{rollouts.Length} paths rise above the last bar's high on the way\n");

// Channels are decoded independently, so ordering is not guaranteed. Clamp for anything
// that will be plotted or treated as a real candle.
Console.WriteLine("mean of the paths");
Console.WriteLine("step         open       high        low      close   out of order");
for (var j = 0; j < horizon; j++)
{
    float Mean(int channel) => rollouts.Average(r => Value(r, j, channel));
    var (o, h, l, c) = (Mean(0), Mean(1), Mean(2), Mean(3));
    var outOfOrder = h < MathF.Max(o, c) || l > MathF.Min(o, c);
    Console.WriteLine($"{last.CloseTime.AddMinutes(5 * (j + 1)):HH:mm}  {o,10:F2} {h,10:F2} {l,10:F2} {c,10:F2}"
                      + (outOfOrder ? "   yes" : ""));
}

static List<Candle> BuildHistory(int n)
{
    var t0 = new DateTimeOffset(2026, 1, 1, 0, 0, 0, TimeSpan.Zero);
    var bars = new List<Candle>(n);
    for (var i = 0; i < n; i++)
    {
        var mid = 60000f + 400f * MathF.Sin(i / 19f) + 3f * i;
        float o = mid - 5f, c = mid + 5f;
        bars.Add(new Candle(t0.AddMinutes(5 * i), o, MathF.Max(o, c) + 12f,
            MathF.Min(o, c) - 12f, c, 1000f + 40f * (i % 7)));
    }
    return bars;
}

/// <summary>A caller's own candle type. The library takes flat arrays rather than a candle
/// abstraction, so this exists to show the conversion, not because it is required.</summary>
internal readonly record struct Candle(
    DateTimeOffset CloseTime, float Open, float High, float Low, float Close, float Volume);
