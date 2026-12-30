// The grocery-store toy from Google's TimesFM covariates notebook: forecast next week's
// daily sales for ice cream and sunscreen, given this week's sales plus temperature and
// promotion schedules that are known for both weeks.
//
// NOT a reproduction of that notebook's numbers. It uses forecast_with_covariates, the
// XReg path, which forecasts the base series and then regresses covariates on the
// residuals. TimesFM 3.0 instead attends over the covariates as variates, so the
// mechanism differs and the outputs should not be expected to match.
//
// Every model runs through the same IQuantileForecaster call, on the same layout.
//
//   dotnet run --project samples/GroceryCovariates              # TimesFM 3.0
//   dotnet run --project samples/GroceryCovariates -- t0-beta   # or t0-alpha
//   dotnet run --project samples/GroceryCovariates -- Timestral-5M   # embedded; or -28M, -123M, -209M

using TorchSharp;

using Tsfm.Forecasting;
using Tsfm.Forecasting.T0;
using Tsfm.Forecasting.Timestral;
using Tsfm.Forecasting.Timestral.Weights;
using Tsfm.Forecasting.TimesFm;

using static TorchSharp.torch;

const int observed = 7, horizon = 7;                 // one week seen, one week ahead

// Known for both weeks — the point of the example.
float[] temperature = [31.0f, 24.3f, 19.4f, 26.2f, 24.6f, 30.0f, 31.1f,
                       32.4f, 30.9f, 26.0f, 25.0f, 27.8f, 29.5f, 31.2f];
float[] weekday     = [0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6];

var products = new (string Name, float[] Sales, float[] Promotion)[]
{
    ("ice cream", [30, 30, 4, 5, 7, 8, 10], [1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]),
    ("sunscreen", [5, 7, 12, 13, 5, 6, 10],  [0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]),
};

Device device;
try { device = new Device(DeviceType.MPS); using (ones(1).to(device)) { } }
catch { device = new Device(DeviceType.CPU); }

var root = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "../../../../.."));
var model = args.Length > 0 ? args[0] : "timesfm-3.0-pytorch";
var checkpoint = Path.Combine(root, "checkpoints", model);

// Timestral 5M and 28M are embedded; the rest load from a fetched directory.
using IQuantileForecaster forecaster = model switch
{
    "Timestral-5M" => TimestralForecaster.Load(Timestral5M.Instance, device),
    "Timestral-28M" => TimestralForecaster.Load(Timestral28M.Instance, device),
    _ when model.StartsWith("Timestral") => TimestralForecaster.Load(checkpoint, device),
    _ when model.StartsWith("t0") => T0Forecaster.Load(checkpoint, device),
    _ => TimesFmForecaster.Load(checkpoint, device),
};
Console.WriteLine($"{model} on {device.type}: {observed} days observed, {horizon} forecast\n");

var quantiles = forecaster.Quantiles;
var (lo, mid, hi) = (Level(0.1), Level(0.5), Level(0.9));

foreach (var (name, sales, promotion) in products)
{
    // Variate 0 is the target; the rest are known through the horizon. Order is
    // arbitrary — the model has no variate identity and infers relations from values.
    const int variates = 4, total = observed + horizon;
    var series = new float[variates * total];
    sales.CopyTo(series, 0);
    temperature.CopyTo(series, 1 * total);
    promotion.CopyTo(series, 2 * total);
    weekday.CopyTo(series, 3 * total);

    var q = forecaster.ForecastJoint(series, variates, observed, horizon,
        knownFuture: [false, true, true, true], targetVariate: 0);

    Console.WriteLine($"{name}  (observed: {string.Join(", ", sales)})");
    Console.WriteLine($"  day  promo  temp    p{quantiles[lo] * 100:F0}     p{quantiles[mid] * 100:F0}     p{quantiles[hi] * 100:F0}");
    for (var h = 0; h < horizon; h++)
        Console.WriteLine($"  {h + 1,3}  {(promotion[observed + h] > 0 ? "yes" : "  -"),5}"
                          + $"  {temperature[observed + h],4:F1}"
                          + $"  {q[h, lo],6:F1}  {q[h, mid],6:F1}  {q[h, hi],6:F1}");
    Console.WriteLine();
}

// The column nearest a level: the grids differ (TimesFM 9, t0-alpha 5, t0-beta and Timestral 21).
int Level(double level) => Enumerable.Range(0, quantiles.Count).MinBy(i => Math.Abs(quantiles[i] - level));
