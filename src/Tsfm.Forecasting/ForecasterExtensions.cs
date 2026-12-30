using System.Runtime.InteropServices;

namespace Tsfm.Forecasting;

/// <summary>Forecasts of a single entry, over the batch methods each model implements.</summary>
public static class ForecasterExtensions
{
    /// <summary>Elements a batch writes, <c>entries x horizon x quantiles</c>. A wrong size is
    /// refused rather than silently misaligning every entry.</summary>
    public static int BatchOutputLength(this IBarForecaster forecaster, int entries, int horizon)
        => checked(entries * horizon * forecaster.Quantiles.Count);

    /// <summary>Quantiles of the close's cumulative return on the last close.</summary>
    /// <param name="forecaster">Any model.</param>
    /// <param name="bars">The series.</param>
    /// <param name="horizon">Steps ahead, up to the model's
    /// <see cref="IBarForecaster.MaxHorizon"/>.</param>
    /// <returns><c>[horizon, quantile]</c>.</returns>
    public static double[,] Forecast(this IBarForecaster forecaster, BarSeries bars, int horizon)
    {
        var result = Output(forecaster, horizon);
        forecaster.ForecastBatch([bars], horizon, Flat(result));
        return result;
    }

    /// <summary>Quantiles of one series of several, any of which may be known into the
    /// future.</summary>
    /// <param name="forecaster">TimesFM, t0 or Timestral.</param>
    /// <param name="series">Variate-major <c>[variates x total]</c>: series <c>v</c> at step
    /// <c>t</c> is <c>series[v * total + t]</c>, where <c>total = series.Length / variates</c>.
    /// See <see cref="JointSeries"/> for what is read.</param>
    /// <param name="variates">Series supplied.</param>
    /// <param name="contextBars">Observed steps.</param>
    /// <param name="horizon">Steps ahead, up to the model's
    /// <see cref="IBarForecaster.MaxHorizon"/>.</param>
    /// <param name="knownFuture">Per variate: true where its future holds real values the model
    /// may read. Empty means none.</param>
    /// <param name="targetVariate">Which series the quantiles describe; not a known one.</param>
    /// <returns><c>[horizon, quantile]</c> in the units of the target series.</returns>
    public static double[,] ForecastJoint(this IQuantileForecaster forecaster,
        ReadOnlySpan<float> series, int variates, int contextBars, int horizon,
        ReadOnlySpan<bool> knownFuture = default, int targetVariate = 0)
    {
        var result = Output(forecaster, horizon);
        forecaster.ForecastJointBatch(
            [new JointSeries(series.ToArray(), variates, contextBars, knownFuture.ToArray(), targetVariate)],
            horizon, Flat(result));
        return result;
    }

    // Never negative, so that the model refuses a bad horizon rather than the array.
    private static double[,] Output(IBarForecaster forecaster, int horizon)
        => new double[Math.Max(horizon, 0), forecaster.Quantiles.Count];

    private static Span<double> Flat(double[,] a)
        => MemoryMarshal.CreateSpan(ref System.Runtime.CompilerServices.Unsafe.As<byte, double>(
            ref MemoryMarshal.GetArrayDataReference(a)), a.Length);
}
