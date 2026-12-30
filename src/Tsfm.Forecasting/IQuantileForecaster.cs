namespace Tsfm.Forecasting;

/// <summary>
/// One entry of a joint forecast: related series, any of which may be known into the future, and
/// the one to forecast.
/// </summary>
/// <param name="Series">Variate-major <c>[Variates x total]</c>: series <c>v</c> at step
/// <c>t</c> is <c>Series[v * total + t]</c>. Steps from <paramref name="ContextBars"/> on are
/// read only for known variates, and only the first <c>horizon</c> of them. NaN is a missing
/// value, and refused by a model that cannot represent one; an infinite value is refused by
/// all.</param>
/// <param name="Variates">Series in this entry.</param>
/// <param name="ContextBars">Observed steps.</param>
/// <param name="KnownFuture">Per variate: true where its future holds real values the model may
/// read. Empty means none.</param>
/// <param name="TargetVariate">Which series the quantiles describe; not a known one. Entries
/// that differ only in this share one pass over their context, so forecasting every variate
/// costs little more than one. They are recognised by holding the same memory, not equal
/// values.</param>
public readonly record struct JointSeries(
    ReadOnlyMemory<float> Series, int Variates, int ContextBars,
    ReadOnlyMemory<bool> KnownFuture = default, int TargetVariate = 0);

/// <summary>
/// A forecaster of any series, not only bars: jointly over several, with covariates known into
/// the future. Implemented by TimesFM, t0 and Timestral.
/// </summary>
/// <remarks>Calendar effects reach these models only as covariates: a day-of-week flag marked
/// known, say.</remarks>
public interface IQuantileForecaster : IBarForecaster
{
    /// <summary>Quantiles of each entry's target, in its own units.</summary>
    /// <param name="batch">Independent entries, which may differ in variates, context and what
    /// is known.</param>
    /// <param name="horizon">Steps ahead, shared by every entry.</param>
    /// <param name="quantiles">Receives <c>[entry][step][quantile]</c>; sized by
    /// <see cref="ForecasterExtensions.BatchOutputLength"/>.</param>
    void ForecastJointBatch(ReadOnlySpan<JointSeries> batch, int horizon, Span<double> quantiles);
}
