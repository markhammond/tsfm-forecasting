namespace Tsfm.Forecasting;

/// <summary>
/// A series of bars to forecast from, all of it context. Memory rather than spans so entries can
/// sit in an array; windows along one history are slices of it and copy nothing.
/// </summary>
/// <param name="Ohlcva">Row-major <c>[L x 6]</c>: open, high, low, close, volume, amount. All
/// six are read, so a channel you lack must be filled, and the fill is read as data: 0 for both
/// volume and amount, or <c>volume * mean(open, high, low, close)</c> for amount alone. Amount
/// is quote volume. NaN is a missing value, and refused by a model that cannot represent one;
/// an infinite value is refused by all.</param>
/// <param name="BarTimeMs">Close time per bar, Unix milliseconds, <c>[L]</c>. May be empty
/// unless the model <see cref="IBarForecaster.ReadsBarTimes"/>.</param>
/// <param name="FutureTimeMs">Close times of the bars that follow the last, for any market that
/// closes. At least one per step; the first <c>horizon</c> are read, so a backtest can pass the
/// rest of its history. Empty, the series is taken to go on at its own interval. It is refused if
/// that is uneven, but a window within one session looks even.</param>
public readonly record struct BarSeries(
    ReadOnlyMemory<float> Ohlcva, ReadOnlyMemory<long> BarTimeMs = default, ReadOnlyMemory<long> FutureTimeMs = default)
{
    /// <summary>Values per bar: bar <c>i</c> is <c>[i * Channels, (i + 1) * Channels)</c>.</summary>
    public const int Channels = 6;
}

/// <summary>
/// A model that forecasts the close of a series of bars. Every model implements it, so one loop
/// can drive any of them.
///
/// <para>What a model cannot do it refuses: a context or horizon past its limits, or a missing
/// value it has no way to represent. Nothing is cut or filled in silently. Bar times are
/// different. They describe the data and ask for nothing, so a model with no use for them
/// ignores them, and <see cref="ReadsBarTimes"/> says so.</para>
///
/// <para>A context is run once however many forecasts are read from it. Entries never attend to
/// one another, so a batched forecast equals the single one to float32 rounding.</para>
/// </summary>
/// <remarks>Implementations are not thread safe. Disposing one frees its model.</remarks>
public interface IBarForecaster : IDisposable
{
    /// <summary>The checkpoint the weights came from.</summary>
    string CheckpointName { get; }

    /// <summary>Levels of the returned quantile columns, ascending.</summary>
    IReadOnlyList<double> Quantiles { get; }

    /// <summary>Longest context, in steps; <see cref="int.MaxValue"/> if the model sets
    /// none.</summary>
    int MaxContext { get; }

    /// <summary>Longest horizon, in steps; <see cref="int.MaxValue"/> if the model sets
    /// none.</summary>
    int MaxHorizon { get; }

    /// <summary>Whether bar times reach the model. If not it sees only the order of the bars: a
    /// weekend looks like any other step.</summary>
    bool ReadsBarTimes { get; }

    /// <summary>Contexts in one forward pass, at most, counting each variate a model runs as a
    /// sequence of its own. Memory grows with it; forecasts change only by rounding. An entry
    /// wider than this runs alone.</summary>
    int MaxRowsPerPass { get; set; }

    /// <summary>Quantiles of the close's cumulative return on each series' last close.</summary>
    /// <param name="bars">Instruments, or anchors along one history. Lengths may differ.</param>
    /// <param name="horizon">Steps ahead, shared by every entry.</param>
    /// <param name="returns">Receives <c>[entry][step][quantile]</c>; sized by
    /// <see cref="ForecasterExtensions.BatchOutputLength"/>.</param>
    void ForecastBatch(ReadOnlySpan<BarSeries> bars, int horizon, Span<double> returns);
}
