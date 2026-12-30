namespace Tsfm.Forecasting.Kronos;

/// <summary>A sampling seed for one series. Must be a pure function of it: draws are reproduced
/// from the seed.</summary>
public delegate long SamplingSeed(BarSeries bars);

/// <summary>
/// Seeding policies for <see cref="KronosForecaster.Seed"/>.
///
/// <para>The choice is between common and independent random numbers across series. Common
/// ones (the default) make a cross-sectional comparison — ranking instruments by P(up), say
/// — less noisy, because every instrument's sampling error moves together; but for the same
/// reason an average over instruments does not shrink that error. Independent ones behave as
/// separate experiments.</para>
/// </summary>
public static class SamplingSeeds
{
    /// <summary>The time of the last bar alone: series that end on one bar share draws. The
    /// default.</summary>
    public static readonly SamplingSeed AnchorTime = bars => KronosForecaster.SeedFor(bars.BarTimeMs.Span[^1]);

    /// <summary>The time of the last bar mixed with its values: independent streams for
    /// different series, and the same stream for the same series and bar on every
    /// call.</summary>
    public static readonly SamplingSeed PerSeries = bars =>
    {
        var seed = AnchorTime(bars);
        foreach (var v in bars.Ohlcva.Span[^BarSeries.Channels..]) seed = Mix(seed, BitConverter.SingleToInt32Bits(v));
        return seed;
    };

    /// <summary><paramref name="inner"/> mixed with a run-level salt: a fresh, still
    /// reproducible, set of draws per salt — for independent replications of a whole run.</summary>
    public static SamplingSeed Salted(SamplingSeed inner, long salt) => bars => Mix(inner(bars), salt);

    /// <summary>SplitMix64's finaliser over the pair, kept non-negative like
    /// <see cref="KronosForecaster.SeedFor"/>.</summary>
    private static long Mix(long seed, long key)
    {
        var z = (ulong)seed ^ ((ulong)key * 0x9E3779B97F4A7C15UL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
        z ^= z >> 31;
        return (long)(z & 0x7FFFFFFFFFFFFFFFUL);
    }
}
