namespace Tsfm.Forecasting;

/// <summary>
/// What every model does with the entries of a call before running them: check them, find those
/// that share a context, and cut them into passes. Linked into each model's project, which keeps
/// it out of the API and out of the contract between packages.
/// </summary>
internal static class Entries
{
    /// <summary>Refuse a horizon past the model's.</summary>
    public static void CheckHorizon(IBarForecaster model, int horizon)
    {
        if (horizon < 1 || horizon > model.MaxHorizon)
            throw new ArgumentOutOfRangeException(nameof(horizon),
                $"horizon must be {(model.MaxHorizon == int.MaxValue ? "positive" : $"in 1..{model.MaxHorizon}")}; got {horizon}");
    }

    /// <summary>Refuse an output of the wrong size.</summary>
    public static void CheckOutput(long expected, int actual, string shape, string name)
    {
        if (actual != expected)
            throw new ArgumentException($"{name} must hold exactly {expected} elements ({shape}); got {actual}", name);
    }

    public static void CheckOutput(IBarForecaster model, int entries, int horizon, int actual, string name)
        => CheckOutput((long)entries * horizon * model.Quantiles.Count, actual,
            $"entries x horizon x {model.Quantiles.Count} quantiles", name);

    /// <summary>Bars in one series, once checked: times too, read or not, so that a malformed
    /// series is refused by every model alike. <paramref name="missing"/> says whether this one can
    /// represent a missing value.</summary>
    public static int CheckBars(IBarForecaster model, ReadOnlySpan<BarSeries> bars, int i, int horizon, bool missing)
    {
        var ohlcva = bars[i].Ohlcva.Span;
        var times = bars[i].BarTimeMs.Span;
        var future = bars[i].FutureTimeMs.Span;
        var where = bars.Length == 1 ? "" : $"bars[{i}]: ";
        ArgumentException Refuse(string why) => new(where + why, nameof(bars));

        if (ohlcva.IsEmpty || ohlcva.Length % BarSeries.Channels != 0)
            throw Refuse($"{nameof(BarSeries.Ohlcva)} must hold whole bars of {BarSeries.Channels} values; got {ohlcva.Length}");
        var length = ohlcva.Length / BarSeries.Channels;
        CheckContext(model, length, where, nameof(bars));
        if (Unreadable(ohlcva, missing) is >= 0 and var at)
            throw Refuse($"{Name(model)} cannot read {ohlcva[at]} in bar {at / BarSeries.Channels}; fill it or leave the bar out");
        if (ohlcva[^3] is 0 or float.NaN) throw Refuse("the last bar has no close to measure returns from");

        if (times.IsEmpty && model.ReadsBarTimes) throw Refuse($"{Name(model)} reads bar times; pass {nameof(BarSeries.BarTimeMs)}");
        if (!(times.IsEmpty && future.IsEmpty) && times.Length != length)
            throw Refuse($"{nameof(BarSeries.BarTimeMs)} must hold one time for each of the {length} bars; got {times.Length}");
        if (!future.IsEmpty && future.Length < horizon)
            throw Refuse($"{nameof(BarSeries.FutureTimeMs)} must hold a time for each of the {horizon} bars forecast, or be empty; got {future.Length}");
        var last = long.MinValue;
        if (!RunsOn(times, ref last)) throw Refuse($"{nameof(BarSeries.BarTimeMs)} must run on, each time later than the one before");
        if (!future.IsEmpty && !RunsOn(future[..horizon], ref last))
            throw Refuse($"{nameof(BarSeries.FutureTimeMs)} must run on from the last bar, each time later than the one before");
        // The first bar forecast needs no time of its own: only those after it read one.
        if (model.ReadsBarTimes && future.IsEmpty && horizon > 1 && !Even(times))
            throw Refuse($"the bars are not evenly spaced, so the times of those to forecast cannot be told; pass {nameof(BarSeries.FutureTimeMs)}");
        return length;
    }

    /// <summary>Steps per variate of one entry, once checked as <see cref="CheckBars"/>
    /// does.</summary>
    public static int CheckJoint(IQuantileForecaster model, ReadOnlySpan<JointSeries> batch, int i, int horizon, bool missing)
    {
        var (series, variates, context, known, target) = batch[i];
        var where = batch.Length == 1 ? "" : $"batch[{i}]: ";
        ArgumentException Refuse(string why) => new(where + why, nameof(batch));
        ArgumentOutOfRangeException OutOfRange(string why) => new(nameof(batch), where + why);

        if (variates < 1) throw OutOfRange("at least one variate is required");
        if (series.Length % variates != 0)
            throw Refuse($"a series of {series.Length} values is not divisible by {variates} variates");
        var total = series.Length / variates;
        if (context < 1 || context > total) throw OutOfRange($"the context must be in 1..{total}; got {context}");
        CheckContext(model, context, where, nameof(batch));
        if (target < 0 || target >= variates) throw OutOfRange($"there is no variate {target}");
        if (!known.IsEmpty && known.Length != variates) throw Refuse($"known futures need {variates} flags, or none; got {known.Length}");
        if (!known.IsEmpty && known.Span[target]) throw Refuse("the target cannot be known into the future");
        if (known.Span.Contains(true) && horizon > total - context)
            throw OutOfRange($"a horizon of {horizon} exceeds the {total - context} known steps after the context");

        for (var v = 0; v < variates; v++)
        {
            var read = series.Span.Slice(v * total, context + (!known.IsEmpty && known.Span[v] ? horizon : 0));
            if (Unreadable(read, missing) is >= 0 and var at)
                throw Refuse($"{Name(model)} cannot read {read[at]} at step {at} of variate {v}; fill it");
        }
        return total;
    }

    /// <summary>Entries by context: those of one group differ in their target alone, and one run
    /// of the context serves them all.</summary>
    public static List<List<int>> Contexts(ReadOnlySpan<JointSeries> batch)
    {
        var groups = new List<List<int>>();
        var seen = new Dictionary<JointSeries, List<int>>();
        for (var i = 0; i < batch.Length; i++)
        {
            var context = batch[i] with { TargetVariate = 0 };
            if (!seen.TryGetValue(context, out var group)) groups.Add(seen[context] = group = []);
            group.Add(i);
        }
        return groups;
    }

    /// <summary>Cut entries, in the order given, into passes of at most <paramref name="max"/>
    /// rows. An entry wider than that runs alone.</summary>
    public static IEnumerable<int[]> Passes(IEnumerable<int> order, Func<int, int> rows, int max)
    {
        var (pass, used) = (new List<int>(), 0);
        foreach (var i in order)
        {
            if (pass.Count > 0 && used + rows(i) > max)
            {
                yield return [.. pass];
                pass.Clear();
                used = 0;
            }
            pass.Add(i);
            used += rows(i);
        }
        if (pass.Count > 0) yield return [.. pass];
    }

    // Upstreams cut a long context to its most recent steps without a word, which reads as a
    // working call that ignored the rest.
    private static void CheckContext(IBarForecaster model, int steps, string where, string name)
    {
        if (steps > model.MaxContext)
            throw new ArgumentOutOfRangeException(name,
                $"{where}{Name(model)} attends over at most {model.MaxContext} steps; got {steps}. Pass the most recent {model.MaxContext}.");
    }

    private static string Name(IBarForecaster model)
        => model.CheckpointName.Length > 0 ? model.CheckpointName : model.GetType().Name;

    private static bool RunsOn(ReadOnlySpan<long> times, ref long last)
    {
        foreach (var t in times)
        {
            if (t <= last) return false;
            last = t;
        }
        return true;
    }

    private static bool Even(ReadOnlySpan<long> times)
    {
        for (var t = 2; t < times.Length; t++)
            if (times[t] - times[t - 1] != times[1] - times[0]) return false;
        return times.Length > 1;
    }

    /// <summary>The first infinite value, or NaN where a missing one cannot be represented; -1
    /// if there is none. An infinity left in turns every statistic after it to NaN.</summary>
    private static int Unreadable(ReadOnlySpan<float> values, bool missing)
    {
        for (var i = 0; i < values.Length; i++)
            if (missing ? float.IsInfinity(values[i]) : !float.IsFinite(values[i])) return i;
        return -1;
    }
}
