using static TorchSharp.torch;
using F = TorchSharp.torch.nn.functional;

namespace Tsfm.Forecasting.Kronos;

/// <summary>
/// Forecasts by sampling: Kronos continues each series bar by bar along
/// <see cref="Rollouts"/> paths, and quantiles are read off them.
///
/// <para>Each context is run once, through a key-value cache, and shared by its rollouts; a step
/// then costs one bar. The reference recomputes the whole sequence, to which this is equal to
/// float32 rounding: about one sampled token in 20,000 differs, and its path from there on.</para>
///
/// <para>The model reads every bar's time as minute, hour, weekday, day and month, that of a
/// forecast bar from the second step on. It has no notion of a missing value.</para>
/// </summary>
/// <remarks>Inference is not thread safe.</remarks>
public sealed class KronosForecaster : IBarForecaster
{
    private const int CloseChannel = 3;    // open, high, low, close, volume, amount
    private const int Channels = BarSeries.Channels;

    private readonly KronosTokenizerEncoder _tokenizer;
    private readonly KronosModel _model;
    private readonly Device _device;

    internal KronosForecaster(KronosTokenizerEncoder tokenizer, KronosModel model, int maxContext, Device device, string name = "")
        => (_tokenizer, _model, MaxContext, _device, CheckpointName) = (tokenizer, model, maxContext, device, name);

    public static KronosForecaster Load(KronosWeights weights, Device device)
        => new(KronosTokenizerEncoder.FromCheckpoint(weights.Tokenizer, device),
               KronosModel.FromCheckpoint(weights.Model, device), weights.MaxContext, device, weights.Model.Name);

    /// <inheritdoc/>
    public string CheckpointName { get; }

    /// <summary>Longest context the loaded checkpoint can attend over, in bars. The reference
    /// cuts a longer one to its most recent bars; it is refused here.</summary>
    public int MaxContext { get; }

    /// <summary>No limit: each bar is one more step. Where context and horizon together pass
    /// <see cref="MaxContext"/>, the reference drops its oldest bar at every step; they are all
    /// kept here, and the two drift apart. A context shorter by the horizon avoids it.</summary>
    public int MaxHorizon => int.MaxValue;

    /// <inheritdoc/>
    public bool ReadsBarTimes => true;

    /// <summary>Series in one forward pass, whatever the number of rollouts. Only series of one
    /// length share a pass. It holds <c>context + rollouts * horizon</c> bars of each in its
    /// cache.</summary>
    public int MaxRowsPerPass { get; set; } = 8;

    /// <summary>Levels to report, ascending; deciles unless set. The model was not trained on
    /// quantiles: these interpolate its <see cref="Rollouts"/>, whose number sets their
    /// error.</summary>
    public IReadOnlyList<double> Quantiles
    {
        get;
        set
        {
            if (value.Count == 0 || value.Any(p => p is not (>= 0 and <= 1)) || value.Zip(value.Skip(1)).Any(p => p.First >= p.Second))
                throw new ArgumentException("quantile levels must ascend within 0..1", nameof(value));
            field = [.. value];
        }
    } = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];

    /// <summary>Paths sampled per series.</summary>
    public int Rollouts
    {
        get;
        set
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(value, 1);
            field = value;
        }
    } = 30;

    /// <summary>Logit temperature before sampling. 0 takes the likeliest token, which makes every
    /// path the same.</summary>
    public float Temperature
    {
        get;
        set => field = NotNegative(value);
    } = 1f;

    /// <summary>Nucleus cutoff. Below 1 it drops the tails, and with them the outer
    /// quantiles.</summary>
    public float TopP
    {
        get;
        set => field = NotNegative(value);
    } = 1f;

    /// <summary>
    /// Seeds each series' sampling stream. The default, <see cref="SamplingSeeds.AnchorTime"/>,
    /// makes every series that ends on a bar draw the same uniforms; see
    /// <see cref="SamplingSeeds"/> for the alternatives. Whatever the policy, draws never depend
    /// on how series were batched.
    /// </summary>
    public SamplingSeed Seed { get; set; } = SamplingSeeds.AnchorTime;

    /// <summary>Off reproduces the reference's arithmetic, one full pass per step and rollout,
    /// which parity is checked on.</summary>
    internal bool KeyValueCache { get; set; } = true;

    /// <inheritdoc/>
    public void ForecastBatch(ReadOnlySpan<BarSeries> bars, int horizon, Span<double> returns)
    {
        Entries.CheckHorizon(this, horizon);
        Entries.CheckOutput(this, bars.Length, horizon, returns.Length, nameof(returns));
        var (levels, rollouts) = (Quantiles, Rollouts);
        var sample = new double[rollouts];
        foreach (var pass in Passes(bars, horizon))
        {
            var paths = Sample(bars, pass, horizon);
            for (var w = 0; w < pass.Length; w++)
            {
                double anchor = bars[pass[w]].Ohlcva.Span[^(Channels - CloseChannel)];
                for (var step = 0; step < horizon; step++)
                {
                    for (var r = 0; r < rollouts; r++)
                        sample[r] = paths[((w * rollouts + r) * horizon + step) * Channels + CloseChannel] / anchor - 1.0;
                    Array.Sort(sample);
                    for (var q = 0; q < levels.Count; q++)
                        returns[(pass[w] * horizon + step) * levels.Count + q] = Quantile(sample, levels[q]);
                }
            }
        }
    }

    /// <summary>
    /// The sampled bars themselves, for whatever quantiles of the close do not say: the chance
    /// that a path touches a level, its mean, its range, or any other channel.
    /// </summary>
    /// <param name="bars">As for <see cref="ForecastBatch"/>.</param>
    /// <param name="horizon">Steps ahead, shared by every entry.</param>
    /// <param name="paths">Receives <c>[entry][rollout][step][channel]</c>, exactly
    /// <c>entries x Rollouts x horizon x 6</c>, in the units and channel order of the
    /// input.</param>
    /// <remarks>
    /// A sampled bar NEED NOT satisfy <c>high >= max(open, close)</c> or
    /// <c>low &lt;= min(open, close)</c>: channels are decoded independently and neither this
    /// port nor the reference constrains them. A single rollout broke the ordering in roughly
    /// 30% to 70% of candles depending on the checkpoint, the smaller ones being worse; averaging
    /// across rollouts, as the reference does, reduces that severalfold. Clamp after the fact if
    /// you need well-formed candles.
    ///
    /// <para>Measured on 5-minute BTC over one week (n=2016), the projected direction was
    /// not distinguishable from noise, and rollout spread mostly restated trailing realised
    /// volatility. Treat a path as a plausible sample, not a forecast, unless you have
    /// measured otherwise on your own instrument.</para>
    /// </remarks>
    public void SamplePaths(ReadOnlySpan<BarSeries> bars, int horizon, Span<float> paths)
    {
        Entries.CheckHorizon(this, horizon);
        Entries.CheckOutput((long)bars.Length * Rollouts * horizon * Channels, paths.Length,
            $"entries x {Rollouts} rollouts x horizon x {Channels}", nameof(paths));
        var block = Rollouts * horizon * Channels;
        foreach (var pass in Passes(bars, horizon))
        {
            var sampled = Sample(bars, pass, horizon);
            for (var w = 0; w < pass.Length; w++)
                sampled.AsSpan(w * block, block).CopyTo(paths.Slice(pass[w] * block, block));
        }
    }

    public void Dispose()
    {
        _tokenizer.Dispose();
        _model.Dispose();
    }

    /// <summary>NaN is refused too. Either would leave no token a probability, and one is drawn all
    /// the same.</summary>
    private static float NotNegative(float value)
        => value >= 0 ? value : throw new ArgumentOutOfRangeException(nameof(value), value, "must be 0 or more");

    /// <summary>Check every series and group those of one length into passes.</summary>
    private IEnumerable<int[]> Passes(ReadOnlySpan<BarSeries> bars, int horizon)
    {
        var lengths = new int[bars.Length];
        for (var i = 0; i < bars.Length; i++) lengths[i] = Entries.CheckBars(this, bars, i, horizon, missing: false);
        return Enumerable.Range(0, lengths.Length)
            .GroupBy(i => lengths[i])
            .SelectMany(g => Entries.Passes(g, _ => 1, MaxRowsPerPass));
    }

    /// <summary>One pass over series of one length: <c>[series][rollout][step][channel]</c> in
    /// data units.</summary>
    private float[] Sample(ReadOnlySpan<BarSeries> bars, int[] pass, int h)
    {
        using var scope = NewDisposeScope();
        using var _ = no_grad();
        var (rollouts, k) = (Rollouts, bars[pass[0]].BarTimeMs.Length);
        // Rows per series: its rollouts share one when cached.
        var copies = KeyValueCache ? 1 : rollouts;
        var rows = pass.Length * copies;
        var x = new float[rows * k * Channels];
        var stamp = new float[rows * (k + h) * 5];
        var mean = new float[pass.Length * Channels];
        var scale = new float[pass.Length * Channels];

        for (var w = 0; w < pass.Length; w++)
        {
            var ohlcva = bars[pass[w]].Ohlcva.Span;
            var times = bars[pass[w]].BarTimeMs.Span;
            var future = bars[pass[w]].FutureTimeMs.Span;
            var mu = mean.AsSpan(w * Channels, Channels);
            var sd = scale.AsSpan(w * Channels, Channels);
            Normalise(ohlcva, k, mu, sd);

            // Written once and copied for every rollout that has a row of its own.
            var window = x.AsSpan(w * copies * k * Channels, k * Channels);
            for (var i = 0; i < window.Length; i++)
                window[i] = Math.Clamp((ohlcva[i] - mu[i % Channels]) / (sd[i % Channels] + 1e-5f), -5f, 5f);
            var calendar = stamp.AsSpan(w * copies * (k + h) * 5, (k + h) * 5);
            for (var t = 0; t < k; t++) WriteStamp(calendar, t, times[t]);
            var interval = k > 1 ? times[1] - times[0] : 0L;
            for (var j = 0; j < h; j++)
                WriteStamp(calendar, k + j, future.IsEmpty ? times[^1] + interval * (j + 1) : future[j]);
            for (var r = 1; r < copies; r++)
            {
                window.CopyTo(x.AsSpan((w * copies + r) * k * Channels));
                calendar.CopyTo(stamp.AsSpan((w * copies + r) * (k + h) * 5));
            }
        }

        var xt = tensor(x, [rows, (long)k, (long)Channels]).to(_device);
        var st = tensor(stamp, [rows, k + h, 5L]).to(_device);
        var (s1, s2) = _tokenizer.forward(xt);

        // Drawn before decoding: sampling must be a pure function of the series, not of how
        // series were batched.
        var greedy = Temperature <= 0;
        var uniforms = greedy ? [] : DrawUniforms(bars, pass, rollouts * h * 2);
        Tensor Choose(Tensor logits, int slot)
            => greedy ? logits.argmax(-1, keepdim: true) : Pick(logits, uniforms, slot, rollouts * h * 2, h * 2);

        Tensor decoded;
        if (KeyValueCache)
        {
            var (a, b) = _model.Rollout(s1, s2, st, h, rollouts, Choose);
            decoded = _tokenizer.DecodeAdded(s1, s2, a, b);
        }
        else decoded = Recompute(s1, s2, st, k, h, Choose);

        var paths = decoded.reshape(-1).to(ScalarType.Float32).cpu().data<float>().ToArray();
        var per = rollouts * h * Channels;
        for (var i = 0; i < paths.Length; i++)
        {
            var at = i / per * Channels + i % Channels;
            paths[i] = paths[i] * (scale[at] + 1e-5f) + mean[at];
        }
        return paths;
    }

    /// <summary>The reference's decode: a full pass over the growing sequence at every step,
    /// then the whole of it back to bars, of which the generated tail is kept.</summary>
    private Tensor Recompute(Tensor s1, Tensor s2, Tensor stamp, int k, int h, Func<Tensor, int, Tensor> choose)
    {
        using var scope = NewDisposeScope();
        var pre = cat([s1, zeros(s1.shape[0], h, ScalarType.Int64, _device)], dim: 1);
        var post = cat([s2, zeros(s2.shape[0], h, ScalarType.Int64, _device)], dim: 1);
        for (var step = 0; step < h; step++)
        {
            using var inner = NewDisposeScope();
            var len = k + step;
            var (logits, context) = _model.DecodeS1(
                pre.narrow(1, 0, len), post.narrow(1, 0, len), stamp.narrow(1, 0, len).contiguous());
            var a = choose(logits.select(1, len - 1), step * 2);
            var b = choose(_model.DecodeS2(context, a).select(1, len - 1), step * 2 + 1);
            pre.select(1, len).copy_(a.squeeze(-1));
            post.select(1, len).copy_(b.squeeze(-1));
        }
        return _tokenizer.Decode(pre, post).narrow(1, k, h).MoveToOuterDisposeScope();
    }

    /// <summary>Per-channel mean and population standard deviation, ddof = 0 as
    /// <c>np.std</c>. From the context alone, so causal.</summary>
    private static void Normalise(ReadOnlySpan<float> ohlcva, int k, Span<float> mean, Span<float> sd)
    {
        for (var c = 0; c < Channels; c++)
        {
            double sum = 0;
            for (var t = 0; t < k; t++) sum += ohlcva[t * Channels + c];
            var m = sum / k;
            double acc = 0;
            for (var t = 0; t < k; t++)
            {
                var d = ohlcva[t * Channels + c] - m;
                acc += d * d;
            }
            mean[c] = (float)m;
            sd[c] = (float)Math.Sqrt(acc / k);
        }
    }

    /// <summary>One uniform per (series, rollout, decode step, head). SplitMix64, so the stream
    /// cannot shift with a framework version.</summary>
    private float[] DrawUniforms(ReadOnlySpan<BarSeries> bars, int[] pass, int perSeries)
    {
        var u = new float[pass.Length * perSeries];
        for (var w = 0; w < pass.Length; w++)
        {
            var state = (ulong)Seed(bars[pass[w]]);
            for (var i = 0; i < perSeries; i++)
            {
                state += 0x9E3779B97F4A7C15UL;
                var z = state;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
                z ^= z >> 31;
                u[w * perSeries + i] = (float)((z >> 11) * (1.0 / 9007199254740992.0));
            }
        }
        return u;
    }

    /// <summary>Sample a token by inverse CDF against a pre-drawn uniform, making the draw
    /// independent of batch grouping. Distributionally identical to the reference; the RNG
    /// stream deliberately is not.</summary>
    private Tensor Pick(Tensor logits, float[] uniforms, int slot, int perSeries, int perRollout)
    {
        using var scope = NewDisposeScope();
        var probs = F.softmax(logits / Math.Max(Temperature, 1e-6f), -1);

        if (TopP < 1f)
        {
            var (sorted, indices) = probs.sort(dim: -1, descending: true);
            var cum = sorted.cumsum(-1);
            var keep = (cum - sorted).le(TopP);
            sorted = sorted * keep.to(sorted.dtype);
            probs = zeros_like(probs).scatter_(-1, indices, sorted);
        }

        probs = probs / probs.sum(-1, keepdim: true);
        var cdf = probs.cumsum(-1);

        var bn = (int)logits.shape[0];
        var rollouts = perSeries / perRollout;
        var u = new float[bn];
        for (var i = 0; i < bn; i++) u[i] = uniforms[i / rollouts * perSeries + i % rollouts * perRollout + slot];

        var idx = searchsorted(cdf, from_array(u, ScalarType.Float32).reshape(bn, 1).to(logits.device));
        return idx.clamp(0, cdf.shape[^1] - 1).MoveToOuterDisposeScope();
    }

    /// <summary>Linear interpolation between order statistics.</summary>
    private static double Quantile(double[] sorted, double p)
    {
        var at = p * (sorted.Length - 1);
        var lo = (int)at;
        return sorted[lo] + (at - lo) * (sorted[Math.Min(lo + 1, sorted.Length - 1)] - sorted[lo]);
    }

    /// <summary>Calendar features: minute, hour, weekday, day-of-month, month.
    /// <b>Weekday is Monday-zero</b>, as pandas. <see cref="DayOfWeek"/> is Sunday-zero;
    /// using it directly shifts every weekday embedding by one, silently.</summary>
    public static void WriteStamp(Span<float> dst, int row, long unixMs)
    {
        var t = DateTimeOffset.FromUnixTimeMilliseconds(unixMs).UtcDateTime;
        var o = row * 5;
        dst[o + 0] = t.Minute;
        dst[o + 1] = t.Hour;
        dst[o + 2] = ((int)t.DayOfWeek + 6) % 7;   // Sunday-zero -> Monday-zero
        dst[o + 3] = t.Day;
        dst[o + 4] = t.Month;
    }

    /// <summary>
    ///     FNV-1a over the bar's timestamp. Never carried between bars, so a sliding
    ///     pass and a one-shot pass agree.</summary>
    /// <remarks>
    ///     Deterministically seeded from the timestamp
    /// </remarks>
    public static long SeedFor(long closeTimeMs)
    {
        var hash = 0xcbf29ce484222325UL;
        for (var i = 0; i < 8; i++)
        {
            hash ^= (byte)(closeTimeMs >> (i * 8));
            hash *= 0x100000001b3UL;
        }
        return (long)(hash & 0x7FFFFFFFFFFFFFFFUL);
    }
}
