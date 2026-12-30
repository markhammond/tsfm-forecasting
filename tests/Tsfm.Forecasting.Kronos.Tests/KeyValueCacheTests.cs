using System;
using Xunit;

using static TorchSharp.torch;

namespace Tsfm.Forecasting.Kronos.Tests;

/// <summary>
/// The cached decode against the full pass it replaces, on tiny random-init models, so it bites
/// without weights. Tokens are forced in the first two tests: a rollout then cannot diverge, and
/// what is compared is every step's arithmetic rather than the tokens it happened to select.
/// </summary>
public class KeyValueCacheTests
{
    private const int Windows = 3, Context = 20, S1Bits = 4, S2Bits = 5;

    private static KronosModel Model()
    {
        manual_seed(7);
        var model = new KronosModel(S1Bits, S2Bits, dModel: 32, nHeads: 4, ffDim: 48, nLayers: 3);
        model.eval();
        return model;
    }

    private static KronosTokenizerEncoder Tokenizer()
    {
        manual_seed(11);
        var tokenizer = new KronosTokenizerEncoder(
            dIn: 6, dModel: 32, nHeads: 4, ffDim: 48, nEncLayers: 3, S1Bits, S2Bits);
        tokenizer.eval();
        return tokenizer;
    }

    private static Tensor Tokens(int bits, params long[] shape) => randint(0, 1L << bits, shape, ScalarType.Int64);

    /// <summary>Largest difference, relative to the largest value.</summary>
    private static void Close(Tensor expected, Tensor actual, string what, double rel = 1e-5)
    {
        Assert.Equal(expected.shape, actual.shape);
        var worst = ((expected - actual).abs().max() / expected.abs().max()).item<float>();
        Assert.True(worst <= rel, $"{what}: off by {worst:E2} of the largest value");
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(1, 5)]
    [InlineData(7, 1)]
    [InlineData(7, 4)]
    public void EveryStepSeesTheLogitsOfTheFullPass(int horizon, int rollouts)
    {
        using var _ = no_grad();
        using var scope = NewDisposeScope();
        using var model = Model();
        var (s1, s2) = (Tokens(S1Bits, Windows, Context), Tokens(S2Bits, Windows, Context));
        var (a, b) = (Tokens(S1Bits, Windows, rollouts, horizon), Tokens(S2Bits, Windows, rollouts, horizon));
        var stamp = randint(1, 7, [Windows, Context + horizon, 5], ScalarType.Float32);

        var seen = new Tensor[2 * horizon];
        var (gotA, gotB) = model.Rollout(s1, s2, stamp, horizon, rollouts, (logits, slot) =>
        {
            seen[slot] = logits.clone().DetachFromDisposeScope();
            return (slot % 2 == 0 ? a : b).select(2, slot / 2).reshape(-1, 1);
        });
        Assert.True((gotA.eq(a).all() & gotB.eq(b).all()).item<bool>(), "tokens are not returned as chosen");

        // Every rollout as a row of its own, context and all, as the reference decodes it.
        Tensor PerRollout(Tensor context, Tensor added)
            => cat([context.repeat_interleave(rollouts, 0), added.reshape(-1, horizon)], dim: 1);
        var (pre, post, stamps) = (PerRollout(s1, a), PerRollout(s2, b), stamp.repeat_interleave(rollouts, 0));
        for (var step = 0; step < horizon; step++)
        {
            var len = Context + step;
            var (coarse, states) = model.DecodeS1(pre.narrow(1, 0, len), post.narrow(1, 0, len), stamps.narrow(1, 0, len));
            Close(coarse.select(1, len - 1), seen[2 * step], $"coarse logits, step {step}");
            var fine = model.DecodeS2(states, pre.narrow(1, len, 1));
            Close(fine.select(1, len - 1), seen[2 * step + 1], $"fine logits, step {step}");
        }
        foreach (var t in seen) t.Dispose();
    }

    [Theory]
    [InlineData(1, 5)]
    [InlineData(7, 4)]
    public void AddedBarsDecodeAsInTheWholeSequence(int horizon, int rollouts)
    {
        using var _ = no_grad();
        using var scope = NewDisposeScope();
        using var tokenizer = Tokenizer();
        var (s1, s2) = (Tokens(S1Bits, Windows, Context), Tokens(S2Bits, Windows, Context));
        var (a, b) = (Tokens(S1Bits, Windows, rollouts, horizon), Tokens(S2Bits, Windows, rollouts, horizon));

        Tensor PerRollout(Tensor context, Tensor added)
            => cat([context.repeat_interleave(rollouts, 0), added.reshape(-1, horizon)], dim: 1);
        var whole = tokenizer.Decode(PerRollout(s1, a), PerRollout(s2, b)).narrow(1, Context, horizon);

        Close(whole.reshape(Windows, rollouts, horizon, 6), tokenizer.DecodeAdded(s1, s2, a, b), "added bars");
    }

    /// <summary>The whole call both ways: same draws, same tokens, and so the same paths and
    /// quantiles to rounding. Three windows in passes of two leave a short final pass.</summary>
    [Theory]
    [InlineData(1f, 5)]
    [InlineData(1f, 1)]
    [InlineData(0f, 2)]
    public void ForecastsAgreeWithAndWithoutTheCache(float temperature, int rollouts)
    {
        const int horizon = 6;
        using var forecaster = new KronosForecaster(Tokenizer(), Model(), 64, new Device("cpu"))
            { Rollouts = rollouts, Temperature = temperature, TopP = 0.9f, MaxRowsPerPass = 2 };
        var ohlcva = new float[(Context + Windows) * BarSeries.Channels];
        var times = new long[Context + Windows];
        for (var i = 0; i < times.Length; i++)
        {
            for (var c = 0; c < 6; c++) ohlcva[i * 6 + c] = (c < 4 ? 100f : 900f) + 3f * MathF.Sin(i / 3f + c);
            times[i] = 1_772_000_000_000 + i * 300_000L;
        }
        var bars = new BarSeries[Windows];
        for (var w = 0; w < Windows; w++)
            bars[w] = new BarSeries(ohlcva.AsMemory(w * 6, Context * 6), times.AsMemory(w, Context));

        (float[] paths, double[] returns) Forecast(bool cached)
        {
            forecaster.KeyValueCache = cached;
            var o = (new float[Windows * rollouts * horizon * 6], new double[forecaster.BatchOutputLength(Windows, horizon)]);
            forecaster.SamplePaths(bars, horizon, o.Item1);
            forecaster.ForecastBatch(bars, horizon, o.Item2);
            return o;
        }

        Assert.True(forecaster.KeyValueCache, "the cache is the default");
        var (with, without) = (Forecast(true), Forecast(false));
        Close(tensor(without.paths), tensor(with.paths), "paths");
        Close(tensor(without.returns).@float(), tensor(with.returns).@float(), "returns", 1e-4);
    }
}
