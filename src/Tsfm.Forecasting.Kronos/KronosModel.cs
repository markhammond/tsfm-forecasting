using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

using Tsfm.Forecasting;

namespace Tsfm.Forecasting.Kronos;

/// <summary>
/// The autoregressive model over subtoken pairs. The two decode passes differ in cost:
/// <see cref="DecodeS1"/> traverses the full stack, <see cref="DecodeS2"/> reuses its
/// hidden states for one cross-attention and a projection.
/// </summary>
public sealed class KronosModel : nn.Module
{
    private readonly HierarchicalEmbedding embedding;
    private readonly TemporalEmbedding time_emb;
    private readonly ModuleList<KronosTransformerBlock> transformer;
    private readonly RmsNorm norm;
    private readonly DualHead head;
    private readonly DependencyAwareLayer dep_layer;

    public KronosModel(long s1Bits, long s2Bits, long dModel, long nHeads, long ffDim, long nLayers)
        : base(nameof(KronosModel))
    {
        embedding = new HierarchicalEmbedding(s1Bits, s2Bits, dModel);
        time_emb = new TemporalEmbedding(dModel);
        transformer = nn.ModuleList(Enumerable.Range(0, (int)nLayers)
            .Select(_ => new KronosTransformerBlock(dModel, nHeads, ffDim)).ToArray());
        norm = new RmsNorm(dModel);
        head = new DualHead(s1Bits, s2Bits, dModel);
        dep_layer = new DependencyAwareLayer(dModel, nHeads: 4);
        RegisterComponents();
    }

    /// <summary>Coarse-subtoken logits and the hidden states they came from; the fine
    /// head needs the states.</summary>
    public (Tensor logits, Tensor context) DecodeS1(Tensor s1Ids, Tensor s2Ids, Tensor stamp)
    {
        using var scope = NewDisposeScope();
        var x = embedding.forward(s1Ids, s2Ids) + time_emb.forward(stamp);
        foreach (var block in transformer) x = block.forward(x);
        x = norm.forward(x);
        return (head.forward(x).MoveToOuterDisposeScope(), x.MoveToOuterDisposeScope());
    }

    /// <summary>Fine-subtoken logits, conditioned on the sampled coarse token. The sibling
    /// query is the <b>raw, unscaled</b> s1 embedding, not the fused sequence embedding —
    /// a distinction the tensor names hide.</summary>
    public Tensor DecodeS2(Tensor context, Tensor s1Ids)
    {
        using var scope = NewDisposeScope();
        var sibling = embedding.EmbedS1Raw(s1Ids);
        var conditioned = dep_layer.forward(context, sibling);
        return head.CondForward(conditioned).MoveToOuterDisposeScope();
    }

    /// <summary>
    /// Continue every window by <paramref name="rollouts"/> paths of <paramref name="horizon"/>
    /// bars, through a key-value cache. The same recursion as stepping <see cref="DecodeS1"/> and
    /// <see cref="DecodeS2"/> over the growing sequence, less the work a new bar cannot change, so
    /// equal to it up to float32 rounding.
    /// </summary>
    /// <param name="s1Ids">Coarse context tokens, <c>[windows, context]</c>: one row per window,
    /// not per rollout.</param>
    /// <param name="s2Ids">Fine context tokens, likewise.</param>
    /// <param name="stamp">Calendar features over context and horizon,
    /// <c>[windows, context + horizon, 5]</c>.</param>
    /// <param name="horizon">Bars to add.</param>
    /// <param name="rollouts">Paths per window.</param>
    /// <param name="pick">Chooses one token per row from logits
    /// <c>[windows * rollouts, vocabulary]</c>. Its second argument numbers the choice within a
    /// rollout: <c>2 * step</c> for the coarse token, <c>2 * step + 1</c> for the fine.</param>
    /// <returns>Coarse and fine tokens, <c>[windows, rollouts, horizon]</c>.</returns>
    internal (Tensor s1, Tensor s2) Rollout(Tensor s1Ids, Tensor s2Ids, Tensor stamp,
        int horizon, int rollouts, Func<Tensor, int, Tensor> pick)
    {
        using var scope = NewDisposeScope();
        var (windows, context) = (s1Ids.shape[0], s1Ids.shape[1]);
        var layers = transformer.Select(_ => new AttentionCache(rollouts, horizon)).ToArray();
        using var states = new AttentionCache(rollouts, horizon);
        try
        {
            var x = embedding.forward(s1Ids, s2Ids) + time_emb.forward(stamp.narrow(1, 0, context));
            for (var i = 0; i < layers.Length; i++) x = transformer[i].Prefill(x, layers[i]);
            x = norm.forward(x);
            dep_layer.Prefill(x, states);

            // Each rollout's newest hidden state; all of a window's start from the anchor bar's.
            var last = x.narrow(1, context - 1, 1).unsqueeze(1).expand(windows, rollouts, 1, x.shape[2]).clone();
            var s1 = zeros([windows, rollouts, horizon], ScalarType.Int64, x.device);
            var s2 = zeros_like(s1);
            Tensor Choose(Tensor logits, int slot)
                => pick(logits.view(windows * rollouts, logits.shape[^1]), slot).view(windows, rollouts, 1);

            for (var step = 0; step < horizon; step++)
            {
                using var inner = NewDisposeScope();
                var a = Choose(head.forward(last), step * 2);
                var conditioned = dep_layer.Condition(last, embedding.EmbedS1Raw(a), states);
                var b = Choose(head.CondForward(conditioned), step * 2 + 1);
                s1.narrow(2, step, 1).copy_(a);
                s2.narrow(2, step, 1).copy_(b);
                if (step == horizon - 1) break;      // nothing reads the last bar's state

                var y = embedding.forward(a, b) + time_emb.forward(stamp.narrow(1, context + step, 1)).unsqueeze(1);
                for (var i = 0; i < layers.Length; i++) y = transformer[i].Extend(y, layers[i]);
                last.copy_(norm.forward(y));
                dep_layer.Append(last, states);
            }
            return (s1.MoveToOuterDisposeScope(), s2.MoveToOuterDisposeScope());
        }
        finally
        {
            foreach (var layer in layers) layer.Dispose();
        }
    }

    public void Load(Safetensors st)
    {
        embedding.Load(st, "embedding");
        time_emb.Load(st, "time_emb");
        norm.weight.set_(st.Get("norm.weight"));
        head.Load(st, "head");
        dep_layer.Load(st, "dep_layer");
        for (var i = 0; i < transformer.Count; i++) transformer[i].Load(st, $"transformer.{i}");
    }

    public static KronosModel FromCheckpoint(ICheckpoint checkpoint, Device device)
    {
        var cfg = System.Text.Json.JsonDocument.Parse(checkpoint.ModelConfigJson).RootElement;
        long G(string k) => cfg.GetProperty(k).GetInt64();
        using var stream = checkpoint.OpenModel();
        var st = Safetensors.Load(stream, $"{checkpoint.Name}/model");
        var model = new KronosModel(G("s1_bits"), G("s2_bits"), G("d_model"), G("n_heads"), G("ff_dim"), G("n_layers"));
        using (no_grad()) model.Load(st);
        model.to(device);
        model.eval();
        return model;
    }
}
