namespace Tsfm.Forecasting.Kronos.Weights;

/// <summary>
/// Kronos-small (24.7M parameters) with Kronos-Tokenizer-base. 512-token context.
///
/// <para>Pinned revisions: model <c>901c26c1332695a2a8f243eb2f37243a37bea320</c>, tokenizer <c>0e0117387f39004a9016484a186a908917e22426</c>. They are
/// embedded rather than fetched, so the weights a build was compiled against cannot
/// drift underneath it — which matters wherever a published result is content-addressed
/// over the code but not over the model that produced it.</para>
/// </summary>
public static class KronosSmall
{
    public static readonly KronosWeights Instance = new(
        new EmbeddedWeights(typeof(KronosSmall).Assembly, "NeoQuasar--Kronos-small@901c26c1332695a2a8f243eb2f37243a37bea320",
            "kronos.model", "kronos.model.config"),
        new EmbeddedWeights(typeof(KronosSmall).Assembly, "NeoQuasar--Kronos-Tokenizer-base@0e0117387f39004a9016484a186a908917e22426",
            "kronos.tokenizer", "kronos.tokenizer.config"),
        MaxContext: 512);
}
