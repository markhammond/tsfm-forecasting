namespace Tsfm.Forecasting.Kronos.Weights;

/// <summary>
/// Kronos-mini (4.1M parameters) with Kronos-Tokenizer-2k. 2048-token context, though a consumer capped below that gains nothing from the extra reach.
///
/// <para>Pinned revisions: model <c>f4e68697d9d5aed55cef5c96aabc3376bcad9f81</c>, tokenizer <c>26966d0035065a0cae0ebad7af8ece35bc1fb51c</c>. They are
/// embedded rather than fetched, so the weights a build was compiled against cannot
/// drift underneath it — which matters wherever a published result is content-addressed
/// over the code but not over the model that produced it.</para>
/// </summary>
public static class KronosMini
{
    public static readonly KronosWeights Instance = new(
        new EmbeddedWeights(typeof(KronosMini).Assembly, "NeoQuasar--Kronos-mini@f4e68697d9d5aed55cef5c96aabc3376bcad9f81",
            "kronos.model", "kronos.model.config"),
        new EmbeddedWeights(typeof(KronosMini).Assembly, "NeoQuasar--Kronos-Tokenizer-2k@26966d0035065a0cae0ebad7af8ece35bc1fb51c",
            "kronos.tokenizer", "kronos.tokenizer.config"),
        MaxContext: 2048);
}
