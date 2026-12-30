namespace Tsfm.Forecasting.Kronos;

/// <summary>
/// A Kronos checkpoint. Model and tokenizer are not independently valid — a decoder is trained
/// against one codebook, and mixing them yields plausible numbers from meaningless tokens — so
/// they are supplied together.
/// </summary>
/// <param name="Model">The decoder's weights.</param>
/// <param name="Tokenizer">Those of the tokenizer it was trained with.</param>
/// <param name="MaxContext">Longest context the decoder can attend over, in bars. The published
/// config does not state it: 512 for Kronos-small and Kronos-base, 2048 for Kronos-mini.</param>
public sealed record KronosWeights(IModelWeights Model, IModelWeights Tokenizer, int MaxContext);
