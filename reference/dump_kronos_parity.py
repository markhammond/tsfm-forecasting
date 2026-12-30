"""Dump reference tensors so the .NET Kronos port can be compared with the original stage by stage.

Runs the published code (pinned below) on local checkpoints: tokenizer decode, both decoding steps, and
greedy forecasts of the whole pipeline.

    git clone https://github.com/shiyu-coder/Kronos && git -C Kronos checkout 67b630e67f6a18c9e9be918d9b4337c960db1e9a
    pip install torch safetensors numpy huggingface_hub einops pandas tqdm
    PYTHONPATH=Kronos python reference/dump_kronos_parity.py <model dir> <tokenizer dir> <prefix> [<ohlcva.f32> <times.i64>]

It uses synthetic bars unless given raw little-endian ones: open, high, low, close, volume, amount, and close
times in Unix milliseconds. For tests/Tsfm.Forecasting.Kronos.Parity it writes <prefix>.safetensors
(KRONOS_FIXTURE) and <prefix>-engine.safetensors (KRONOS_ENGINE_FIXTURE). <prefix>-paths.safetensors holds
eight bars ahead over a market that closes, at the bars' own times; the harness does not read it yet.
"""

import sys

import numpy as np
import pandas as pd
import torch
from model import Kronos, KronosPredictor, KronosTokenizer
from model.kronos import calc_time_stamps
from safetensors.torch import save_file

K, H, COLS = 384, 8, ["open", "high", "low", "close", "volume", "amount"]


def synthetic(n: int, seed: int) -> np.ndarray:
    g = np.random.default_rng(seed)
    close = 60000 * np.exp(np.cumsum(0.0015 * g.standard_t(4, n)))
    open_ = np.concatenate([[60000.0], close[:-1]])
    high = np.maximum(open_, close) * (1 + 0.001 * g.exponential(size=n))
    low = np.minimum(open_, close) * (1 - 0.001 * g.exponential(size=n))
    volume = 1000 * np.exp(0.6 * g.standard_normal(n))
    bars = np.stack([open_, high, low, close, volume, volume * (open_ + high + low + close) / 4], 1)
    return bars.astype(np.float32)


def session(n: int) -> np.ndarray:
    """Five-minute closes of a market open 9:30 to 16:00 on weekdays."""
    days = pd.bdate_range("2026-03-02", periods=n // 78 + 2)
    return np.concatenate([(d + pd.Timedelta(hours=9, minutes=35) + pd.to_timedelta(5 * np.arange(78), "min"))
                          .as_unit("ms").asi8 for d in days])[:n]


def predict(p: KronosPredictor, windows, times, futures, h: int) -> np.ndarray:
    """The original predict_batch, greedy: a top_k of 1 leaves the sampler one token."""
    at = lambda t: pd.Series(pd.to_datetime(t, unit="ms"))
    out = p.predict_batch([pd.DataFrame(w, columns=COLS) for w in windows], [at(t) for t in times],
                          [at(t) for t in futures], h, T=1.0, top_k=1, top_p=1.0, sample_count=1, verbose=False)
    return np.stack([o.values for o in out]).astype(np.float32)


def main() -> None:
    model_dir, tokenizer_dir, prefix = sys.argv[1:4]
    torch.set_grad_enabled(False)
    tok, net = KronosTokenizer.from_pretrained(tokenizer_dir).eval(), Kronos.from_pretrained(model_dir).eval()
    p = KronosPredictor(net, tok, device="cpu", max_context=512)

    n = 520
    if len(sys.argv) > 4:
        bars = np.fromfile(sys.argv[4], "<f4").reshape(-1, 6)[-n:]
        times = np.fromfile(sys.argv[5], "<i8")[-n:]
    else:
        bars, times = synthetic(n, 1), 1_767_225_600_000 + 300_000 * np.arange(n)

    # The networks, one stage at a time, on four windows' own tokens.
    w = [bars[i:i + K] for i in (0, 40, 80, 120)]
    x = torch.from_numpy(np.stack([np.clip((v - v.mean(0)) / (v.std(0) + 1e-5), -5, 5) for v in w]))
    stamp = torch.from_numpy(np.stack([calc_time_stamps(pd.Series(pd.to_datetime(times[i:i + K], unit="ms")))
                                       .values.astype(np.float32) for i in (0, 40, 80, 120)]))
    s1, s2 = tok.encode(x, half=True)
    logits, context = net.decode_s1(s1, s2, stamp)
    samp = logits[:, -1:].argmax(-1)
    out = {"s1": s1, "s2": s2, "stamp": stamp, "recon": tok.decode([s1, s2], half=True), "context": context,
           "s1_logits": logits, "samp": samp, "s2_logits": net.decode_s2(context, samp)}
    save_file({k: v.contiguous() for k, v in out.items()}, f"{prefix}.safetensors")

    # The whole pipeline, one bar ahead of every window.
    step = times[-1] - times[-2]
    at = range(n - K + 1)
    path = predict(p, [bars[i:i + K] for i in at], [times[i:i + K] for i in at],
                   [times[i + K - 1:i + K] + step for i in at], 1)
    lean = path[:, 0, 3].astype(np.float64) / bars[K - 1:, 3] - 1
    save_file({"ohlcva": torch.from_numpy(bars.copy()), "bar_time_ms": torch.from_numpy(times.copy()),
               "lean": torch.from_numpy(lean.astype(np.float32))}, f"{prefix}-engine.safetensors")

    # Eight bars ahead across closes and weekends.
    m = K + 24 * 13 + H
    bars, times = synthetic(m, 2), session(m)
    at = range(0, 24 * 13, 13)
    path = predict(p, [bars[i:i + K] for i in at], [times[i:i + K] for i in at], [times[i + K:i + K + H] for i in at], H)
    save_file({"ohlcva": torch.from_numpy(bars), "times": torch.from_numpy(times.copy()), "start": torch.tensor(list(at)),
               "path": torch.from_numpy(np.ascontiguousarray(path))}, f"{prefix}-paths.safetensors")
    print(f"  wrote {prefix}: {len(lean)} one-bar forecasts, {len(path)} paths of {H} bars")


if __name__ == "__main__":
    main()
