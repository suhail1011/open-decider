"""End-to-end tests with a tiny random encoder and synthetic tasks (offline)."""

import numpy as np
import pytest
import torch

from open_decider.adapters.base import CachedDecider
from open_decider.data.synthetic import make_synthetic, make_tiny_encoder, make_tiny_tokenizer
from open_decider.evaluate import evaluate, summary_table
from open_decider.model import TypedDecider, encode_batch
from open_decider.schema import Option, Prediction, TypedItem
from open_decider.train import TrainConfig, batch_loss, predict, split_by_seqs, train


def test_schema_validation():
    with pytest.raises(ValueError):
        TypedItem(id="x", task="t", type="choice", state="s", question="q", options=[Option(name="a")], gold=0)
    with pytest.raises(ValueError):
        TypedItem(id="x", task="t", type="score", state="s", question="q", score_range=(0, 5), gold=7)
    with pytest.raises(ValueError):
        TypedItem(id="x", task="t", type="noul", state="s", question="q", gold=2)


def test_forward_shapes_ragged_choice():
    tok = make_tiny_tokenizer()
    model = TypedDecider(make_tiny_encoder(len(tok))).eval()
    a = TypedItem(id="a", task="t", type="choice", state="red cat", question="which color", options=[Option(name="red"), Option(name="blue")], gold=0)
    b = TypedItem(id="b", task="t", type="choice", state="blue dog", question="which color",
                  options=[Option(name=c) for c in ["red", "blue", "green"]], gold=1)
    out = model(encode_batch(tok, [a, b]))
    assert [o.shape[0] for o in out] == [2, 3]


@pytest.fixture(scope="module")
def trained():
    tok = make_tiny_tokenizer()
    model = TypedDecider(make_tiny_encoder(len(tok), seed=0))
    train_items = make_synthetic(400, noise=0.1, seed=0)
    hist = train(model, tok, train_items, TrainConfig(epochs=4, batch_size=32, lr=2e-3, head_lr=2e-3, log_every=0), device="cpu")
    return model, tok, hist


def test_choice_head_can_overfit_small_batch():
    # A random tiny encoder needs ~1k steps to learn option matching from scratch
    # (pretrained encoders already can); overfitting 16 items checks the choice
    # path end to end - pairing, ragged softmax, loss and gradients - in seconds.
    tok = make_tiny_tokenizer()
    model = TypedDecider(make_tiny_encoder(len(tok), seed=0), dropout=0.0)
    for mod in model.modules():  # no encoder dropout either: memorisation should be deterministic
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    items = make_synthetic(16, noise=0.0, seed=0, tasks=["syn_color"])
    # 64 option sequences, so the default max_seqs=32 also exercises micro-batching here
    cfg = TrainConfig(epochs=300, batch_size=16, lr=2e-3, head_lr=2e-3, warmup_ratio=0.0, log_every=0)
    hist = train(model, tok, items, cfg, device="cpu")
    preds = predict(model, tok, items, device="cpu")
    assert hist[-1] < 0.6 * hist[0]
    assert np.mean([np.argmax(p.probs) == it.gold for p, it in zip(preds, items)]) == 1.0


def test_training_outputs_are_valid(trained):
    model, tok, hist = trained
    assert np.mean(hist[-10:]) < np.mean(hist[:10])
    test = make_synthetic(150, noise=0.0, seed=2)
    preds = {p.id: p for p in predict(model, tok, test, device="cpu")}
    choice = [it for it in test if it.type == "choice"]
    assert all(sum(preds[it.id].probs) == pytest.approx(1.0, abs=1e-5) for it in choice)
    noul = [it for it in test if it.type == "noul"]
    assert all(0.0 <= preds[it.id].p_yes <= 1.0 for it in noul)
    score = [it for it in test if it.type == "score"]
    assert all(0.0 <= preds[it.id].score <= 10.0 and preds[it.id].score_std > 0 for it in score)


def test_save_load_roundtrip(trained, tmp_path):
    model, tok, _ = trained
    items = make_synthetic(5, seed=3)
    before = predict(model, tok, items, device="cpu")
    model.save(tmp_path / "ckpt", tok)
    loaded, tok2 = TypedDecider.load(tmp_path / "ckpt")
    after = predict(loaded, tok2, items, device="cpu")
    for a, b in zip(before, after):
        if a.type == "choice":
            assert np.allclose(a.probs, b.probs, atol=1e-5)
        elif a.type == "noul":
            assert a.p_yes == pytest.approx(b.p_yes, abs=1e-5)
        else:
            assert a.score == pytest.approx(b.score, abs=1e-4)


class _Wrapped:
    def __init__(self, model, tok):
        self.model, self.tok, self.name, self.calls = model, tok, "tiny", 0

    def predict(self, items):
        self.calls += len(items)
        return predict(self.model, self.tok, items, device="cpu")


def test_evaluate_and_cache(trained, tmp_path):
    model, tok, _ = trained
    inner = _Wrapped(model, tok)
    dec = CachedDecider(inner, tmp_path / "cache.jsonl")
    calib, test = make_synthetic(80, seed=1), make_synthetic(80, seed=2)
    report, _ = evaluate(dec, test, calib, n_boot=50)
    assert set(report["tasks"]) == {"syn_color", "syn_number", "syn_apple"}
    assert "temperature" in report["tasks"]["syn_color"]
    assert "acc_at_calib_threshold" in report["tasks"]["syn_number"]
    assert "|" in summary_table(report)
    first = inner.calls
    evaluate(CachedDecider(inner, tmp_path / "cache.jsonl"), test, calib, n_boot=10)
    assert inner.calls == first  # second run served entirely from the cache


def test_labelprob_baseline_with_tiny_lm():
    from transformers import GPT2Config, GPT2LMHeadModel

    from open_decider.adapters.llm_labelprob import LabelProbLLM

    tok = make_tiny_tokenizer()
    torch.manual_seed(0)
    lm = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_embd=32, n_layer=1, n_head=2, n_positions=256))
    dec = LabelProbLLM("tiny", device="cpu", model=lm, tokenizer=tok)
    items = make_synthetic(3, seed=4)
    preds = dec.predict(items)
    for it, p in zip(items, preds):
        assert isinstance(p, Prediction)
        if it.type == "choice":
            assert sum(p.probs) == pytest.approx(1.0, abs=1e-6) and len(p.probs) == len(it.options)
        elif it.type == "noul":
            assert 0 < p.p_yes < 1
        else:
            assert 0 <= p.score <= 10


def test_split_by_seqs_respects_budget():
    items = [it for it in make_synthetic(60, seed=1) if it.type == "choice"][:10]
    chunks = split_by_seqs(items, 7)
    assert [it.id for c in chunks for it in c] == [it.id for it in items]
    assert all(sum(len(it.options) for it in c) <= 7 or len(c) == 1 for c in chunks)
    assert len(chunks) > 1


def test_microbatch_gradients_match_full_batch():
    tok = make_tiny_tokenizer()
    items = [it for it in make_synthetic(60, seed=2) if it.type == "choice"][:8]

    def grads(max_seqs):
        torch.manual_seed(0)
        model = TypedDecider(make_tiny_encoder(len(tok), seed=0)).eval()  # eval: no dropout noise
        for chunk in split_by_seqs(items, max_seqs):
            loss = batch_loss(model, chunk, encode_batch(tok, chunk), "ce") * (len(chunk) / len(items))
            loss.backward()
        return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])

    assert torch.allclose(grads(10_000), grads(5), atol=1e-5)


def test_score_std_floor_bounds_the_loss():
    from open_decider.model import MIN_SCORE_STD, score_loss

    tok = make_tiny_tokenizer()
    model = TypedDecider(make_tiny_encoder(len(tok))).eval()
    with torch.no_grad():
        model.score_head.bias[1] = -50.0  # push softplus to ~0: a collapsed std
    items = [it for it in make_synthetic(20, seed=3) if it.type == "score"][:4]
    mean, std = model(encode_batch(tok, items))
    assert torch.all(std >= MIN_SCORE_STD - 1e-6)
    worst = score_loss(torch.zeros(4), std, torch.ones(4))  # every prediction off by the full range
    assert worst.item() < 0.5 / MIN_SCORE_STD**2
