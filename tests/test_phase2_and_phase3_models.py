"""Unit tests for Phase 2 GraphStaticNumeralDiscriminator and Phase 3 UnifiedSlowFastConformerCTC."""

import numpy as np
import pytest
import torch

from models.ctc_beam_decoder import (
    ctc_prefix_beam_search,
    edit_distance,
    greedy_ctc_decode,
    sequence_error_rate,
)
from models.graph_static_numeral import (
    GraphStaticNumeralDiscriminator,
    build_twin_lookup_tensor,
    twin_hard_negative_margin_loss,
)
from models.unified_conformer_ctc import UnifiedSlowFastConformerCTC


def test_phase2_graph_static_numeral_model_and_twin_loss():
    model = GraphStaticNumeralDiscriminator()
    n_params = sum(p.numel() for p in model.parameters())
    assert 200_000 <= n_params <= 1_500_000

    x = torch.randn(8, 648, requires_grad=True)
    z36, dom, val, emb = model.forward_all(x)
    assert z36.shape == (8, 36)
    assert dom.shape == (8, 2)
    assert val.shape == (8,)
    assert emb.shape == (8, 256)

    twin_mask = build_twin_lookup_tensor()
    targets = torch.tensor([11, 33, 14, 26, 21, 28, 22, 29])  # L, 7, O, 0, V, 2, W, 3
    loss = torch.nn.functional.cross_entropy(z36, targets) + twin_hard_negative_margin_loss(z36, targets, twin_mask)
    loss.backward()
    assert x.grad is not None and torch.all(torch.isfinite(x.grad))


def test_phase3_slowfast_conformer_ctc_causality_and_param_budget():
    model = UnifiedSlowFastConformerCTC(vocab_size=88, causal=True)
    n_params = sum(p.numel() for p in model.parameters())
    assert 2_500_000 <= n_params <= 5_200_000, f"Expected 3-5M budget, got {n_params}"

    model.eval()
    x_a = torch.randn(2, 24, 648)
    x_b = x_a.clone()
    x_b[:, 12:, :] = torch.randn(2, 12, 648) * 5.0  # Perturb strictly future frames >= 12
    lengths = torch.tensor([24, 20])

    with torch.no_grad():
        ctc_a, st_a = model(x_a, lengths=lengths)
        ctc_b, st_b = model(x_b, lengths=lengths)
    assert ctc_a.shape == (2, 24, 88)
    assert st_a.shape == (2, 24, 3)
    # Causal guarantee: outputs on t < 12 must be identical even though t >= 12 changed drastically
    assert torch.allclose(ctc_a[:, :12], ctc_b[:, :12], atol=1e-4)
    assert torch.allclose(st_a[:, :12], st_b[:, :12], atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for RTX 3050 fp16 check")
def test_phase3_rtx3050_amp_fp16_vram_budget():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = UnifiedSlowFastConformerCTC(vocab_size=88).cuda()
    x = torch.randn(16, 120, 648, device="cuda")
    lengths = torch.full((16,), 120, device="cuda", dtype=torch.long)
    targets = torch.randint(1, 88, (16, 6), device="cuda", dtype=torch.long)
    target_lengths = torch.full((16,), 6, device="cuda", dtype=torch.long)

    with torch.amp.autocast("cuda"):
        ctc_logits, st_logits = model(x, lengths=lengths)
        log_probs = ctc_logits.float().log_softmax(dim=-1).transpose(0, 1)
        loss = torch.nn.functional.ctc_loss(log_probs, targets, lengths, target_lengths, blank=0, zero_infinity=True)
        loss = loss + torch.nn.functional.cross_entropy(st_logits.reshape(-1, 3), torch.ones(16 * 120, device="cuda", dtype=torch.long))
    loss.backward()
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    assert peak_gb < 2.0, f"Exceeded RTX 3050 safe training peak VRAM: {peak_gb:.2f} GB"


def test_ctc_beam_decoder_repeated_letters_and_ser():
    vocab = ["<blank>", "H", "E", "L", "O", "hello", "7"]
    # Emit H - E - L - <blank> - L - O (tests double-L preservation!)
    seq_ids = [1, 1, 2, 0, 3, 3, 0, 3, 4, 4]
    logits = np.full((len(seq_ids), len(vocab)), -8.0, dtype=np.float32)
    for t, cid in enumerate(seq_ids):
        logits[t, cid] = 2.0
    # Convert to valid log-softmax
    logits -= np.log(np.sum(np.exp(logits), axis=-1, keepdims=True))

    greedy = greedy_ctc_decode(logits, vocab, blank_id=0)
    beam, lp = ctc_prefix_beam_search(logits, vocab, beam_width=6, blank_id=0)
    assert greedy == ["H", "E", "L", "L", "O"]
    assert beam == ["H", "E", "L", "L", "O"]
    assert lp < 0.0

    assert edit_distance(["A", "B", "C"], ["A", "7", "C"]) == 1
    assert abs(sequence_error_rate([["bird", "7"], ["L"]], [["bird", "7", "O"], ["L"]]) - (1.0 / 4.0)) < 1e-6
