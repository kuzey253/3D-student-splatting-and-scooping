"""Spike clipping in AdamSGHMC (--adam_clip): off = unchanged, on = per-element clipping to c x past non-zero RMS."""
import torch

from utils.sghmc import AdamSGHMC


def _run(clip, grads, name="f_dc"):
    p = torch.nn.Parameter(torch.zeros(len(grads[0]), dtype=torch.float64))
    opt = AdamSGHMC([{"params": [p], "lr": 0.01, "name": name}], clip=clip)
    for g in grads:
        p.grad = torch.tensor(g, dtype=torch.float64)
        opt.step()
    return p.detach().clone(), opt.state[p]


def test_off_is_unchanged():
    grads = [[1.0, -2.0, 0.0]] * 5 + [[100.0, 0.0, 3.0]]
    p0, s0 = _run(0.0, grads)
    p_ref, _ = _run(0.0, grads)
    assert torch.equal(p0, p_ref) and "nz_sq" not in s0


def test_spike_is_clipped_after_warmup():
    grads = [[1.0, 0.0]] * 20 + [[1000.0, 0.0]]
    _, s_off = _run(0.0, grads)
    _, s_on = _run(3.0, grads)
    # the spike enters Adam's second moment at most as (3 x RMS)^2 = 9 instead of 1e6
    assert s_on["exp_avg_sq"][0] < 0.05 and s_off["exp_avg_sq"][0] > 900
    assert s_on["nz_n"].tolist() == [21.0, 0.0]


def test_no_clipping_before_ten_nonzero_steps():
    grads = [[1.0]] * 5 + [[1000.0]]
    _, s_off = _run(0.0, grads)
    _, s_on = _run(3.0, grads)
    assert torch.allclose(s_on["exp_avg_sq"], s_off["exp_avg_sq"])
