import pytest

from serveroofline.dsr1_recipes import settings


def row(run, hw, fw, prec="fp8", tp=8, isl=8192, osl=1024, conc=64):
    return {"run_url": f"https://github.com/x/actions/runs/{run}/attempts/1", "hardware": hw,
            "framework": fw, "precision": prec, "decode_tp": tp, "isl": isl, "osl": osl,
            "conc": conc}


def test_h200_sglang_cache_is_bf16_with_a_running_cap():
    s = settings(row("23552373331", "h200", "sglang"))
    assert (s.kv_bytes, s.mem_fraction, s.max_running, s.full_length) == (2.0, 0.82, 256, True)
    assert settings(row("23552373331", "h200", "sglang", isl=1024)).max_running == 512


def test_trt_uses_free_memory_fraction_and_full_length():
    s = settings(row("26016868638", "h200", "trt"))
    assert (s.mem_fraction, s.of_free, s.full_length) == (0.75, True, True)
    assert settings(row("21484110885", "b200", "trt", isl=1024, osl=8192, conc=256)).mem_fraction == 0.7
    assert settings(row("26016874169", "b200", "trt", tp=4)).mem_fraction == 0.75


def test_atom_admits_by_average_length():
    s = settings(row("26130617530", "mi355x", "atom"))
    assert (s.mem_fraction, s.full_length, s.max_running) == (0.9, False, 512)


def test_lengths_average_0_9_except_the_oldest_run():
    assert settings(row("23552373331", "b200", "sglang")).length_scale == pytest.approx(0.9)
    assert settings(row("20216754736", "h200", "trt")).length_scale == 1.0


def test_logged_capacity_replaces_the_formula():
    assert settings(row("39260981870", "h200", "sglang")).log_tokens == 510407
    assert settings(row("23552373331", "h200", "sglang")).log_tokens is None
