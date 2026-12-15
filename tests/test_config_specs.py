"""The config reader reproduces the hand-written specs and the checkpoints' parameter counts."""
import dataclasses

import pytest

from serveroofline import batch4_specs as b4, batch1_specs as cs, batch2_specs as rs
from serveroofline.config_specs import spec_from_config


def test_reproduces_qwen3_5_9b_exactly():
    s = spec_from_config(b4.saved("Qwen/Qwen3.5-9B")["config"], "Qwen3.5-9B")
    assert all(getattr(s, f.name) == getattr(cs.QWEN3_5_9B, f.name) for f in dataclasses.fields(s))


def test_reproduces_qwen3_8b_parameters():
    s = spec_from_config(b4.saved("Qwen/Qwen3-8B")["config"], "Qwen3-8B")
    assert s.total_params == rs.QWEN3_8B.total_params and s.kv_elems_per_token == rs.QWEN3_8B.kv_elems_per_token


# Text parameters: safetensors totals, and for Qwen3.8-27B the text tensors of its shard headers, without the vision
# tower (460,730,096) and the multi-token-prediction layers (424,699,392).
TEXT_PARAMS = {"granite42_8b": None, "olmo3_7b": None, "minicpm5_2b": None, "qwen38_27b": 26_895_998_464,
               "nemotron3_nano_4b": None}


@pytest.mark.parametrize("key", list(TEXT_PARAMS))
def test_batch4_parameters_match_checkpoints(key):
    expected = TEXT_PARAMS[key] or b4.saved(b4.MODELS[key][0])["safetensors_total"]
    assert abs(b4.spec(key).total_params / expected - 1) < 1e-3


def test_batch4_designs():
    assert b4.spec("olmo3_7b").sliding_layers == 24 and b4.spec("olmo3_7b").sliding_window == 4096
    assert b4.spec("olmo3_7b").n_kv_heads == b4.spec("olmo3_7b").n_heads == 32
    assert b4.spec("qwen38_27b").linear_layers == 48 and b4.spec("qwen38_27b").query_gate == 2
    assert b4.spec("granite42_8b").n_kv_heads == 8 and b4.spec("minicpm5_2b").n_kv_heads == 2


def test_nemotron_h_blocks_and_state():
    s = b4.spec("nemotron3_nano_4b")
    assert (s.attn_layers, s.mamba_layers, s.dense_layers, s.layers) == (4, 21, 17, 42)
    assert s.layers - s.linear_layers == 4 and s.kv_elems_per_token == 4 * 2 * 8 * 128
    # vLLM 0.32.0, MambaStateShapeCalculator.mamba2_state_shape at one GPU: the convolution state is
    # (conv_kernel - 1, intermediate + 2 x n_groups x state) = (3, 7680 + 2 x 8 x 128), the temporal state
    # (heads, head_dim, state) = (96, 80, 128), in float32 for Nemotron-H.
    conv, temporal = 3 * (7680 + 2 * 8 * 128), 96 * 80 * 128
    assert s.state_bytes(4.0) == 21 * (temporal * 4 + conv * 2)


def test_unmodelled_designs_raise():
    with pytest.raises(NotImplementedError):
        spec_from_config({"architectures": ["Phi3ForCausalLM"]}, "Phi-4")
