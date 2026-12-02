import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from kv_lab import common_prefix_length, greedy_run, prefix_comparison


@pytest.fixture(scope="module")
def model():
    # Small local model: no network or pretrained weights are needed for tests.
    torch.manual_seed(4)
    config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=128)
    return LlamaForCausalLM(config).eval()


def test_cached_decoding_matches_full_replay(model):
    prompt = torch.tensor([[1, 9, 12, 15]])
    runs = {name: greedy_run(model, prompt, 4, name) for name in ("none", "dynamic", "static")}
    assert runs["none"].tokens == runs["dynamic"].tokens == runs["static"].tokens
    assert runs["none"].step_lengths == [4, 5, 6, 7]
    assert runs["dynamic"].step_lengths == runs["static"].step_lengths == [4, 1, 1, 1]
    assert runs["dynamic"].cache_length == runs["static"].cache_length == 7
    assert 0 < runs["dynamic"].cache_bytes < runs["static"].cache_bytes


def test_prefix_reuse_matches_fresh_forward(model):
    first = torch.tensor([[1, 3, 5, 7, 11]])
    second = torch.tensor([[1, 3, 5, 8, 12, 14]])
    common, rows = prefix_comparison(model, first, second)
    assert common == 3
    assert [row[3] for row in rows] == [2, 3]
    for difference, fresh, cached, _ in rows:
        assert difference < 1e-5
        assert fresh == cached


def test_prefix_requires_shared_start_and_nonempty_suffix(model):
    assert common_prefix_length([1, 2, 3], [1, 2, 4]) == 2
    with pytest.raises(ValueError, match="shared token prefix"):
        prefix_comparison(model, torch.tensor([[1, 2]]), torch.tensor([[3, 2]]))
    with pytest.raises(ValueError, match="nonempty endings"):
        prefix_comparison(model, torch.tensor([[1, 2]]), torch.tensor([[1, 2, 3]]))


def test_rejects_bad_steps_and_context(model):
    with pytest.raises(ValueError, match="at least 1"):
        greedy_run(model, torch.tensor([[1]]), 0, "dynamic")
    with pytest.raises(ValueError, match="exceeds model context"):
        greedy_run(model, torch.ones((1, 127), dtype=torch.long), 2, "static")
