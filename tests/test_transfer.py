import torch
from transformers import LlamaConfig, LlamaForCausalLM

from head_jlens_tracing.experiments.pipeline import parse
from head_jlens_tracing.experiments.transfer import capture, patch


def test_generated_answer_parser():
    assert parse("The answer is Red.", ["red", "blue"]) == "red"
    assert parse("red or blue", ["red", "blue"]) is None
    assert parse("", ["red", "blue"]) is None


def test_llama_patch_and_zero_control():
    torch.manual_seed(7)
    model = LlamaForCausalLM(LlamaConfig(hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        vocab_size=32)).eval()
    ids = torch.tensor([[2, 8, 4, 9]])
    donor = torch.tensor([[2, 7, 4, 9]])
    with torch.inference_mode():
        baseline, logits = capture(model, ids, [1,3])
        other,_ = capture(model, donor, [1])
        block = model.model.layers[0]
        with patch(block, slice(0,8), 1, baseline[0][0,:8]):
            _, zero = capture(model, ids, [3])
        torch.testing.assert_close(logits, zero)
        with patch(block, slice(0,8), 1, other[0][0,:8]):
            moved,_ = capture(model, ids, [1,3])
        torch.testing.assert_close(moved[0][0,:8], other[0][0,:8])
        assert not torch.equal(moved[1][-1],baseline[1][-1])
