import pytest

from head_jlens_tracing.inference import encode_prompt


class RecordingTokenizer:
    def apply_chat_template(self, messages, **options):
        self.options = options
        assert messages == [{"role": "user", "content": "question"}]
        return "formatted"

    def __call__(self, text, **options):
        return options


@pytest.mark.parametrize("style", ["qwen3", "chat", "completion"])
def test_prompt_protocol(style):
    tokenizer = RecordingTokenizer()
    text, options = encode_prompt(tokenizer, "question", style)
    if style == "completion":
        assert text == "question" and options["add_special_tokens"]
    else:
        assert text == "formatted" and not options["add_special_tokens"]
        assert tokenizer.options["add_generation_prompt"]
        assert tokenizer.options.get("enable_thinking") is (False if style == "qwen3" else None)
