from math_training.tokenization import collate_rows, tokenize_sft


class Tokenizer:
    pad_token_id = 9

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        return [1, 2, 3] if add_generation_prompt else [1, 2, 3, 8, 9]


def test_assistant_mask_keeps_real_eos():
    result = tokenize_sft({"question": "q", "response": "a"}, Tokenizer(), 16)
    assert result["labels"] == [-100, -100, -100, 8, 9]
    short = {"input_ids": [1, 8], "attention_mask": [1, 1], "labels": [-100, 8]}
    padded = collate_rows([result, short], pad_token_id=9)
    assert padded["labels"][0][-1] == 9
    assert padded["labels"][1][-1] == -100
    assert padded["attention_mask"][1][-1] == 0


def test_drops_overlength_response_instead_of_losing_answer():
    assert tokenize_sft({"question": "q", "response": "a"}, Tokenizer(), 4) is None
