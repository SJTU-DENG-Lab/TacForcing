import numpy as np
import sentencepiece

from tacforcing.config import TOKEN_LENGTH


class Inputs:
    def __init__(self, tokenizer, stats):
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer))
        self.stats = stats

    def __call__(self, head, wrist, state, instruction):
        state = self.stats["state"].normalize(state)
        bins = np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1]) - 1
        text = instruction.strip().replace("_", " ").replace("\n", " ")
        digits = " ".join(map(str, bins))
        prompt = f"Task: {text}, State: {digits};\nAction: "
        ids = self.tokenizer.encode(prompt, add_bos=True)[:TOKEN_LENGTH]
        tokens = np.zeros(TOKEN_LENGTH, dtype=np.int32)
        tokens[: len(ids)] = ids
        has_wrist = wrist is not None
        if not has_wrist:
            wrist = np.zeros_like(head)
        return {
            "images": np.stack([head, wrist, np.zeros_like(head)]),
            "views": np.array([True, has_wrist, False]),
            "tokens": tokens,
            "token_mask": np.arange(TOKEN_LENGTH) < len(ids),
        }
