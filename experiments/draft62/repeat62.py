"""A model-independent proposal control for the signed CORE 62 runner.

This rule inspects prompt IDs only. It does not consume a model, scores,
chosen outputs, or the reference. Verification takes place in the program.
"""

PROMPT = [16, 11, 16, 11, 16, 11]  # "1,1,1," in the pinned Qwen tokenizer


def repeat_suffix(tokens, budget):
    """Repeat one period when two consecutive suffixes match."""
    for period in range(1, min(len(tokens) // 2, budget) + 1):
        if tokens[-2 * period : -period] == tokens[-period:]:
            return tokens[-period:]
    return []


def request():
    return PROMPT.copy(), repeat_suffix(PROMPT, 8 - len(PROMPT))
