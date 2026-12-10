"""Numeric GSM8K scoring shared by training and evaluation."""
import re
from fractions import Fraction


NUMBER = r"[-+]?(?:\d[\d,]*(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?(?:\s*/\s*[-+]?\d+(?:\.\d+)?)?"
HASH = re.compile(r"####\s*\$?\s*(" + NUMBER + r")")
BOX = re.compile(r"\\boxed\{([^{}]+)\}")
ANSWER = re.compile(
    r"(?:final answer(?:\s+is)?|the answer is|answer\s*:|答案是|答案为|答案：)"
    r"\s*:?\s*\$?\s*(" + NUMBER + r")",
    re.IGNORECASE,
)
CANDIDATE = re.compile(r"-?[$0-9.,]{2,}|-?[0-9]+")
OVERRUN = re.compile(r"####\s*\$?\s*[-+]?\d+(?:[,.]\d+)*")


def number(text):
    text = text.strip().replace(",", "").replace("−", "-")
    if not re.fullmatch(NUMBER, text):
        return None
    try:
        parts = text.split("/")
        return Fraction(parts[0].strip()) / Fraction(parts[1].strip()) if len(parts) == 2 else Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None


def gold_answer(text):
    return HASH.findall(text)[-1]


def answer_region(tokenizer, tokens):
    opening = tokenizer.convert_tokens_to_ids("<think>")
    closing = tokenizer.convert_tokens_to_ids("</think>")
    if closing is not None and closing in tokens:
        tokens = tokens[len(tokens) - tokens[::-1].index(closing):]
    elif opening is not None and opening in tokens:
        return ""
    return tokenizer.decode(tokens, skip_special_tokens=True).strip()


def numeric_label(text, gold, stopped):
    if stopped:
        candidates = CANDIDATE.findall(text)
        answer = next((x for x in reversed(candidates) if re.search(r"[0-9]", x)), "")
        answer = answer.strip().replace("$", "").replace(",", "").removesuffix(".")
    else:
        cleaned = text.replace("−", "-").replace("**", "").replace(chr(96), "")
        marked = HASH.findall(cleaned) or BOX.findall(cleaned) or ANSWER.findall(cleaned)
        answer = marked[-1].strip().strip("$") if marked else ""
    predicted = number(answer)
    return answer or None, int(predicted is not None and predicted == number(gold))


def reward(tokenizer, tokens, gold, stopped):
    if not stopped:
        return 0
    text = answer_region(tokenizer, tokens)
    _, correct = numeric_label(text, gold, stopped=True)
    marked = OVERRUN.search(text)
    overrun = bool(marked and len(tokenizer.encode(text[marked.end():], add_special_tokens=False)) > 128)
    return int(correct and not overrun)
