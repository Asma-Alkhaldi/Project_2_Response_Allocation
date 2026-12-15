"""Binary reward for GSM8K.

The ground truth is the number after '####'. The prediction is the last \\boxed{...} in the
response; if there is none we fall back to "answer is ..." and then to the last number.
Numbers are normalised ($, commas, %, \\frac) and compared as fractions.
For truncated responses (no EOS) only a complete \\boxed{} answer is accepted.
"""
from __future__ import annotations

import re
from fractions import Fraction

_NUM = r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+"


def _last_boxed(text: str) -> str | None:
    """Return the content of the last \\boxed{...}, handling nested braces."""
    idx = text.rfind("\\boxed")
    if idx < 0:
        idx = text.rfind("\\fbox")
        if idx < 0:
            return None
    i = text.find("{", idx)
    if i < 0:
        return None
    depth, j = 0, i
    while j < len(text):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
        j += 1
    return None  # unbalanced (e.g. truncated)


def parse_number(s: str | None) -> Fraction | None:
    if s is None:
        return None
    t = s.strip()
    t = t.replace("\\!", "").replace("\\,", "").replace("\\ ", "").replace("\\$", "").replace("$", "")
    t = re.sub(r"\\text\{[^}]*\}", "", t)
    t = re.sub(r"\\(?:mathrm|textbf|mathbf)\{([^}]*)\}", r"\1", t)
    t = t.replace("\\%", "").replace("%", "").replace("dfrac", "frac")
    m = re.fullmatch(r"\s*(-?)\\frac\{\s*(-?[\d,.]+)\s*\}\{\s*(-?[\d,.]+)\s*\}\s*", t)
    if m:
        try:
            v = Fraction(m.group(2).replace(",", "")) / Fraction(m.group(3).replace(",", ""))
            return -v if m.group(1) else v
        except (ValueError, ZeroDivisionError):
            return None
    m = re.fullmatch(r"\s*(-?\d+)\s*/\s*(\d+)\s*", t)
    if m:
        try:
            return Fraction(int(m.group(1)), int(m.group(2)))
        except ZeroDivisionError:
            return None
    nums = re.findall(_NUM, t)
    if len(nums) == 0:
        return None
    # If the box contains several numbers (e.g. "x = 5"), take the last one.
    try:
        return Fraction(nums[-1].replace(",", ""))
    except ValueError:
        return None


def extract_ground_truth(answer_field: str) -> Fraction:
    gt = answer_field.split("####")[-1].strip()
    v = parse_number(gt)
    assert v is not None, f"cannot parse ground truth {gt!r}"
    return v


def extract_prediction(response: str) -> tuple[Fraction | None, str, str | None]:
    """Returns (value, method, raw_string)."""
    boxed = _last_boxed(response)
    if boxed is not None:
        return parse_number(boxed), "boxed", boxed
    m = list(re.finditer(r"(?:answer is|Answer:|answer:)\s*\$?\s*(" + _NUM + ")", response))
    if m:
        raw = m[-1].group(1)
        return parse_number(raw), "answer_phrase", raw
    nums = re.findall(_NUM, response)
    if nums:
        return parse_number(nums[-1]), "last_number", nums[-1]
    return None, "none", None


def score_response(response: str, answer_field: str, truncated: bool = False) -> dict:
    """If truncated, the fallbacks are disabled: on a cut-off response they tend to pick up
    intermediate numbers (20 of 110 cases when we checked by hand)."""
    gt = extract_ground_truth(answer_field)
    pred, method, raw = extract_prediction(response)
    if truncated and method != "boxed":
        pred, method = None, method + "_truncated_disallowed"
    correct = pred is not None and abs(float(pred - gt)) < 1e-6
    return dict(
        ground_truth=str(gt),
        extracted_answer=None if pred is None else str(pred),
        extracted_raw=raw,
        extraction_method=method,
        extraction_failed=pred is None,
        reward=int(correct),
    )


if __name__ == "__main__":
    cases = [
        ("so the answer is \\boxed{18}.", "#### 18", 1),
        ("\\boxed{1,000}", "#### 1000", 1),
        ("\\boxed{\\$18.00}", "#### 18", 1),
        ("\\boxed{-3}", "#### -3", 1),
        ("\\boxed{\\frac{3}{4}}", "#### 0.75", 1),
        ("\\boxed{17}", "#### 18", 0),
        ("The answer is 42", "#### 42", 1),
        ("I think 5 then 7", "#### 7", 1),
        ("no numbers", "#### 7", 0),
        ("\\boxed{18 \\text{ dollars}}", "#### 18", 1),
        ("\\boxed{25\\%}", "#### 25", 1),
        ("\\boxed{x = 12}", "#### 12", 1),
        ("first \\boxed{3} then corrected \\boxed{4}", "#### 4", 1),
        ("\\boxed{1", "#### 1", 1),  # unbalanced -> fallback last number
    ]
    for resp, ans, want in cases:
        got = score_response(resp, ans)["reward"]
        assert got == want, (resp, ans, got)
    assert score_response("... so 12 = 6 + 6 and then", "#### 12", truncated=True)["reward"] == 0
    assert score_response("... \\boxed{12} and then", "#### 12", truncated=True)["reward"] == 1
    print(f"all {len(cases)} verifier cases ok")
