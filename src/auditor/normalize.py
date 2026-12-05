"""Text normalization with an offset map back to the raw text.

Steps (each keeps a per-char pointer to the raw string, so evidence spans stay valid):
  1. NFKC + casefold, char by char
  2. number words -> digits  ("nine eight" -> "9 8", light Hinglish: "ek", "teen", ...)
  3. join spelled-out runs of >= 5 single characters ("a b c p k 1 2 3 4 l" -> "abcpk1234l")
  4. join digit groups split by spaces / hyphens / commas ("9 8 7 6" -> "9876", "12,500" -> "12500")
"""
from __future__ import annotations

import re
import unicodedata

from .schema import Call, NormalizedCall, NormalizedTurn

NUMBER_WORDS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9",
    # Hinglish. "do" (2) and "char" (4) deliberately omitted: too ambiguous with English.
    "shunya": "0", "ek": "1", "teen": "3", "paanch": "5", "chhe": "6", "saat": "7", "aath": "8", "nau": "9",
}
_WORD_RE = re.compile(r"[a-z]+")
_JOINER = set(" -,")
_QUOTES = {"\u2019": "'", "\u2018": "'", "\u02bc": "'"}   # don’t -> don't, so negators tokenize

# A char with its raw [start, end) provenance.
_Chars = list[tuple[str, int, int]]


def _nfkc_fold(raw: str) -> _Chars:
    out: _Chars = []
    for i, ch in enumerate(raw):
        for c in unicodedata.normalize("NFKC", _QUOTES.get(ch, ch)).casefold():
            out.append((c, i, i + 1))
    return out


def _number_words(chars: _Chars) -> _Chars:
    s = "".join(c for c, _, _ in chars)
    out: _Chars = []
    pos = 0
    for m in _WORD_RE.finditer(s):
        out.extend(chars[pos:m.start()])
        digit = NUMBER_WORDS.get(m.group())
        if digit is None:
            out.extend(chars[m.start():m.end()])
        else:
            out.append((digit, chars[m.start()][1], chars[m.end() - 1][2]))
        pos = m.end()
    out.extend(chars[pos:])
    return out


_SPELLED_RUN = re.compile(r"(?<!\w)(?:\w ){4,}\w(?!\w)")


def _join_spelled(chars: _Chars) -> _Chars:
    """'a b c p k 1 2 3 4 l' -> 'abcpk1234l': a run of >= 5 single characters separated by single
    spaces is one spelled-out token (PANs, account numbers read letter by letter)."""
    s = "".join(c for c, _, _ in chars)
    drop: set[int] = set()
    for m in _SPELLED_RUN.finditer(s):
        drop.update(range(m.start() + 1, m.end(), 2))      # the spaces sit at every odd offset
    return [ch for i, ch in enumerate(chars) if i not in drop]


def _join_digits(chars: _Chars) -> _Chars:
    """Drop runs of joiner chars that sit between two digits."""
    out: _Chars = []
    i, n = 0, len(chars)
    while i < n:
        c = chars[i][0]
        if c in _JOINER and out and out[-1][0].isdigit():
            j = i
            while j < n and chars[j][0] in _JOINER:
                j += 1
            # at most 2 joiner chars ("9 - 8"), and must land on a digit
            if j < n and chars[j][0].isdigit() and (j - i) <= 3:
                i = j
                continue
        out.append(chars[i])
        i += 1
    return out


def normalize_text(raw: str) -> tuple[str, tuple[int, ...], tuple[int, ...]]:
    chars = _join_digits(_join_spelled(_number_words(_nfkc_fold(raw))))
    return (
        "".join(c for c, _, _ in chars),
        tuple(s for _, s, _ in chars),
        tuple(e for _, _, e in chars),
    )


def normalize_call(call: Call) -> NormalizedCall:
    turns = []
    for t in call.turns:
        norm, starts, ends = normalize_text(t.text)
        turns.append(NormalizedTurn(idx=t.idx, speaker=t.speaker, raw=t.text, norm=norm,
                                    norm_to_raw=starts, norm_to_raw_end=ends))
    return NormalizedCall(call=call, turns=tuple(turns))
