"""Code-aware tokenizer for BM25.

Identifiers matter for exact-match retrieval, so we split not only on
punctuation but also across camelCase and snake_case boundaries AND keep the
whole identifier, a query for "user" should hit `getUserName`, and a query for
`getUserName` should still hit it exactly.
"""

from __future__ import annotations

import re

_WORD = re.compile(r"[A-Za-z0-9_]+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for word in _WORD.findall(text.lower() if False else text):
        lw = word.lower()
        tokens.append(lw)
        for piece in word.split("_"):
            if piece and piece.lower() != lw:
                tokens.append(piece.lower())
        for sub in _CAMEL.findall(word):
            sl = sub.lower()
            if sl and sl != lw:
                tokens.append(sl)
    return tokens
