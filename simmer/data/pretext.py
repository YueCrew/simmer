from __future__ import annotations

import re


def pre_text(text: str) -> str:
    """Normalize a caption: lower case, without punctuation or repeated spaces."""
    text = re.sub(r"[,.'!?\"()*#:;~]", "", text.lower())
    text = text.replace("-", " ").replace("/", " ").replace("<person>", "person")
    return re.sub(r"\s{2,}", " ", text).rstrip("\n").strip(" ")
