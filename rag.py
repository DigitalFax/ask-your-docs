"""Split documents into passages and find the ones closest to a question.

Nothing in this file talks to the internet, so it can be tested for free.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# A section longer than this is split into several passages.
MAX_WORDS = 150
# How many passages are handed to the model for each question.
TOP_K = 4


@dataclass
class Passage:
    document: str  # the document's title, e.g. "Customer FAQ"
    section: str  # the heading the text sits under
    text: str


def split_document(markdown: str, max_words: int = MAX_WORDS) -> list[Passage]:
    """Split one Markdown document at its "## " headings.

    Long sections are split again between paragraphs. A single paragraph is
    never cut in half, so tables and sentences stay whole.
    """
    title = "Untitled document"
    sections = [("Introduction", [])]
    for line in markdown.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            sections.append((line[3:].strip(), []))
        else:
            sections[-1][1].append(line)

    passages = []
    for heading, lines in sections:
        paragraphs = [p.strip() for p in "\n".join(lines).split("\n\n") if p.strip()]
        # Skip the italic "this is a fictional sample" note under each title.
        paragraphs = [p for p in paragraphs if not (p.startswith("*") and p.endswith("*"))]

        current, words = [], 0
        for paragraph in paragraphs:
            length = len(paragraph.split())
            if current and words + length > max_words:
                passages.append(Passage(title, heading, "\n\n".join(current)))
                current, words = [], 0
            current.append(paragraph)
            words += length
        if current:
            passages.append(Passage(title, heading, "\n\n".join(current)))
    return passages


def load_passages(folder: Path) -> list[Passage]:
    """Read every .md file in the folder and split it into passages."""
    passages = []
    for path in sorted(folder.glob("*.md")):
        passages.extend(split_document(path.read_text(encoding="utf-8")))
    return passages


def top_matches(question_vector, passage_vectors, k: int = TOP_K) -> list[tuple[int, float]]:
    """Return (passage number, similarity score) for the k closest passages.

    Uses cosine similarity: 1.0 means pointing the same way, 0 means unrelated.
    """
    matrix = np.asarray(passage_vectors, dtype=float)
    query = np.asarray(question_vector, dtype=float)
    lengths = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    scores = matrix @ query / np.where(lengths == 0, 1, lengths)
    best = np.argsort(-scores, kind="stable")[:k]
    return [(int(i), float(scores[i])) for i in best]
