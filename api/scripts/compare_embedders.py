"""Compare embedding models on a labelled set of questions (retrieval eval).

For every model: chunk the content exactly like indexing does, embed chunks and questions,
take the nearest chunks for each question and compare them with the labels. Like search, a question
only sees the translation in its own language (a Polish question reads cv.pl.md, not cv.md).

    uv run poe eval-retrieval                     # private set about the real content
    uv run poe eval-retrieval --dataset <file>    # another labelled set

Dataset format (YAML), see the public example evals/retrieval.example.yaml:
    questions:
      - question: "Can Jane work hybrid?"
        expected: ["about.md: What she is looking for"]  # "<file>: <last heading>"
      - question: "How much does Jane earn?"
        expected: []                                     # the answer is not in the content
"""

import argparse
import asyncio
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from app.config import REPO_ROOT, get_settings
from app.modules.embeddings import FastEmbedEmbedder
from app.modules.ingestion import Chunk, chunk_markdown, load_markdown_files
from app.modules.language import detect_language
from app.modules.retrieval import skipped_translations

DEFAULT_MODELS = [
    "google/embeddinggemma-300m",
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "intfloat/multilingual-e5-large",
]
# hit@k for these k (search returns the top 5 by default: retrieval.DEFAULT_LIMIT)
HIT_KS = (1, 3, 5, 8)


@dataclass(frozen=True)
class Question:
    text: str
    expected: frozenset[str]  # labels of the chunks that answer it; empty = no answer in content


@dataclass(frozen=True)
class LabelledChunk:
    path: str
    label: str  # "<file>: <last heading>", the same format the dataset uses
    chunk: Chunk


@dataclass(frozen=True)
class QuestionResult:
    question: Question
    ranking: list[tuple[str, float]]  # (label, cosine similarity), best first

    @property
    def first_hit_rank(self) -> int | None:
        """1-based rank of the first expected chunk, None if the question has no answer."""
        for rank, (label, _) in enumerate(self.ranking, start=1):
            if label in self.question.expected:
                return rank
        return None


def load_questions(path: Path) -> list[Question]:
    if not path.is_file():
        raise SystemExit(
            f"No eval questions at {path}. Write your own (it is git-ignored) or try the public "
            "example: CONTENT_DIR=<repo>/content.example uv run poe eval-retrieval "
            "--dataset ../evals/retrieval.example.yaml"
        )
    data = yaml.safe_load(path.read_text("utf-8"))
    return [
        Question(text=str(item["question"]), expected=frozenset(map(str, item["expected"])))
        for item in data["questions"]
    ]


def load_chunks(content_dir: Path) -> list[LabelledChunk]:
    chunks: list[LabelledChunk] = []
    for file in load_markdown_files(content_dir):
        for chunk in chunk_markdown(file.text):
            heading = chunk.heading_path[-1] if chunk.heading_path else "(no heading)"
            label = f"{file.path}: {heading}"
            chunks.append(LabelledChunk(path=file.path, label=label, chunk=chunk))
    return chunks


def check_labels(questions: list[Question], chunks: list[LabelledChunk]) -> None:
    """A typo in a label would silently count as a miss, so fail loudly instead."""
    known = {chunk.label for chunk in chunks}
    unknown = {label for question in questions for label in question.expected} - known
    if unknown:
        raise SystemExit(f"Labels that match no chunk: {sorted(unknown)}")


async def evaluate(
    model_name: str, questions: list[Question], chunks: list[LabelledChunk]
) -> tuple[list[QuestionResult], float]:
    embedder = FastEmbedEmbedder(model_name, get_settings().embedding_cache_dir)
    started = time.perf_counter()
    chunk_vectors = np.array(await embedder.embed_documents([c.chunk.text for c in chunks]))
    question_vectors = np.array([await embedder.embed_query(q.text) for q in questions])
    seconds = time.perf_counter() - started

    # Cosine similarity of every question with every chunk: normalize, then one matrix product
    chunk_vectors /= np.linalg.norm(chunk_vectors, axis=1, keepdims=True)
    question_vectors /= np.linalg.norm(question_vectors, axis=1, keepdims=True)
    similarity = question_vectors @ chunk_vectors.T

    # One source here, so the source part of a document key is a constant
    documents = {("content", chunk.path) for chunk in chunks}
    results: list[QuestionResult] = []
    for question, scores in zip(questions, similarity, strict=True):
        skipped = {
            path for _, path in skipped_translations(documents, detect_language(question.text))
        }
        order = [  # chunk indexes, most similar first, without the skipped translations
            int(i) for i in np.argsort(-scores) if chunks[int(i)].path not in skipped
        ]
        ranking = [(chunks[i].label, float(scores[i])) for i in order]
        results.append(QuestionResult(question=question, ranking=ranking))
    return results, seconds


def print_details(model_name: str, results: list[QuestionResult]) -> None:
    print(f"\n=== {model_name}")
    for result in results:
        rank = result.first_hit_rank
        if not result.question.expected:
            verdict = "no answer"
        elif rank is not None and rank <= max(HIT_KS):
            verdict = f"HIT @{rank}"
        else:
            verdict = f"miss (first expected at #{rank})"
        best_label, best_score = result.ranking[0]
        print(f"- {result.question.text}\n    {verdict:<32} top 1: {best_score:.2f}  {best_label}")


def summary_row(model_name: str, results: list[QuestionResult], seconds: float) -> str:
    answerable = [r for r in results if r.question.expected]
    unanswerable = [r for r in results if not r.question.expected]
    ranks = [r.first_hit_rank for r in answerable]
    hits = [
        f"{sum(1 for rank in ranks if rank is not None and rank <= k)}/{len(answerable):<5}"
        for k in HIT_KS
    ]
    mrr = float(np.mean([1 / rank if rank else 0.0 for rank in ranks])) if ranks else 0.0
    top_with_answer = float(np.mean([r.ranking[0][1] for r in answerable])) if answerable else 0
    top_without = float(np.mean([r.ranking[0][1] for r in unanswerable])) if unanswerable else 0
    short = model_name.split("/")[-1]
    return (
        f"{short:<45} {' '.join(hits)} {mrr:5.2f}  "
        f"{top_with_answer:9.2f}  {top_without:10.2f}  {seconds:5.1f} s"
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description="Compare embedding models on labelled questions")
    parser.add_argument(
        "--dataset", type=Path, default=REPO_ROOT / "evals" / "private" / "retrieval.yaml"
    )
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    args = parser.parse_args()

    content_dir = get_settings().content_dir
    questions = load_questions(args.dataset)
    chunks = load_chunks(content_dir)
    check_labels(questions, chunks)
    print(f"{len(questions)} questions, {len(chunks)} chunks from {content_dir}")

    rows: list[str] = []
    for model_name in args.models:
        results, seconds = await evaluate(model_name, questions, chunks)
        print_details(model_name, results)
        rows.append(summary_row(model_name, results, seconds))

    print(
        f"\n{'model':<45} {' '.join(f'{f"hit@{k}":<7}' for k in HIT_KS)} {'MRR':>5}  "
        f"{'top1 (ans)':>9}  {'top1 (none)':>10}  {'time':>7}"
    )
    print("\n".join(rows))
    print(
        "\nhit@k: the right chunk is among the first k · MRR: 1/rank of the first right chunk, "
        "averaged\ntop1 (ans / none): average best similarity for questions with / without "
        "an answer in the content"
    )


if __name__ == "__main__":
    asyncio.run(main())
