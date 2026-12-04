"""Retrieval evaluation: does the right passage come back for each test question?

Each line in questions.jsonl has a question, the file it should come from, a short phrase
from the answer, and a kind: "exact" when the question itself contains a figure, acronym or
committee name copied from the documents (the case embeddings handle badly), "paraphrase"
otherwise. A retrieved chunk counts as a hit when it comes from that file
and contains that phrase. That's stricter than "right document", which would be
trivial with only four documents.

Reports for each retrieval mode:
  hit@1  share of questions where the top chunk is a hit
  hit@k  share of questions with a hit anywhere in the top k
  MRR    mean reciprocal rank of the first hit (1.0 = always first)

Usage:
  python -m eval.run_eval                 # all three modes, top 4
  python -m eval.run_eval --k 3
  python -m eval.run_eval --modes keyword # no embedding model needed
  python -m eval.run_eval --modes keyword --min-hit-at-k 0.9   # exit 1 below 90%, used by CI
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402
from app.chunking import chunk_text  # noqa: E402
from app.indexer import list_files, source_name  # noqa: E402
from app.loaders import extract_text  # noqa: E402
from app.retrieval import BM25, reciprocal_rank_fusion  # noqa: E402

MODES = ("keyword", "vector", "hybrid")


def load_chunks(data_dir: Path) -> list[dict]:
    chunks = []
    for path in list_files(data_dir):
        for i, text in enumerate(chunk_text(extract_text(path), config.CHUNK_SIZE, config.CHUNK_OVERLAP)):
            chunks.append({"source": source_name(path, data_dir), "chunk_id": i, "text": text})
    return chunks


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


def is_hit(chunk: dict, item: dict) -> bool:
    return chunk["source"] == item["source"] and normalise(item["answer"]) in normalise(chunk["text"])


class Searcher:
    def __init__(self, chunks: list[dict], need_vectors: bool):
        self.chunks = chunks
        self.bm25 = BM25([c["text"] for c in chunks])
        self.matrix = None
        if need_vectors:
            import numpy as np

            from app.indexer import embed

            self.np = np
            self.embed = embed
            self.matrix = np.array(embed([c["text"] for c in chunks]))

    def keyword(self, query: str, n: int) -> list[int]:
        return self.bm25.top_k(query, n)

    def vector(self, query: str, n: int) -> list[int]:
        q = self.np.array(self.embed([query])[0])
        scores = self.matrix @ q  # vectors are normalised, so this is cosine similarity
        return [int(i) for i in self.np.argsort(-scores)[:n]]

    def hybrid(self, query: str, n: int) -> list[int]:
        fused = reciprocal_rank_fusion([self.vector(query, config.CANDIDATES), self.keyword(query, config.CANDIDATES)])
        return list(fused[:n])


def evaluate(searcher: Searcher, items: list[dict], mode: str, k: int) -> dict:
    hit1 = hitk = rr = 0.0
    misses = []
    by_kind: dict[str, list[int]] = {}
    for item in items:
        ranked = getattr(searcher, mode)(item["question"], k)
        ranks = [r for r, idx in enumerate(ranked, start=1) if is_hit(searcher.chunks[idx], item)]
        by_kind.setdefault(item.get("kind", "paraphrase"), []).append(1 if ranks else 0)
        if ranks:
            hitk += 1
            rr += 1 / ranks[0]
            hit1 += ranks[0] == 1
        else:
            misses.append(item["question"])
    n = len(items)
    kinds = {kind: sum(hits) / len(hits) for kind, hits in by_kind.items()}
    return {"mode": mode, "hit@1": hit1 / n, f"hit@{k}": hitk / n, "mrr": rr / n, "misses": misses, "kinds": kinds}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "sample_data")
    parser.add_argument("--questions", type=Path, default=ROOT / "eval" / "questions.jsonl")
    parser.add_argument("--k", type=int, default=config.TOP_K)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--show-misses", action="store_true")
    parser.add_argument("--min-hit-at-k", type=float, help="exit with status 1 if any mode scores below this")
    args = parser.parse_args()

    items = [json.loads(line) for line in args.questions.read_text(encoding="utf-8").splitlines() if line.strip()]
    chunks = load_chunks(args.data)

    # Sanity check: every expected answer should exist somewhere in the chunked corpus.
    for item in items:
        if not any(is_hit(c, item) for c in chunks):
            raise SystemExit(f"Answer phrase not found in any chunk: {item['answer']!r} ({item['source']})")

    searcher = Searcher(chunks, need_vectors=any(m != "keyword" for m in args.modes))
    print(f"{len(items)} questions, {len(chunks)} chunks, chunk size {config.CHUNK_SIZE}, top {args.k}\n")
    print(f"| Retrieval | hit@1 | hit@{args.k} | MRR |")
    print("|---|---|---|---|")
    results = [evaluate(searcher, items, mode, args.k) for mode in args.modes]
    for r in results:
        print(f"| {r['mode']} | {r['hit@1']:.0%} | {r[f'hit@{args.k}']:.0%} | {r['mrr']:.2f} |")

    kinds = [item.get("kind", "paraphrase") for item in items]
    counts = {kind: kinds.count(kind) for kind in ("exact", "paraphrase")}
    print(f"\nhit@{args.k} by question type:\n")
    print(f"| Retrieval | exact terms ({counts['exact']}) | paraphrased ({counts['paraphrase']}) |")
    print("|---|---|---|")
    for r in results:
        print(f"| {r['mode']} | {r['kinds'].get('exact', 0):.0%} | {r['kinds'].get('paraphrase', 0):.0%} |")

    if args.show_misses:
        for r in results:
            if r["misses"]:
                print(f"\nMissed by {r['mode']}:")
                for q in r["misses"]:
                    print(f"  - {q}")

    if args.min_hit_at_k is not None:
        failed = [r["mode"] for r in results if r[f"hit@{args.k}"] < args.min_hit_at_k]
        if failed:
            raise SystemExit(f"\nhit@{args.k} below {args.min_hit_at_k:.0%} for: {', '.join(failed)}")


if __name__ == "__main__":
    main()
