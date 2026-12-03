from app.retrieval import BM25, reciprocal_rank_fusion, tokenize

DOCS = [
    "Annual leave entitlement is 27 days per year.",
    "Open tenders above 3,000,000 need a two-envelope bid.",
    "Generators are load-tested every week.",
]


def test_tokenize_drops_stopwords_and_keeps_numbers():
    assert tokenize("What is the threshold of 3,000,000?") == ["threshold", "3000000"]


def test_bm25_finds_the_right_document():
    bm25 = BM25(DOCS)
    assert bm25.top_k("how many days of annual leave", 1) == [0]
    assert bm25.top_k("tender over 3,000,000", 1) == [1]


def test_bm25_ignores_documents_with_no_overlap():
    bm25 = BM25(DOCS)
    assert bm25.top_k("parking spaces", 3) == []


def test_bm25_handles_empty_corpus():
    assert BM25([]).top_k("anything", 5) == []


def test_rrf_rewards_items_ranked_well_in_both_lists():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "a"]])
    assert fused[0] == "b"


def test_rrf_keeps_items_found_by_only_one_retriever():
    fused = reciprocal_rank_fusion([["a", "b"], ["c"]])
    assert set(fused) == {"a", "b", "c"}


def test_rrf_with_single_list_preserves_order():
    assert reciprocal_rank_fusion([["x", "y", "z"]]) == ["x", "y", "z"]
