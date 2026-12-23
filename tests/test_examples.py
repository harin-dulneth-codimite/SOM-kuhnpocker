from conftest import CountingEmbedder

from som_kuhn.examples import Example, ExamplePool, parent_key


def ex(node, card, value):
    return Example(node, {"my_card": card, "betting_history": "agent BET, opponent to act"}, value, "r" * 500)


def test_retrieve_filters_by_node_and_ranks_by_similarity():
    pool = ExamplePool(CountingEmbedder())
    pool.add(ex("action", "King", "BET"))
    pool.add(ex("action", "Jack", "PASS"))
    pool.add(ex("strength", "King", "strong"))
    got = pool.retrieve("action", {"my_card": "Jack", "betting_history": "agent BET, opponent to act"}, k=1)
    assert [e.value for e in got] == ["PASS"]
    got = pool.retrieve("action", {"my_card": "Jack", "betting_history": "agent BET, opponent to act"}, k=5)
    assert [e.value for e in got] == ["PASS", "BET"]  # never returns other nodes' examples


def test_retrieve_edge_cases():
    pool = ExamplePool(CountingEmbedder())
    assert pool.retrieve("action", {}, k=3) == []
    pool.add(ex("action", "King", "BET"))
    assert pool.retrieve("action", {}, k=0) == []
    assert pool.retrieve("other", {}, k=3) == []
    assert len(pool) == 1


def test_embeddings_are_cached():
    emb = CountingEmbedder()
    pool = ExamplePool(emb)
    pool.add(ex("action", "King", "BET"))
    pool.add(ex("action", "Jack", "PASS"))
    query = {"my_card": "Queen"}
    pool.retrieve("action", query, k=2)
    pool.retrieve("action", query, k=2)
    assert sorted(emb.texts) == sorted({parent_key(query), pool.examples[0].key, pool.examples[1].key})


def test_prompt_dict_truncates_reasoning_and_pool_serialises():
    e = ex("action", "King", "BET")
    assert len(e.to_prompt_dict(300)["reasoning"]) == 300
    pool = ExamplePool(CountingEmbedder())
    pool.add(e)
    assert pool.to_list()[0]["value"] == "BET"
