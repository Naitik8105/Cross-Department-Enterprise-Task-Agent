import copy
import pytest

from enterprise_agent.io import load_data
from enterprise_agent.search.graph_search import Directory
from enterprise_agent.search.document_search import retrieve


@pytest.fixture
def data():
    return load_data()


def small_directory():
    # Cycle a-b-d-c-a, plus long branch b-e-f-d; z is disconnected.
    employees = [dict(id=x, role="R", manager_id=None) for x in "abcdefz"]
    return Directory(employees, {"R"}, [("a", "b"), ("a", "c"), ("b", "e"),
                                        ("e", "f"), ("f", "d"), ("c", "d"), ("d", "b")])


def test_bfs_shortest_and_ties():
    graph = small_directory()
    result = graph.find("a", target_id="d", requester_role="R")
    assert result.edges == 2
    assert result.path == ("a", "b", "d")


def test_dfs_valid_cycle_terminates():
    graph = small_directory()
    result = graph.find("a", target_id="f", requester_role="R", algorithm="dfs")
    assert result.path[-1] == "f" and result.visited <= len(graph.people)
    assert all(b in graph.adjacency[a] for a, b in zip(result.path, result.path[1:]))


def test_disconnected_and_zero_hops():
    graph = small_directory()
    assert graph.find("a", target_id="z", requester_role="R").path == ()
    assert graph.find("a", target_id="a", requester_role="R").edges == 0


@pytest.mark.parametrize("kwargs", [dict(start_id="bad", target_id="a", requester_role="R"),
                                       dict(start_id="a", target_id="bad", requester_role="R"),
                                       dict(start_id="a", target_id="b", requester_role="bad")])
def test_invalid_graph_inputs(kwargs):
    with pytest.raises(ValueError):
        small_directory().find(**kwargs)


def test_permission_filter_is_before_fitting_and_counts(data):
    roles = set(data["policies"]["role_permissions"])
    visible = [d for d in data["documents"] if "IT_ADMIN" in d["allowed_roles"]]
    for method in ("keyword", "tfidf"):
        assert retrieve(data["documents"], "payroll salary bank", "IT_ADMIN", roles, method) == []
        assert retrieve(data["documents"], "equipment", "IT_ADMIN", roles, method) == retrieve(visible, "equipment", "IT_ADMIN", roles, method)


def test_ranking_empty_oov_and_dedup(data):
    roles = set(data["policies"]["role_permissions"])
    for method in ("keyword", "tfidf"):
        rows = retrieve(data["documents"], "equipment director approval policy", "IT_ADMIN", roles, method)
        assert rows[0]["id"] == "DOC-001"
        assert [r["rank"] for r in rows] == list(range(1, len(rows) + 1))
        assert retrieve(data["documents"], "", "IT_ADMIN", roles, method) == []
        assert retrieve(data["documents"], "zzqvx", "IT_ADMIN", roles, method) == []
        duplicate = dict(data["documents"][0], id="ZZ-DUPLICATE")
        assert retrieve(data["documents"] + [duplicate], "equipment", "IT_ADMIN", roles, method, 50) == retrieve(data["documents"], "equipment", "IT_ADMIN", roles, method, 50)


def test_invalid_role_and_public_graph_fields(data):
    roles = set(data["policies"]["role_permissions"])
    with pytest.raises(ValueError):
        retrieve(data["documents"], "payroll", "HACKER", roles)
    graph = Directory(data["employees"], roles)
    assert all(isinstance(value, str) for value in graph.people.values())
