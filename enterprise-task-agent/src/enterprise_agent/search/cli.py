"""Search demonstration and labelled evaluation; no calls to other AI modules."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from enterprise_agent.io import ROOT, load_data, read_json, save_json
from .document_search import retrieve
from .graph_search import Directory


def demo() -> dict:
    data = load_data()
    roles = set(data["policies"]["role_permissions"])
    directory = Directory(data["employees"], roles, data["policies"]["graph_links"])
    graph = {a: asdict(directory.find("EMP-014", role="HR_MANAGER", requester_role="IT_ADMIN",
                                     algorithm=a)) for a in ("bfs", "dfs")}
    result = dict(input="EMP-014 -> HR_MANAGER; equipment approval; restricted payroll as IT_ADMIN",
                  graph=graph,
                  equipment=retrieve(data["documents"], "equipment director approval policy", "IT_ADMIN", roles),
                  restricted=retrieve(data["documents"], "payroll salary bank", "IT_ADMIN", roles),
                  edge_oov=retrieve(data["documents"], "xyzunknown", "IT_ADMIN", roles),
                  reason="Directory IDs/roles are public; documents are filtered before any ranking statistics.")
    print(json.dumps(result, indent=2))
    return result


def evaluate() -> dict:
    data = load_data()
    roles = set(data["policies"]["role_permissions"])
    directory = Directory(data["employees"], roles, data["policies"]["graph_links"])
    graph = {}
    for algorithm in ("bfs", "dfs"):
        rows = []
        for _ in range(50):
            result = directory.find("EMP-014", role="HR_MANAGER", requester_role="IT_ADMIN", algorithm=algorithm)
            assert result.path and all(b in directory.adjacency[a] for a, b in zip(result.path, result.path[1:]))
            rows.append(result)
        graph[algorithm] = dict(path=rows[0].path, edges=rows[0].edges, visited=rows[0].visited,
                                mean_runtime_seconds=mean(r.runtime_seconds for r in rows), repetitions=50)
    queries = read_json(ROOT / "data" / "search_queries.json")
    metrics = {}
    for method in ("keyword", "tfidf"):
        rows = []
        for query in queries:
            matches = retrieve(data["documents"], query["query"], query["role"], roles, method)
            ids = {r["id"] for r in matches}
            relevant = set(query["relevant_ids"])
            rows.append(dict(query=query["query"], results=matches,
                             precision_at_3=len(ids & relevant) / 3,
                             recall_at_3=len(ids & relevant) / len(relevant)))
        leaks = 0
        for role in roles:
            for query in queries + [dict(query="payroll salary bank private disciplinary")]:
                for match in retrieve(data["documents"], query["query"], role, roles, method, 100):
                    document = next(d for d in data["documents"] if d["id"] == match["id"])
                    leaks += int(role not in document["allowed_roles"])
        assert leaks == 0
        metrics[method] = dict(precision_at_3=mean(r["precision_at_3"] for r in rows),
                               recall_at_3=mean(r["recall_at_3"] for r in rows), access_leak_count=leaks, queries=rows)
    result = dict(graph=graph, documents=metrics, query_count=len(queries), seed="deterministic")
    save_json("search_metrics.json", result)
    print(json.dumps(dict(graph=graph, documents={k: {x: v for x, v in m.items() if x != "queries"}
                                                   for k, m in metrics.items()}), indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    evaluate() if args.evaluate else demo()


if __name__ == "__main__":
    main()
