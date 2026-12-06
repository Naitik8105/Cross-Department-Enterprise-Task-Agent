"""Public entry points for the integrated system: run a request, search records."""
from dataclasses import asdict

from .agents import NOT_APPLICABLE, SCENARIOS, WORKFLOWS, run_case
from .integration import tickets
from .io import load_data
from .search.document_search import retrieve
from .search.graph_search import Directory

__all__ = ["NOT_APPLICABLE", "SCENARIOS", "WORKFLOWS", "run_case", "search", "tickets"]


def search(query: str, role: str, method: str = "tfidf", graph: str = "bfs") -> dict:
    d = load_data()
    roles = set(d["policies"]["role_permissions"])
    directory = Directory(d["employees"], roles, d["policies"]["graph_links"])
    return dict(matches=retrieve(d["documents"] + tickets(), query, role, roles, method),
                directory=asdict(directory.find("EMP-014", role="HR_MANAGER", requester_role=role, algorithm=graph)))
