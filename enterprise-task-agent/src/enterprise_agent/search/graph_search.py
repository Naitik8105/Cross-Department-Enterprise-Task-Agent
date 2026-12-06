"""Explicit queue/stack graph traversal over public directory IDs and roles."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from time import perf_counter


@dataclass(frozen=True)
class GraphResult:
    path: tuple[str, ...]
    visited: int
    runtime_seconds: float

    @property
    def edges(self) -> int | None:
        return len(self.path) - 1 if self.path else None


class Directory:
    """Undirected manager/report links and explicitly permitted directory links.

    Only IDs and roles enter this model: a path confers no access to personnel data.
    Sorted neighbours and first-found goals make ties deterministic.
    """

    def __init__(self, employees: list[dict], roles: set[str], links: list | None = None) -> None:
        self.roles = set(roles)
        self.people = {e["id"]: e["role"] for e in employees}
        if len(self.people) != len(employees):
            raise ValueError("Duplicate employee IDs")
        self.adjacency: dict[str, set[str]] = {key: set() for key in self.people}
        for employee in employees:
            manager = employee.get("manager_id")
            if manager:
                self._link(employee["id"], manager)
        for left, right in links or []:
            self._link(left, right)

    def _link(self, left: str, right: str) -> None:
        if left not in self.people or right not in self.people:
            raise ValueError("Unknown employee ID in graph link")
        self.adjacency[left].add(right)
        self.adjacency[right].add(left)

    def find(self, start_id: str, *, requester_role: str, target_id: str | None = None,
             role: str | None = None, algorithm: str = "bfs") -> GraphResult:
        """Return a real discovered path. BFS minimises hops; DFS has no such guarantee."""
        if requester_role not in self.roles:
            raise ValueError("Invalid requester role")
        if start_id not in self.people or (target_id is not None and target_id not in self.people):
            raise ValueError("Unknown start/target employee ID")
        if (target_id is None) == (role is None):
            raise ValueError("Supply exactly one target ID or role")
        if role is not None and role not in self.roles:
            raise ValueError("Unknown target role")
        if algorithm not in {"bfs", "dfs"}:
            raise ValueError("Algorithm must be bfs or dfs")
        begun = perf_counter()
        frontier = deque([start_id])
        parents: dict[str, str | None] = {start_id: None}
        visited: set[str] = set()
        while frontier:
            current = frontier.popleft() if algorithm == "bfs" else frontier.pop()
            visited.add(current)
            if (target_id is not None and current == target_id) or (
                    role is not None and self.people[current] == role):
                path = [current]
                while parents[path[-1]] is not None:
                    path.append(parents[path[-1]])
                return GraphResult(tuple(reversed(path)), len(visited), perf_counter() - begun)
            neighbours = sorted(self.adjacency[current], reverse=algorithm == "dfs")
            for neighbour in neighbours:
                if neighbour not in parents:
                    parents[neighbour] = current
                    frontier.append(neighbour)
        return GraphResult((), len(visited), perf_counter() - begun)
