"""What a request may see: which workspaces, and optionally which documents in them."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Scope:
    workspaces: tuple[str, ...]
    sources: tuple[str, ...] | None = None   # None: every document in those workspaces

    def matches(self, point: dict, shared: str) -> bool:
        """Whether a point's payload is in scope. Points indexed before workspaces existed
        carry no workspace and count as shared (the store's filter does the same)."""
        workspace = point.get("workspace") or shared
        if workspace not in self.workspaces:
            return False
        return self.sources is None or point.get("source") in self.sources


def scope_for(workspace: str, shared: str, sources: list[str] | None = None) -> Scope:
    """A workspace sees its own documents plus the shared corpus."""
    workspaces = (shared,) if workspace == shared else (workspace, shared)
    return Scope(workspaces, tuple(sources) if sources else None)
