"""Read every supported document in a folder (used to seed the sample corpus)."""

from __future__ import annotations

from pathlib import Path

from app.ingest.parsers import SUPPORTED_EXTENSIONS, parse_bytes
from app.models import Document


def read_folder(folder: str | Path) -> list[Document]:
    folder = Path(folder)
    docs = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            text = parse_bytes(path.name, path.read_bytes())
            if text.strip():
                docs.append(Document(source=path.relative_to(folder).as_posix(), text=text))
    return docs
