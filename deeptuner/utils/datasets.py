from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Iterator, List


@dataclass
class InputItem:
    """Generic input item for any dataset (file path + name)."""
    path: str
    name: str  # basename with extension


# Backward-compatible alias
MatrixItem = InputItem


class DatasetProvider:
    """Abstract source of input artifacts. Subclass and implement list(); iter() works automatically."""

    def list(self) -> List[InputItem]:
        """Return all available input items. Must be implemented by subclasses."""
        raise NotImplementedError

    def iter(self) -> Iterator[InputItem]:
        for item in self.list():
            yield item


class GlobDatasetProvider(DatasetProvider):
    """Lists files matching a glob pattern under a root directory."""

    def __init__(self, root: str, pattern: str):
        self.root = root
        self.pattern = pattern

    def list(self) -> List[InputItem]:
        paths = sorted(glob.glob(os.path.join(self.root, "**", self.pattern), recursive=True))
        return [InputItem(path=p, name=os.path.basename(p)) for p in paths]


class CSRSuiteSparseDataset(GlobDatasetProvider):
    """Lists .csr files under a root directory."""

    def __init__(self, root: str):
        super().__init__(root, "*.csr")
