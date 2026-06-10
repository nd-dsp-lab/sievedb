from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

@dataclass
class CacheEntry:
    key: str
    data: Any
    predicate: Any
    table_name: str
    size_bytes: int
    access_count: int = 1

class EvictionPolicy(ABC):

    @abstractmethod
    def admit(self, entry: CacheEntry) -> Optional[List[str]]:
        pass

    @abstractmethod
    def access(self, key: str) -> None:
        pass

    @abstractmethod
    def remove(self, key: str) -> None:
        pass

    @abstractmethod
    def get_entries(self) -> Dict[str, CacheEntry]:
        pass

    @abstractmethod
    def current_size(self) -> int:
        pass

class LRUEviction(EvictionPolicy):

    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self._size = 0

    def admit(self, entry: CacheEntry) -> Optional[List[str]]:
        evicted = []
        while self._size + entry.size_bytes > self.max_bytes and self._entries:
            oldest_key, oldest = self._entries.popitem(last=False)
            self._size -= oldest.size_bytes
            evicted.append(oldest_key)

        if self._size + entry.size_bytes <= self.max_bytes:
            self._entries[entry.key] = entry
            self._size += entry.size_bytes
        return evicted if evicted else None

    def access(self, key: str) -> None:
        if key in self._entries:
            self._entries.move_to_end(key)
            self._entries[key].access_count += 1

    def remove(self, key: str) -> None:
        if key in self._entries:
            self._size -= self._entries[key].size_bytes
            del self._entries[key]

    def get_entries(self) -> Dict[str, CacheEntry]:
        return dict(self._entries)

    def current_size(self) -> int:
        return self._size

