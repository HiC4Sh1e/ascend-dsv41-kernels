# SPDX-License-Identifier: Apache-2.0
"""Worker-local caches. Only the owning worker thread binds or replaces weights."""

from typing import Any
from weakref import WeakKeyDictionary

# Values must never retain their owner. A model reload gets a fresh namespace.
_CACHES: WeakKeyDictionary[Any, dict[str, Any]] = WeakKeyDictionary()


def cache_for(owner: object) -> dict[str, Any]:
    if owner is None:
        return {}
    return _CACHES.setdefault(owner, {})
