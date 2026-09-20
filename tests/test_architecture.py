"""Every module outside `labari.models` must import without torch or transformers installed
(SPEC.md 4.3, rule 1: "modules outside `models/` never import torch at import time").
`labari.models` doesn't exist yet (M3), so today this covers the whole package.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys

import labari


def _all_labari_module_names() -> list[str]:
    names = [labari.__name__]
    for module_info in pkgutil.walk_packages(labari.__path__, prefix=f"{labari.__name__}."):
        names.append(module_info.name)
    return names


def test_core_modules_import_without_torch_or_transformers() -> None:
    module_names = [
        name for name in _all_labari_module_names() if not name.startswith("labari.models")
    ]
    assert module_names, "expected to discover at least the labari package itself"

    # Force a fresh import of every target module under the blocked condition below, saving
    # whatever was already loaded so it can be restored afterward (other test modules may
    # hold references to classes from the original import; leaving stale/duplicate module
    # objects around would make isinstance checks across test files unreliable).
    saved_labari_modules = {
        name: sys.modules.pop(name) for name in list(sys.modules) if name in module_names
    }
    saved_blocked = {name: sys.modules.get(name) for name in ("torch", "transformers")}
    for name in saved_blocked:
        sys.modules[name] = None  # type: ignore[assignment]  # makes `import <name>` raise

    try:
        for name in module_names:
            importlib.import_module(name)
    finally:
        for name, original in saved_blocked.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original
        for name, module in saved_labari_modules.items():
            sys.modules[name] = module
