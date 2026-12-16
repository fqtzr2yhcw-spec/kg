"""All the fine-detail series' pack entries (hoarch.fine.<subject>), merged into hoarch.packs.PACKS."""
import importlib

from .names import SUBJECTS

PACKS_FINE = {}
for _s in SUBJECTS:
    try:
        _m = importlib.import_module(f".{_s}", __package__)
    except ModuleNotFoundError as e:
        if e.name != f"{__package__}.{_s}":
            raise
        continue
    PACKS_FINE.update(dict(_m.ENTRIES))
