from typing import List
from importlib import import_module


__all__: List[str] = [
    "data_loader",
    "projector",
    "detector",
    "kalman_filter",
    "tracker",
    "fusion",
    "risk_scorer",
]

def _eager_import_check() -> None:
    """Eager-import all sub-modules to surface import errors at package load."""
    for name in __all__:
        import_module(f"{__name__}.{name}")


if __name__ == "__main__":
    _eager_import_check()
    print("modules package: all sub-modules importable.")
