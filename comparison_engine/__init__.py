def __getattr__(name):
    if name == "Planner":
        from comparison_engine.workflow import Planner
        return Planner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["Planner"]
