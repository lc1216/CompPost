"""PolyStraintools package entry; lazy-load the Qt view only when requested."""

__all__ = ['PolyStrainMainWidget']


def __getattr__(name):
    if name in __all__:
        from PolyStraintools import view
        return getattr(view, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
