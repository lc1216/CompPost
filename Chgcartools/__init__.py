"""Chgcartools package entry; lazy-load the Qt view only when requested."""

__all__ = ['ChgcarMainWidget']


def __getattr__(name):
    if name in __all__:
        from Chgcartools import view
        return getattr(view, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
