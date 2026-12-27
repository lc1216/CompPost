"""Settingstools package entry; lazy-load the Qt view only when requested."""

__all__ = ['SettingsMainWidget', 'ThemeManager']


def __getattr__(name):
    if name == 'SettingsMainWidget':
        from Settingstools import view
        return getattr(view, name)
    if name == 'ThemeManager':
        from Settingstools.manager import ThemeManager
        return ThemeManager
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
