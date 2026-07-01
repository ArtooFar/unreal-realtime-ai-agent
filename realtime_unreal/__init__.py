__all__ = [
    "AppConfig",
    "RealtimeUnrealApp",
]


def __getattr__(name: str):
    if name == "AppConfig":
        from .config import AppConfig

        return AppConfig
    if name == "RealtimeUnrealApp":
        from .app import RealtimeUnrealApp

        return RealtimeUnrealApp
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
