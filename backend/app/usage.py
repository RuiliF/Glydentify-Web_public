"""ESBG usage events (counts and timings only, never inputs).

Does nothing unless the site's `esbg_usage` module is installed in this Python
environment (esbg-tool-page: analytics/client.py), so other installs run as before.
"""
import contextvars

try:
    from esbg_usage import CorrelationMiddleware, context, emitter
except ImportError:
    class _Off:
        def emit(self, *args, **kwargs):
            pass

    CorrelationMiddleware = None
    context = contextvars.ContextVar("esbg_usage_context", default={})
    emitter = _Off()
