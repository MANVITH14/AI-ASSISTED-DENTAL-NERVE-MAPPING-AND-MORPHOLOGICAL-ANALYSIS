"""
Legacy Prototype Compatibility Shim.

DEPRECATED: This module is preserved strictly for backward compatibility.
The application should be launched via the canonical application factory:
    from webapp import create_app
    app = create_app('production')
Or using the WSGI entrypoint:
    gunicorn wsgi:app
"""

import warnings
from webapp import create_app

warnings.warn(
    "webapp/app.py is deprecated. Use create_app() or wsgi.py for production deployment.",
    DeprecationWarning,
    stacklevel=2,
)

# Export configured application instance from the factory
app = create_app("development")

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
