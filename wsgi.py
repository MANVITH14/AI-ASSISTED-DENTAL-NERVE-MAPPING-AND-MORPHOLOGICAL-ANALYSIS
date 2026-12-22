"""
Canonical WSGI Entrypoint for Production Deployment.

Usage with production WSGI server:
    gunicorn wsgi:app
    waitress-serve --port=5000 wsgi:app
"""

import os
from webapp import create_app

# Instantiate production application instance from factory
app = create_app(os.environ.get("FLASK_CONFIG", "production"))

if __name__ == "__main__":
    import warnings
    warnings.warn(
        "Direct script execution is intended for local debugging only. "
        "Use a production WSGI server (e.g., gunicorn wsgi:app) in production.",
        UserWarning,
    )
    app.run(host="127.0.0.1", port=5000)
