"""The interactive API docs (Swagger UI at ``/docs``, ReDoc at ``/redoc``) that show THIS service's API wherever it is mounted.

On a shared address (``https://host/source/...``) a docs page must never ask for ``/openapi.json`` from the site root: that address belongs to the
main service, so Swagger would open fine but describe the main service's API, not this one's. FastAPI's own page does exactly that, and so did an
earlier version of this module whenever ``URL_PREFIX`` was not set (a load balancer that strips ``/source`` before forwarding leaves this app unable to
know it was ever reached under one).

So nothing here depends on a setting. The pages ask for ``openapi.json`` *relative to their own address*: opened at ``/source/docs`` they fetch
``/source/openapi.json``, opened at ``/docs`` they fetch ``/docs``'s sibling ``/openapi.json``, whatever the load balancer did to the path in between.
"Try it out" is pointed at the same prefix by the page itself, which is the one place that knows the address the browser used.

Reachable at (``P`` is ``URL_PREFIX``, e.g. ``/source``):
  ``/docs`` ``/redoc`` ``/openapi.json``            where the service is reached without a prefix, and (the prefix being stripped before
                                                     routing) ``P/docs``... where it is reached with one
  ``S/docs`` ``S/redoc`` ``S/openapi.json``         for every UI address ``S`` in ``UI_PAGE_PATHS`` (default ``/source``), for a load balancer
                                                     that forwards that path without stripping it and does not forward ``/docs`` itself

They need no token unless ``API_AUTH_PROTECT_DOCS`` is on (see ``core.api_auth``). Setting ``DOCS_*_URL`` (config/constants.py) moves the
scripts off the public CDN for networks that cannot reach it.
"""
from __future__ import annotations

import os
from html import escape

from fastapi import FastAPI
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_oauth2_redirect_html
from fastapi.responses import HTMLResponse, JSONResponse

from config import runtime as _runtime
from core.path_prefix import URL_PREFIX

try:
    from core.ui_static import page_paths
except ImportError:                                           # an older core.ui_static only has the private name
    from core.ui_static import _page_paths as page_paths


def _setting(name: str) -> str:
    """A docs asset address from config/constants.py (via config.runtime) when it has one, else from the environment, else '' (the public CDN)."""
    return str(getattr(_runtime, name, "") or os.getenv(name, "") or "")


DOCS_SWAGGER_JS_URL = _setting("DOCS_SWAGGER_JS_URL")
DOCS_SWAGGER_CSS_URL = _setting("DOCS_SWAGGER_CSS_URL")
DOCS_REDOC_JS_URL = _setting("DOCS_REDOC_JS_URL")

DOC_PAGES = ("/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect")


def alias_bases() -> list[str]:
    """UI addresses that also serve the docs, apart from the service's own prefix (which is stripped, so it is covered already)."""
    return [p for p in page_paths() if p != URL_PREFIX]


def doc_paths() -> tuple[str, ...]:
    """Every address that serves the docs (what the token check treats as 'docs')."""
    return tuple(base + page for base in ("", *alias_bases()) for page in DOC_PAGES)


_DEFAULT_SWAGGER_JS = "https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.9.0/swagger-ui-bundle.js"
_DEFAULT_SWAGGER_CSS = "https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.9.0/swagger-ui.css"

# The Swagger page. Every address in it is built from the address the browser opened it at (see the module note), and the "servers" entry is set here,
# in the browser, to that same prefix, so "Try it out" calls /source/... and never the main service's /...
_SWAGGER_PAGE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link type="text/css" rel="stylesheet" href="{css}">
<title>{title}</title>
</head>
<body>
<div id="swagger-ui"></div>
<div id="docs-error" style="display:none;font:14px/1.5 sans-serif;padding:24px;color:#9c1936"></div>
<script src="{js}"></script>
<script>
  var here = location.pathname.replace(/\/+$/, '');
  var prefix = here.replace(/\/docs$/, '');
  var specUrl = prefix + '/openapi.json';
  fetch(specUrl, {{ headers: {{ Accept: 'application/json' }}, credentials: 'same-origin' }})
    .then(function (response) {{
      if (!response.ok) throw new Error('HTTP ' + response.status);
      return response.json();
    }})
    .then(function (spec) {{
      spec.servers = [{{ url: prefix || '/' }}];
      window.ui = SwaggerUIBundle({{
        spec: spec,
        dom_id: '#swagger-ui',
        layout: 'BaseLayout',
        deepLinking: true,
        showExtensions: true,
        showCommonExtensions: true,
        oauth2RedirectUrl: location.origin + prefix + '/docs/oauth2-redirect',
        presets: [SwaggerUIBundle.presets.apis, SwaggerUIBundle.SwaggerUIStandalonePreset]
      }});
    }})
    .catch(function (error) {{
      var box = document.getElementById('docs-error');
      box.style.display = 'block';
      box.textContent = 'The API description could not be loaded from ' + specUrl + ' (' + error.message + ').';
    }});
</script>
</body>
</html>
"""


def swagger_page(title: str) -> str:
    """The Swagger UI page, with addresses relative to wherever it is served from."""
    return _SWAGGER_PAGE.format(title=escape(title), js=escape(DOCS_SWAGGER_JS_URL or _DEFAULT_SWAGGER_JS, quote=True), css=escape(DOCS_SWAGGER_CSS_URL or _DEFAULT_SWAGGER_CSS, quote=True))


def _register(app: FastAPI, route_base: str) -> None:
    """Docs pages at ``route_base`` + /docs... The pages find their own ``openapi.json`` relative to their address, so nothing else needs to be said."""

    @app.get(f"{route_base}/docs", include_in_schema=False)
    async def swagger_ui():
        return HTMLResponse(swagger_page(f"{app.title} - Swagger UI"))

    @app.get(f"{route_base}/docs/oauth2-redirect", include_in_schema=False)
    async def swagger_ui_redirect():
        return get_swagger_ui_oauth2_redirect_html()

    @app.get(f"{route_base}/redoc", include_in_schema=False)
    async def redoc():
        extra = {"redoc_js_url": DOCS_REDOC_JS_URL} if DOCS_REDOC_JS_URL else {}
        return get_redoc_html(openapi_url="openapi.json", title=f"{app.title} - ReDoc", **extra)

    if route_base:                                           # the root one already exists: FastAPI serves /openapi.json itself
        @app.get(f"{route_base}/openapi.json", include_in_schema=False)
        async def openapi_document():
            return JSONResponse(app.openapi())


def mount_docs(app: FastAPI) -> None:
    """Serve the docs. The app must be created with ``docs_url=None, redoc_url=None`` so FastAPI's prefix-blind pages do not take these routes."""
    _register(app, "")
    for base in alias_bases():
        _register(app, base)


def with_prefix_server(schema: dict) -> dict:
    """When ``URL_PREFIX`` is set, name it as the API's server in the OpenAPI document itself, for tools that read the document without the docs page."""
    if URL_PREFIX:
        schema["servers"] = [{"url": URL_PREFIX}]
    return schema
