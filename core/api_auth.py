"""Session-token authentication.

The ModelOS platform signs a JWT (HS256) for the signed-in user and sets it in the ``modelos_access_token`` cookie. The browser sends that
cookie with every call the web UI makes, so no code in the page handles the token. ``Authorization: Bearer <token>`` is accepted as well
(it wins when both are present), for tools such as the interactive docs, scripts and local development. This module verifies the token on every
protected request.

A token is accepted only when all of these hold:
  * the signature matches ``JWT_SECRET`` and the algorithm is HS256 (``none`` and every other algorithm are refused);
  * it carries an ``exp`` that has not passed (a small clock-skew leeway applies) and a non-empty ``userId``.

Because a cookie is sent by the browser on its own, a write (POST, PATCH, DELETE...) that arrives with only the cookie is refused when the
browser says the request was started by another site (``Sec-Fetch-Site: cross-site``). Calls that send the Authorization header are not affected.

The verified user is placed on ``request.state.user`` and its id is added to every later log line of the request. The token itself and the
e-mail address are never logged. Probes (``/health``, ``/ready``), ``/auth/config``, CORS preflight requests and the web UI's own files
(core/ui_static.py) never need a token.

``JWT_SECRET`` empty or unset (TEMPORARY, until the platform's signing secret is available): a token is still required and its format, HS256 header,
``exp`` and ``userId`` are checked, but its SIGNATURE IS NOT VERIFIED. Anyone who can write a token can then act as any user, so this is not
secure and must not be used for a service that other people can reach. ``JWT_SECRET=off``: authentication is off entirely (local development only).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import jwt
from fastapi import Request
from fastapi.responses import JSONResponse

from config.runtime import (
    API_AUTH_DISABLED, API_AUTH_PROTECT_DOCS, API_AUTH_UNVERIFIED, API_AUTH_PUBLIC_PATHS, JWT_ALGORITHMS, JWT_EMAIL_CLAIM, JWT_LEEWAY_SECONDS,
    JWT_COOKIE_NAME, JWT_MIN_LENGTH, JWT_SECRET, JWT_USER_ID_CLAIM, JWT_WEAK,
)
from core.error_handlers import _json_response
from core.api_docs import doc_paths
from core.errors import ErrorCode
from core.observability import bind
from core.ui_static import is_ui_path

logger = logging.getLogger(__name__)

DOC_PATHS = doc_paths()                    # /docs, /redoc, /openapi.json, and the same under each UI address (/source/docs...)

# Fixed, caller-safe wording: what is wrong with a token is logged, never echoed back.
_MESSAGE_MISSING = "Sign in through ModelOS to use this service: no ModelOS session was found. Open Source from ModelOS."
_MESSAGE_CROSS_SITE = "This request was started from another website and was refused. Open Source from ModelOS and try again."
# Sent with every 401 so the page can say what happened without reading the token (the cookie is not visible to it).
PROBLEM_HEADER = "X-Session-Problem"                        # missing | expired | invalid
_MESSAGE_EXPIRED = "Your ModelOS session has expired. Return to ModelOS and open Source again."
_MESSAGE_INVALID = "Your ModelOS session could not be verified. Return to ModelOS and open Source again."


@dataclass(frozen=True)
class SessionUser:
    user_id: str
    email: str | None
    expires_at: int


class AuthError(Exception):
    """A token was refused. ``reason`` is a short machine word for the log; ``message`` is what the caller is told."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.message = message


def enabled() -> bool:
    return not API_AUTH_DISABLED


def bearer_token(request: Request) -> str:
    """The token from ``Authorization: Bearer <token>``; "" when there is none."""
    header = str(request.headers.get("Authorization") or "").strip()
    return header[7:].strip() if header[:7].lower() == "bearer " else ""


def cookie_token(request: Request) -> str:
    """The token from the ModelOS session cookie; "" when there is none. A value wrapped in quotes or prefixed ``Bearer `` is accepted."""
    value = str(request.cookies.get(JWT_COOKIE_NAME) or "").strip().strip('"').strip()
    return value[7:].strip() if value[:7].lower() == "bearer " else value


def session_token(request: Request) -> tuple[str, str]:
    """The token to verify and where it came from: ``("<token>", "header" | "cookie")``, or ``("", "")``. The header wins over the cookie."""
    token = bearer_token(request)
    if token:
        return token, "header"
    token = cookie_token(request)
    return (token, "cookie") if token else ("", "")


_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def cross_site_write(request: Request) -> bool:
    """True for a write that a browser started from another website. Browsers state this in ``Sec-Fetch-Site``; other clients leave it out."""
    return request.method.upper() not in _SAFE_METHODS and str(request.headers.get("Sec-Fetch-Site") or "").strip().lower() == "cross-site"


def problem_word(reason: str) -> str:
    """The three words the page understands, whatever the log reason is."""
    return reason if reason in {"missing", "expired"} else "invalid"


def verify_token(token: str, *, secret: str | None = None) -> SessionUser:
    """Return the user a valid token belongs to, or raise ``AuthError``."""
    key = JWT_SECRET if secret is None else secret
    unverified = (API_AUTH_UNVERIFIED if secret is None else secret == "")     # no secret configured: the signature cannot be checked
    if not token:
        raise AuthError("missing", _MESSAGE_MISSING)
    try:
        if unverified:
            if jwt.get_unverified_header(token).get("alg") not in JWT_ALGORITHMS:
                raise AuthError("bad_algorithm", _MESSAGE_INVALID)
        claims = jwt.decode(
            token, key or None, algorithms=list(JWT_ALGORITHMS), leeway=JWT_LEEWAY_SECONDS,
            options={"require": ["exp", JWT_USER_ID_CLAIM], "verify_signature": not unverified, "verify_exp": True},
        )
    except jwt.ExpiredSignatureError:
        raise AuthError("expired", _MESSAGE_EXPIRED) from None
    except jwt.PyJWTError as exc:
        raise AuthError(type(exc).__name__, _MESSAGE_INVALID) from None
    user_id = claims.get(JWT_USER_ID_CLAIM)
    if not isinstance(user_id, str) or not user_id.strip():
        raise AuthError("bad_user_id", _MESSAGE_INVALID)
    email = claims.get(JWT_EMAIL_CLAIM)
    return SessionUser(user_id=user_id.strip(), email=email if isinstance(email, str) and email else None, expires_at=int(claims["exp"]))


def needs_token(request: Request) -> bool:
    if not enabled() or request.method == "OPTIONS":
        return False
    path = request.url.path.rstrip("/") or "/"
    if path in API_AUTH_PUBLIC_PATHS or is_ui_path(path):      # is_ui_path: the page and its files (only when a UI is installed)
        return False
    if path in DOC_PATHS and not API_AUTH_PROTECT_DOCS:
        return False
    return True


def _unauthorized(request: Request, message: str, reason: str = "invalid") -> JSONResponse:
    response = _json_response(request, 401, ErrorCode.UNAUTHORIZED, message)
    response.headers["WWW-Authenticate"] = 'Bearer realm="modelos"'
    response.headers[PROBLEM_HEADER] = problem_word(reason)
    return response


async def api_token_middleware(request: Request, call_next):
    if needs_token(request):
        token, source = session_token(request)
        if source == "cookie" and cross_site_write(request):
            logger.info("Request refused: write started from another site")
            return _json_response(request, 403, ErrorCode.FORBIDDEN, _MESSAGE_CROSS_SITE)
        try:
            user = verify_token(token)
        except AuthError as exc:
            logger.info("Request refused: session token %s", exc.reason)
            return _unauthorized(request, exc.message, exc.reason)
        request.state.user = user
        bind(user_id=user.user_id)
    return await call_next(request)


def current_user(request: Request) -> SessionUser | None:
    return getattr(request.state, "user", None)


def log_startup() -> None:
    """Say how authentication is set up. Only the setting's state is logged, never the signing value or anything derived from it."""
    if API_AUTH_DISABLED:
        logger.warning("API authentication is OFF (JWT_SECRET=off): every request is allowed. Do not run like this outside local development")
        return
    if API_AUTH_UNVERIFIED:
        logger.warning("JWT_SECRET is empty: a session token is required and its expiry and userId are checked, but its SIGNATURE IS NOT VERIFIED, "
                       "so anyone can write a token and act as any user. Set JWT_SECRET to the platform's signing secret before exposing this service")
        return
    if JWT_WEAK:
        logger.warning("The configured JWT signing value is shorter than %d bytes: use the full-length value the platform signs with", JWT_MIN_LENGTH)
    logger.info("API authentication: ModelOS session token required (%s), read from the %s cookie or the Authorization header", "/".join(JWT_ALGORITHMS), JWT_COOKIE_NAME)


def openapi_security(schema: dict) -> dict:
    """Add the bearer scheme to the OpenAPI document so the docs page offers an Authorize button."""
    if not enabled():
        return schema
    components = schema.setdefault("components", {})
    components.setdefault("securitySchemes", {})["BearerAuth"] = {
        "type": "http", "scheme": "bearer", "bearerFormat": "JWT", "description": f"ModelOS session token (JWT). Not needed in a browser that is signed in to ModelOS: its {JWT_COOKIE_NAME} cookie is sent automatically."}
    schema["security"] = [{"BearerAuth": []}]
    return schema
