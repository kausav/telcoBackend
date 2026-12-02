# One container: backend and web UI together

`Dockerfile.combined` builds one image in which the FastAPI server also serves the built web UI. The standard `Dockerfile` is unchanged
and still builds the API-only image.

## How it fits together
| Piece | What it does |
|---|---|
| `Dockerfile.combined` | Stage 1 builds the UI with Node (`VITE_API_HOST=same-origin`); stage 2 installs Python packages; the runtime stage has Python only and the UI in `/app/ui`. The UI repository is a named build context: `docker buildx build --build-context ui=../telcoFrontend -f Dockerfile.combined .` |
| `core/ui_static.py` | `mount_ui(app)` serves `/assets/*`, each top-level file of the UI folder, and `/runtime-config.js`. It does nothing when `UI_DIR` (default `/app/ui`) has no `index.html`. |
| `GET /` | Returns the UI to a browser (`Accept: text/html`) and the usual JSON liveness answer to everything else, so probes and API clients are unaffected. |
| `core/api_auth.py` | Verifies the ModelOS session token (JWT, HS256, signed with `JWT_SECRET`) on every API route. The UI's own files, `/health`, `/ready` and `/auth/config` are exempt (the page must load before it can hold a token). |
| `/runtime-config.js` | `window.__APP_CONFIG__ = {"VITE_PLATFORM_URL": "...", "VITE_DEFAULT_COUNTRY": "IN", ...}`: every `VITE_*` environment variable of the running service, read on each request (never cached). The UI prefers these over the values built into it (`src/lib/appConfig.ts`), so dev, test and prod can differ with one image and a new revision is enough to change a value. Other variables (`MONGODB_URI`, `GEMINI_API_KEY`, ...) are never sent. |

The UI is a single page with no URL routes of its own, so the server needs no catch-all route for page refreshes.

## Settings
| Variable | Purpose |
|---|---|
| `UI_DIR` (or `STATIC_DIR`) | Folder with the built UI (`/app/ui` in `Dockerfile.combined`). |
| `VITE_API_HOST`, `VITE_DEFAULT_COUNTRY`, `VITE_PLATFORM_URL` | Frontend settings, sent to the page. `VITE_API_HOST=same-origin` makes it call this server. `VITE_PLATFORM_URL` is where "Return to ModelOS" goes. |
| `JWT_SECRET` | Secret the platform signs session tokens with (HS256). Empty (temporary, until the platform's signing secret is available): a token is still required and its expiry and `userId` are checked, but its signature is **not** verified, so anyone can write a token; never leave it empty on a deployed service. `off` disables authentication entirely (local development only). Never sent to the page. |
| `UI_PAGE_PATHS` | Extra addresses that also show the UI, comma-separated (default `/source`, for a load balancer or bookmark that opens the app there). A path that already belongs to an API route is never taken over. |

## Session flow
1. A signed-in user opens Source from the ModelOS platform; the platform appends its JWT to the address (`/source#token=<jwt>`; `?token=` also works).
2. The page reads the token, keeps it in `sessionStorage` (one tab, gone when the tab closes), removes it from the address bar and sends it as `Authorization: Bearer <token>` on every API call.
3. The server verifies signature (HS256 only), `exp` and `userId` on each request, and adds `user_id` to every log line of that request. The token and e-mail are never logged.
4. When the token expires or is refused (401) the page clears it and shows "Return to ModelOS"; the platform issues a fresh one.

`GET /auth/config` (public) says whether a token is required; `GET /auth/me` returns the signed-in user.

## Security note
The VITE_* values are given to everyone who can load the page, so they hold settings only. Access to the API is controlled by the session token, not by anything in the page.
