"""Fixed application settings.

The service reads exactly four values from the environment, because they are secrets or belong to one deployment:

    GEMINI_API_KEY       the Gemini API key
    MONGODB_URI          the MongoDB connection string
    MONGODB_DB_NAME      the database name (default below)
    JWT_SECRET           the secret the ModelOS platform signs session tokens with (HS256); empty = signature NOT verified (temporary); "off" disables authentication

Everything else lives here. Change a value in this file and redeploy; nothing else needs setting. No secret belongs in this file.
"""
from __future__ import annotations

# ---- Gemini ----------------------------------------------------------------------------------------------------------
GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_TIMEOUT_MS = 60_000
GEMINI_RETRY_ATTEMPTS = 1                      # 1..6

# ---- MongoDB (the URI and database name come from the environment) ------------------------------------------------
MONGODB_DEFAULT_URI = "mongodb://localhost:27017"      # used only when MONGODB_URI is not set (local development)
MONGODB_DEFAULT_DB_NAME = "telco_scenario_db"          # used only when MONGODB_DB_NAME is not set
MONGODB_APP_NAME = "telco-agentic-sdg"
MONGODB_SERVER_SELECTION_TIMEOUT_MS = 5_000
MONGODB_CONNECT_TIMEOUT_MS = 5_000
MONGODB_SOCKET_TIMEOUT_MS = 10_000
COLLECTIONS = {
    "scenarios": "scenarios",
    "drafts": "scenario_drafts",
    "scenario_variables": "scenario_variables",
    "user_variables": "scenario_user_variables",
    "selection_locks": "scenario_selection_locks",
    "industry_sources": "industry_source_documents",
    "generation_specs": "generation_specs",
    "generation_spec_claims": "generation_spec_claims",
    "domain_lexicon": "domain_lexicon",
    "country_limits": "country_operating_limits",     # rail floors/caps, fees and cash denominations per country
}
DRAFT_TTL_SECONDS = 86_400

# ---- HTTP / API ------------------------------------------------------------------------------------------------------
CORS_ALLOW_ORIGINS = ["http://localhost:3000", "http://localhost:5173"]   # add the UI's origin here when it is served elsewhere
API_AUTH_PUBLIC_PATHS = ("/", "/health", "/ready", "/auth/config")       # never need a session token (probes, and the page asking how to sign in)
API_AUTH_PROTECT_DOCS = False                                            # True: the interactive docs need a session token as well
# The interactive docs (/docs, /redoc) load their scripts and styles from a public CDN by default. On a network that cannot reach it the page stays blank:
# set these to copies the network can reach (an internal mirror, or the same files served by your own host). Empty = FastAPI's default CDN address.
DOCS_SWAGGER_JS_URL = ""
DOCS_SWAGGER_CSS_URL = ""
DOCS_REDOC_JS_URL = ""
JWT_ALGORITHMS = ("HS256",)                                              # the only signing algorithm accepted ("none" and RS*/ES* are refused)
JWT_USER_ID_CLAIM = "userId"                                             # claim holding the platform's user id (required)
JWT_EMAIL_CLAIM = "email"                                                # claim holding the user's e-mail (optional; shown in the UI, never logged)
JWT_COOKIE_NAME = "modelos_access_token"                                 # the cookie the platform sets with the session token; the browser sends it on every call
JWT_LEEWAY_SECONDS = 30                                                  # clock skew tolerated between the platform pod and this one
JWT_MIN_LENGTH = 32                                                      # a signing secret shorter than this many bytes is accepted but logged as a warning
RUNTIME_DATA_DIR = "runtime_data"                                        # relative to the project root, or absolute
MAX_CSV_BYTES = 10 * 1024 * 1024
# True: a CSV schema upload is accepted for every industry/domain, including those that have registered MongoDB source documents
# (the uploaded variables are then the approved schema). False: refuse CSV for source-backed domains, as before.
CSV_IMPORT_ALLOW_SOURCE_BACKED = True
INDUSTRY_SOURCE_MAX_JSON_BYTES = 8 * 1024 * 1024
SEED_REFERENCE_DATA = True                                               # insert the bundled catalog / lexicon rows MongoDB lacks
DOMAIN_LEXICON_CACHE_SECONDS = 60
COUNTRY_LIMITS_CACHE_SECONDS = 60                                        # how long a country's rail limits are kept before MongoDB is read again

# ---- Logging / tracing (core/observability.py) ----------------------------------------------------------------------------
# Optional environment overrides, handy to flip without a rebuild: LOG_LEVEL (e.g. DEBUG) and LOG_FORMAT (json | text).
LOG_LEVEL = "INFO"
LOG_FORMAT = "auto"                              # auto: JSON lines when running on Cloud Run (K_SERVICE is set), readable text otherwise
LOG_MAX_MESSAGE_CHARS = 20_000                   # one log entry is cut here (Cloud Logging refuses entries above 256 KB)
LOG_QUIET_LOGGERS = ("httpx", "httpcore", "urllib3", "pymongo", "google_genai", "google.auth", "asyncio")   # chatty libraries kept at WARNING
LOG_QUIET_PATHS = ("/health", "/ready")          # probe calls: their access-log line is written at DEBUG unless they fail

# ---- Caches ----------------------------------------------------------------------------------------------------------
RUNTIME_CACHE_MAX_ITEMS = 256
PROPOSAL_CACHE_TTL_SECONDS = 1_800
SOURCE_CATALOG_CACHE_TTL_SECONDS = 60

# ---- Public egress IP diagnostics (shown to help with MongoDB IP allow-lists) -----------------------------------------
PUBLIC_EGRESS_IP = ""                                                    # set to skip the lookup
PUBLIC_EGRESS_IP_URL = "https://api.ipify.org?format=text"
PUBLIC_EGRESS_IP_TIMEOUT_SECONDS = 2.5
PUBLIC_EGRESS_IP_CACHE_TTL_SECONDS = 900.0

# ---- Proposal (variable selection) -----------------------------------------------------------------------------------
JSON_SOURCE_LLM_CATALOG_LIMIT = 1_200
JSON_SOURCE_LLM_FIELDS_PER_MODEL = 12
SCHEMA_MAX_VARIABLES = 60                      # variables per proposal, DB variables included
SCHEMA_MIN_VARIABLE_SCORE = 42.0
PROPOSE_LLM_ADVISOR = True

# ---- ER model generation (core/er_*.py) ------------------------------------------------------------------------------
ER_MAX_SOURCES = 10                            # CSV / JSON / SQL files (or pasted texts) in one request
ER_MAX_SOURCE_BYTES = 2 * 1024 * 1024          # one source
ER_MAX_TOTAL_BYTES = 6 * 1024 * 1024           # all sources of one request together
ER_DIGEST_MAX_CHARS = 60_000                   # what the model is shown of the sources (a structure summary, never the whole file)
ER_CSV_SAMPLE_ROWS = 50                        # rows of a CSV read to infer column types and key columns
ER_JSON_SAMPLE_ITEMS = 50                      # array items read to infer a JSON structure
ER_JSON_MAX_DEPTH = 8
ER_MAX_ENTITIES = 80                           # an ER model larger than this is refused
ER_MAX_ATTRIBUTES = 120                        # attributes in one entity
ER_NOTES_MAX_CHARS = 2_000                     # the person's free-text hint to the model
ER_LLM_TIMEOUT_MS = 120_000                    # one model call that drafts a model
ER_LLM_REPAIR_ROUNDS = 1                       # extra calls that send the model's own validation errors back (0 = none)
ER_DATA_DEFAULT_ROWS = 50                        # rows per entity when the request does not say
ER_DATA_MAX_ROWS_PER_ENTITY = 20_000             # one table of generated data
ER_DATA_MAX_TOTAL_ROWS = 100_000                 # all tables of one request together
ER_DATA_MAX_CHOICES = 50                         # values of one choice rule
ER_DATA_LLM_TIMEOUT_MS = 90_000                  # the one model call that picks realistic value rules
ER_SAMPLE_DEFAULT_ROWS = 12                      # rows per table of a generated sample input
ER_SAMPLE_MAX_ROWS = 200
ER_SAMPLE_MAX_TABLES = 8                         # tables the model is asked to design for one sample
ER_SAMPLE_CACHE_SIZE = 32                        # designed samples kept in memory, so CSV, JSON and SQL of one scenario cost one design
ER_SCENARIO_MAX_IDS = 12                          # scenarios + journeys that one ER model may be drafted from
ER_SCENARIO_BRIEF_MAX_CHARS = 6_000               # what the model reads about them (catalog text, clipped)
ER_SCENARIO_MAX_TABLES = 10                       # tables the model is asked to design when there are no files to read
ER_RELATIONSHIPS_MAX_CHARS = 4_000                # the person's own list of relationships, one per line
ER_RULES_MAX_CHARS = 3_000                        # the person's business rules, one per line
ER_MAX_RULES = 30                                 # business rules kept in one model
ER_FANOUT_MAX = 1000                              # children one parent row may be given by a relationship's min/max
ER_FANOUT_MAX_GROUPS = 20                         # parent values a relationship can give their own number of children
ER_REPORT_SAMPLES = 5                             # offending rows quoted for each failed check in a data report
ER_REPORT_ROWS = 100                              # offending rows a data report points at (by position) for each failed check
ER_PROFILE_MAX_ROWS = 20_000                      # rows of an uploaded CSV / JSON collection read to profile its columns
ER_PROFILE_MAX_VALUES = 12                        # most frequent values kept for a low-variety, non-sensitive column

# ---- Generation spec design ------------------------------------------------------------------------------------------
SPEC_LLM_TIMEOUT_MS = 240_000                  # one model call that designs a spec
SPEC_REVIEW = True                             # a second model reads a sample of the data and reports what looks wrong
SPEC_COMPILE_BUDGET_SECONDS = 1_200            # the longest a design may take across its repair rounds
SPEC_REFINE_MODE = "background"                # background | inline | off
SPEC_GENERATE_WAIT_SECONDS = 20                # how long one /scenario/generate request waits for an unfinished spec
SPEC_DESIGN_SECONDS = 720                      # no further model round is begun that would end beyond this
SPEC_SETTLE_SECONDS = 180                      # a spec with open errors is refined at most this long before it is served
SPEC_SERVE_EARLY = True                        # serve a first spec with no open error at once
SPEC_FIRST_SERVE_SECONDS = 420                 # repair rounds before the first serve may run only inside this window
SPEC_WARM_ON_PROPOSE = True                    # start designing the spec as soon as a proposal is made
SPEC_DRAFT_HARD_SECONDS = 480                  # no model call of the first design (author, expectations, repair, review) runs past this; a call is cut to fit

# ---- Generation and quality ------------------------------------------------------------------------------------------
MIN_LOGIC_QUALITY_PERCENT = 90.0
OPEN_BOUND_SPAN_INT = 30                       # span used when a numeric range has a lower bound but no upper bound
OPEN_BOUND_SPAN_FLOAT = 500.0
GENERATION_MAX_ATTEMPTS_PER_RECORD = 8         # 1..20
AGENTIC_REQUIRE_CLEAN_RECORDS = True
AGENTIC_REQUIRE_EXACT_RECORD_COUNT = True
AGENTIC_LLM_QA_MODE = "off"                    # semantic Gemini QA is opt-in: it makes one request per record chunk
QA_LLM_MODE = "off"
QA_LLM_CHUNK_SIZE = 10
