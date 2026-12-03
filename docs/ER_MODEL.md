# ER model generation

Turns catalog scenarios, the structure of CSV / JSON / SQL files, or both, into an editable entity-relationship (ER) model with the LLM,
then generates data for the model.

| Endpoint | What it does |
|---|---|
| `GET /er/styles` | The modelling styles and which can be used now. Only `er` is available; `snowflake` is listed as not available yet. |
| `POST /er/generate` | Drafts a model from scenarios, from uploaded files, or from both. Nothing is stored. |
| `POST /er/validate` | Checks a model a person has edited (entities, relationships, business rules). No LLM call. |
| `POST /er/generate-data` | Rows for every entity of a model, foreign keys drawn from real parent rows, business rules enforced. |
| `POST /er/check-data` | Scores any set of tables against a model: foreign keys, keys, children per parent, business rules, date order. No LLM call. |
| `GET /er/self-check` | Controlled experiments on the generator (exact counts, hierarchy, counts that depend on a parent attribute, date order, repeatability). |
| `POST /er/sample` | Example upload files (CSV / JSON / SQL) made from a catalog scenario, to show what can be uploaded. |

All need the API token like every other route.

## Where a model comes from

Scenarios generate **models**, not data files. A model can be drafted three ways, chosen by what the request contains:

| Request has | The LLM is told to | Entities not in the files |
|---|---|---|
| scenarios only | design the entities, attributes and relationships a source system would hold for them | all are `origin: "scenario"` |
| files only | read the files and not invent anything | none |
| both | read the files, then add only what a chosen scenario needs and the files lack | added ones are `origin: "scenario"` and listed as a warning |

`origin` is `input` (the files, or the person's own entry) or `scenario` (added for a scenario). The UI marks the second kind, so it is clear what
came from the uploaded data and what was added.

## `POST /er/generate`

```json
{
  "scenarioIds": ["LB-02"],
  "journeyIds": ["low-balance-top-up"],
  "inputType": "csv | json | sql",
  "sources": [{ "name": "file name or label", "content": "the text of the file" }],
  "relationships": "orders.customer_id -> customers.customer_id",
  "rules": "Loan amount is at most 10 times annual income.",
  "modelStyle": "er",
  "modelName": "optional",
  "notes": "optional free-text hint about the data"
}
```

At least one of `scenarioIds`, `journeyIds` or `sources` is required. `inputType` is required when `sources` is sent and applies to all of them.
At most `ER_SCENARIO_MAX_IDS` scenario/journey ids; a journey covers all its scenarios. The scenario briefing sent to the LLM is read from the catalog
(`core/er_scenarios.py`) and clipped to `ER_SCENARIO_BRIEF_MAX_CHARS`.

**Files.** `csv`: each source is one table (header row required). `json`: each source is a collection, one object, JSON Lines, or a JSON Schema; several files
are several collections, and one nested document becomes related entities. `sql`: CREATE TABLE statements, plus PRIMARY KEY / FOREIGN KEY / UNIQUE added by
ALTER TABLE; everything else is ignored. The model is never shown whole files: it gets a structure summary (columns, inferred types, nesting, declared keys) of
at most `ER_DIGEST_MAX_CHARS`. Limits are `ER_*` in `config/constants.py`.

**Declared relationships (encouraged).** `relationships` is one join per line, `child.column -> parent.column` (also `<-`, "references", `1:N`, `N:M`,
"one-to-many", `(one-to-one)`). What the person declares is a fact and wins over the LLM, like the keys in SQL; a column named there that the files
lack is added, and a line that names an unknown table or column is skipped with a warning. Without them, the model works the joins out (below).

**Discovered relationships.** For CSV and flat JSON the service profiles every column (up to `ER_PROFILE_MAX_ROWS` rows) and looks for inclusion
dependencies: a column whose values all appear in another table's unique column, where the names also say they are keys. A link found this way is added only
when the draft missed it, and is a warning so it can be checked.

**Profile.** Each attribute of a file-based model carries a `profile` (`rows`, `distinct`, `nullRate`, `min`, `max`, `values`: the most frequent values of a
low-variety column, at most `ER_PROFILE_MAX_VALUES`). **Sensitive columns** (by name, or by value: e-mail, phone, national id, card number by Luhn check, name, address,
date of birth) are flagged `sensitive` and keep no values and no range, so personal data is not carried into the model or copied into generated data.

**Business rules.** `rules` is plain words, one per line. The LLM turns them into `model.rules`: `attribute op otherAttribute × factor` or `attribute op value`
(`<` `<=` `>` `>=` `=` `!=`). Keys cannot be a rule's subject. At most `ER_MAX_RULES`. `/er/validate` checks them (unknown attribute, comparison missing, bad operator).

Reply: `model` (`entities` → `attributes`, `relationships`, `rules`, `scenarios`, `style`, every item with a stable `id`), `issues` (`severity` error/warning, `message`,
and the ids it concerns), `inputSummary` (what was read from each source, scenarios used, declared and discovered links, rules) and `generatedBy` (the LLM).

Cardinality is read from `fromEntity` to `toEntity`: `one_to_many` means one `from` row to many `to` rows, and the foreign key is the `toAttribute`.
A foreign key is not stored on an attribute: an attribute is one when a relationship names it on its many side.

Errors: `400` the input cannot be read as that type or a scenario request is unusable, `404` a scenario or journey is not in the catalog, `413` over the size
limits, `422` the model style is unknown or not available yet, `502` the LLM gave nothing usable (or the provider failed), `503` no `GEMINI_API_KEY`.

## `GET /er/styles`

```json
{ "default": "er", "styles": [ { "id": "er", "label": "Entity-relationship", "description": "...", "available": true },
                               { "id": "snowflake", "label": "Snowflake (dimensional)", "description": "...", "available": false } ] }
```

Only `er` is built. `snowflake` is registered in `core/er_styles.py` so the UI can show it and the API can answer clearly (`422`) if it is asked for. To build it:
set `available`, add its drafting guidance (a fact entity with measures, dimensions split into sub-dimensions), fill `ErEntity.kind` (`fact` / `dimension`) and check it
in `validate_model`, and let data generation read `kind` (dimensions first, then the fact rows that point at them; the foreign-key order already gives this).

## `POST /er/generate-data`

Generates synthetic rows for **every entity of a model at once**, with each foreign key pointing at a real parent row. It does not use the
scenario engine (`/scenario/generate`), which makes one flat table per scenario and has no notion of a foreign key; and it stores nothing.

```json
{
  "model": { "...": "an ER model, as returned by /er/generate and edited" },
  "rowCounts": { "<entityId>": 200, "<entityId>": 1000 },
  "defaultRows": 50,
  "seed": 42,
  "asOf": "2026-06-01T00:00:00Z",
  "nullRate": 0.05,
  "useLlm": true,
  "useProfile": true,
  "context": "optional: what the data is about",
  "rules": [ { "entityId": "...", "attributeId": "...", "kind": "choice", "choices": [ { "value": "gold", "weight": 2 }, { "value": "silver" } ] } ]
}
```

Only `model` is required. `useProfile` (default true) makes values follow what the uploaded data showed (see Profile above); `context` is
what the data is about, shown to the LLM when `useLlm` is set, and when it is empty and the model carries `scenarios` they are read from the catalog. An entity missing from `rowCounts` gets `defaultRows` (`ER_DATA_DEFAULT_ROWS`). Limits: `ER_DATA_MAX_ROWS_PER_ENTITY`
per table and `ER_DATA_MAX_TOTAL_ROWS` per request.

How a request is served:

1. **Links.** Each relationship becomes (parent, child, the child's foreign-key attribute, the parent attribute it points at). A relationship
   that names no foreign-key attribute, or a many-to-many one with no junction entity, is reported in `issues` and links nothing.
2. **Rules.** Every attribute gets a rule (`field rules`: how its values are chosen; not to be confused with the model's business rules) (`sequence`, `uuid`, `choice`, `integer`, `decimal`, `boolean`, `date`, `datetime`, `semantic`,
   `pattern`, `constant`). Strongest first: the caller's `rules`, then the LLM's (only with `useLlm`, one call per request, never rows), then
   rules inferred from the attribute's type and name. A rule from outside is checked: a foreign key cannot be given a rule; a primary key can only
   be a sequence, uuid or pattern; reversed bounds are repaired; anything else that does not fit is ignored and listed in `issues`.
   With `useProfile`, an attribute that has a profile gets a `choice` rule from its observed values, or a numeric range from its observed min/max, and
   its own empty share; a sensitive attribute never does. If the LLM call fails, generation carries on with inferred rules and says so.
3. **Rows.** Columns that are not foreign keys are generated first (primary and unique values are guaranteed distinct). Then each foreign key is
   drawn from the keys the parent really generated: every parent gets a child when there are enough children, a few parents get many
   (skewed), a one-to-one link never reuses a parent, a self-reference points at an earlier row, and a junction entity's combination of key
   columns stays unique. An end date is never before its start date; an e-mail is built from the first and last name in the same row.
4. **Business rules.** After the tidy pass, rows that break a rule of `model.rules` are repaired (the compared value is moved, never a key), and every rule is
   measured afterwards.
5. **Check.** The result is verified from the rows themselves and returned as `check`: orphan counts per relationship, repeated keys, empty
   required values, and `ruleChecks` (per business rule: rows evaluated, rows that break it, rows repaired, `applied`, `ok`). A rule that cannot be applied to the
   model is `applied: false` and explained in `issues`; it does not fail the check. `check.ok` is false only if the generator got it wrong; the UI shows it.

Same model + `seed` + `asOf` gives the same rows. Every column has its own random stream, so editing one attribute does not reshuffle the others.
Dates are relative to `asOf` (the current time when absent), so keep `asOf` too if a dataset must be reproduced later.

**How many children each parent gets.** By default a child table's rows are spread over its parents unevenly (every parent gets one when there are enough children,
a few get many). To control it, set on a one-to-many (or many-to-one) relationship:

```json
{ "id": "rel_1", "fromEntity": "customer", "toEntity": "subscription", "cardinality": "one_to_many", "fromAttribute": "customer_id", "toAttribute": "customer_id",
  "minChildren": 1, "maxChildren": 1,
  "fanOutBy": "<id of customer.plan_kind>",
  "fanOutGroups": [ { "value": "prepaid", "minChildren": 1, "maxChildren": 1 }, { "value": "postpaid", "minChildren": 2, "maxChildren": 4 } ] }
```

`minChildren` and `maxChildren` go together (the same number means exactly that many; both ends included). `fanOutBy` is an attribute of the **parent** (not a key)
and `fanOutGroups` give a parent with that value its own range; a parent whose value matches no group uses `minChildren` / `maxChildren` (exactly one child when
only groups are given). The child entity's row count is then the **sum over its parents**, so a `rowCounts` entry for it is ignored (and said so in `issues`), and the
same applies down a chain (100 customers, 1-3 subscriptions each, 1 SIM per subscription, 10-20 usage rows per SIM). The numbers are drawn from the seed. If a chain would
exceed `ER_DATA_MAX_ROWS_PER_ENTITY` / `ER_DATA_MAX_TOTAL_ROWS` the request is refused with `422` before any rows are made. It does not apply to one-to-one links, to
a self-reference, or to a child that already has another driving link (a warning says which is used). `/er/validate` rejects a half-set range, `min` above `max`, a
group-by attribute that is not in the parent or is a key, and a group with no value.

**Rules across a relationship.** A business rule with `viaRelationship` (a relationship id that leads from the rule's entity, the child, to its parent) compares each
row with the parent row its foreign key names: `{ "entityId": "sim", "attributeId": "activation_date", "op": ">=", "viaRelationship": "rel_sub_sim", "otherAttributeId": "start_date" }`
is "a SIM is activated on or after its subscription starts". Two rules on the same attribute make a window ("usage on or after the start" and "on or before the end"):
a repaired value is drawn inside the window, not pushed to one edge, and a row whose window is empty (the parent's end before its start) is left as it is and reported.
One hop only; a rule with the parent's grandparent is not supported. Rules across a relationship are reported under `temporal` when they compare dates or times.

**Derived totals.** A rule with `sumOfAttributeIds` is "attribute = the sum of these attributes of the same entity": `{ "entityId": "invoice", "attributeId": "total_amount", "op": "=", "sumOfAttributeIds": ["base_amount", "addon_amount", "tax_amount"] }`.
The total is computed from the parts (an empty part counts as zero; a row whose parts are all empty keeps its total), never the other way round, and it is set last, after every other rule. `op`, `value` and `factor` are ignored.
All of the attributes must be numbers and none may be a key; `/er/validate` rejects a total that includes itself.

Reply: `tables` (`entityId`, `entityName`, `columns`, `rowCount`, `rows` as objects keyed by column name), `check`, `report` (the scorecard below), `rules` (the rule used for every
attribute and where it came from: `inferred`, `ai` or `user`), `issues`, `seed`, `asOf`, `totalRows`, `rulesFrom`, `scenariosUsed` (catalog scenarios given to the LLM) and `profileUsed` (attributes that followed the uploaded data).

Errors: `422` the model has errors (listed under `detail.issues`), a row count is out of bounds or names an entity that is not in the model, or
a required foreign key has a parent with no rows. Nothing needs a database or an API key unless `useLlm` is set (and then only for the rules).

## The data report (`report`, and `POST /er/check-data`)

`POST /er/generate-data` returns `report`, and `POST /er/check-data` returns the same report for tables you send (`{ "model": {...}, "rows": { "<entity id>": [ { "column": value } ] } }`, the shape of
`tables[].rows`). It is measured from the rows, and every check comes from the model, so a new relationship or rule is checked with no configuration.

| Category | What is checked | Counts |
|---|---|---|
| `referential` | every foreign-key value has a parent row (orphans) | foreign-key values |
| `keys` | a primary key or unique column does not repeat; a composite key's combination does not repeat; a required value is never empty | values / rows |
| `cardinality` | a one-to-one link has at most one child; where a relationship sets a number of children per parent, every parent is inside its range (per group too). With no range set, the spread (fewest, average, most) is reported as `info` and nothing is judged. A many-to-many link with no junction is `skipped` | parent rows |
| `rules` | business rules of one entity, or across a relationship | rows |
| `temporal` | the same, for rules that compare dates or times | rows |

Each `checks[]` item has `status` (`pass`, `fail`, `info`, `skipped`), what was `evaluated`, how many `violations`, a `detail` and up to `ER_REPORT_SAMPLES` offending rows in words. It also says where to look: `entityId` and `rows` (`[{ row, column }]`: the first `ER_REPORT_ROWS` offending rows by 0-based position in that entity's rows, and the column to blame when there is one), `relationshipId` and `ruleId`, so a client can open the rows or the part of the model the check is about. For people who do not know database words, each check also carries `headline` (the result as one plain sentence: "2 Devices point to a Contract that does not exist") and, when it failed, `advice` (what it means). The category labels are plain too: "Links between tables", "No repeats or blanks", "Number of linked records", "Your rules", "Dates in order". Each category has a
`passRate` (the share of what was evaluated that passed; `null` when nothing was evaluated). There is no single overall number on purpose: it hides which kind of problem there is.
`report.ok` is false when any check failed. `check` (orphans, repeated keys, empty values, rules) is unchanged and still returned.

`GET /er/self-check` runs built-in experiments that ask for something exact and count what comes back, independently of the report: 100 parents with exactly 2 children each give 200 children;
a hierarchy with 1-3 / 1 / 10-20 children per level stays inside the ranges that follow; counts depend on a parent attribute; a child's date lies inside its parent's lifetime; a total equals the sum of its parts; the same seed repeats.

## `POST /er/sample`

**Example files to upload.** Makes CSV, JSON or SQL for a scenario (or a whole journey) of the data-generation catalog, to show what can be uploaded and to try
the feature. These are inputs for `POST /er/generate`, not the product: scenarios generate models, and the user's own files generate them too. Nothing is written
down in the code or the UI.

```json
{ "inputType": "csv", "scenarioId": "LB-02", "rows": 12, "seed": 1, "relationships": "declared", "layout": "files" }
{ "inputType": "json", "journeyId": "low-balance-top-up", "layout": "single" }
```

Send `scenarioId` or `journeyId` (a journey covers all its scenarios), not both. `rows` is per table (default `ER_SAMPLE_DEFAULT_ROWS`, at most `ER_SAMPLE_MAX_ROWS`).

* `relationships`: `declared` (default, recommended) writes the joins out: SQL gets `FOREIGN KEY`s; CSV and JSON get a `relationships.txt` (comments, then
  `child.column -> parent.column` lines) and the same lines in `relationshipsText`, ready for the `relationships` box. `implied` leaves the joins to column names.
* `layout`: `files` is one file per table; `single` (JSON only) is one nested document with the children inside their parents and the foreign-key column
  removed, to show that nested input works.

1. The scenario is read from the catalog (`/catalog/*`) by the same module that `POST /er/generate` uses for scenarios.
2. The LLM designs the tables with the same prompt and normaliser as a scenario-only model (one repair round).
3. `core/er_datagen.py` fills the tables (value rules chosen by the LLM from the scenario text, or inferred when that call fails), so foreign keys match.
4. The files are rendered as above.

Reply: `sources` (`name`, `content`), `notes` (what the data is: put it in the `notes` of `POST /er/generate`), `relationshipsText`, `relationships`, `layout`,
`scenario`, `tables` (rows per table), `issues`, `designedBy`. `relationships.txt` is not a table: the UI puts its lines in the relationships box and does not send it as a source.
A design is kept in memory per (scenario, rows, seed) (`ER_SAMPLE_CACHE_SIZE`), so CSV, then JSON, then SQL of one scenario cost one design; another `seed` gives a
different sample. Errors: `404` the scenario or journey is not in the catalog, `400` neither id was sent, `502` the LLM gave nothing usable, `503` no `GEMINI_API_KEY`.
Without a key there are no examples, because there is nothing to design them with.

## How it stays honest

* No entity, column or relationship is written by the service: all of it comes from the LLM's reading of the input and the scenarios.
* The draft is normalised and validated; problems (an unknown entity in a relationship, a duplicate name) go back to the LLM once
  (`ER_LLM_REPAIR_ROUNDS`).
* For SQL the declared schema wins: a table, column, type, key or foreign key the draft dropped or changed is restored, and each correction
  is a warning in `issues`.
* Relationships the person declares are applied as given; discovered ones only when the draft missed them, and both are listed so they can be checked.
* Entities added for a scenario are marked `origin: "scenario"`, so they are never mistaken for something in the uploaded data.

## What is not built yet

From the intake research (profiling, relationship discovery, PII classification, business rules, generation strategy, quality and privacy validation):
a data dictionary upload; profiling of SQL `INSERT` data and of nested JSON; sensitivity classes beyond the name/value heuristics and per-column
generation policy; distribution-fidelity and re-identification checks on the generated data; the `snowflake` style. The contract leaves room for them
(`style`, `ErEntity.kind`, `ErAttribute.profile`).
