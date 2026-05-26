# Attempts log

One line per autoresearch round. The transactional record; the durable
artefact is `ledger.md`.

## Schema

`<attempt_id> | <date> | <one-line proposal> | <ledger refs> | <result> | <artifact path>`

`<result>`: `success`, `null`, `killed:nan`, `killed:wallclock`,
`killed:no-progress`, `error`.

## Entries

(empty; populated by the runner role per round)
