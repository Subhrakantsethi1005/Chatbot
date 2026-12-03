# Knowledge-base pipeline: how it works

The pipeline keeps the chatbot's knowledge base up to date without ever putting a
broken, poisoned or worse version in front of learners.

```
dataset/ ──► find new / changed files ──► read and check ──► mask personal data ──► merge, remove repeats
                     │                         │                                         │
                     │ copies skipped          └──► kb_data/quarantine/ (file + reason)  ▼
                     ▼                                                         new version v00N
             no change → nothing to do                                                   │
                                                                   quality tests vs the live version
                                                                     │ worse → rejected + alert
                                                                     ▼ approved
              waits ──(maintenance window)──► goes live ──► health checks for 5 minutes ──► stable
                                                                     │ a check fails
                                                                     ▼
                                                        automatic rollback + alert
```

Everything is in `src/main.py` (sections 1-13). All tests are in `tests/test_main.py`.

| Section of `src/main.py` | What it does |
|---|---|
| 1 Settings and errors | reads `config/pipeline.toml`, simulated outages for drills |
| 2 Time | real or simulated clock, maintenance-window check |
| 3 Saving and reading files | safe JSON saving, `.jsonl` logs, file fingerprints |
| 4 Security | prompt-injection check, personal-data masking |
| 5 Reading FAQ files | reads and checks CSV files (UTF-8 or Windows-1252) with pandas |
| 6 Search and answers | scikit-learn TF-IDF search; answer or pass to staff |
| 7 Quality tests | accuracy, grounding and the rules for rejecting a version |
| 8 Monitoring and alerts | event log, metric summaries, alerts |
| 9 Access control | roles, hashed tokens, lockout, audit log |
| 10 The update pipeline | updates, versions, activation, health watch, rollback, scheduler |
| 11 Chat service | answers questions for the web app and the `ask` command |
| 12 Command line | `python src/main.py <command>` |
| 13 Web app | Chat and Monitoring pages (`streamlit run src/main.py`) |

## Requirements and how they are met

| Requirement | How | Tests (`tests/test_main.py`) |
|---|---|---|
| Process only new or modified documents | Each version remembers a fingerprint of every file. Unchanged files are not read again; their entries are copied from the last version. Deleted files' entries are removed. Nothing changed → no new version. | section 1 |
| Detect duplicates | A file with the same content as another (even with Windows line endings) is skipped and reported. A file that only repeats questions already in the knowledge base (same rows in another order, other capital letters or spacing) is reported as a duplicate too, and no new version is made. Repeated questions are removed; the same question with a different answer is a *conflict* and the newest file wins. | section 2 |
| Quarantine invalid files | Empty, binary, unsupported, too large, broken CSV, missing columns, empty answers and prompt-injected files are moved to `kb_data/quarantine/` with a `.reason.json`. If a good file turns bad, its last good answers stay live. Put a fixed file back in `dataset/` and the next update uses it. | section 3 |
| Versions and rollback | Each update is a folder `kb_data/versions/v00N/`. A checksum detects damaged or hand-edited files. `rollback` goes back to the previous version or to `--to v00N`; rejected and rolled-back versions cannot be used. | section 4 |
| Quality tests before activation | Every new version answers the questions in `config/eval_set.jsonl`. **Accuracy** = share of tests passed (right answer, or handed to staff for off-topic questions). **Grounding** = of the answers given, the share backed by the right FAQ entry. A version is rejected if either is below the minimum **or lower than the live version**, if personal data or injection text is left in it, or if it has the same content as a version that was rolled back. | section 5 |
| Configurable schedule | `[schedule] update_time`. If the scheduler was off at that time, the missed update runs when it starts. | section 6 |
| Retry after 15, 30 and 60 minutes | A failed update (outage, missing folder, error) is retried after 15, 30 and 60 minutes; after the 4th failure it gives up until the next scheduled update and raises a critical alert. Rejected updates are not retried. The live version is never touched. | section 6 |
| Activate only in the maintenance window | Approved versions wait; the scheduler puts them live when the window opens (it may cross midnight). A newer approved version replaces a waiting one. `activate` outside the window is refused. | section 6 |
| Automatic rollback within 5 minutes | Right after going live, and every 30 s for 5 minutes, the version is checked: it must load without damage, answer 5 of its own questions quickly, and live chats must not fail too often. A failed check rolls back to the previous version and raises a critical alert. After 5 minutes the version is marked stable. | section 7 |
| Access control | Roles viewer / operator / admin. Random tokens, stored only as SHA-256 hashes. 5 wrong tokens in 10 minutes lock that client out for 15 minutes. Every decision goes to `logs/audit.jsonl`. Learners can chat without a token (`allow_anonymous_chat`). | section 8 |
| Prompt-injection protection | A list of known trick phrases ("ignore previous instructions", "reveal your system prompt", ...), also checked after removing invisible characters and undoing look-alike letters (`1gn0re`). Applied to every FAQ row (file quarantined) and every question (refused and logged). | section 9 |
| Sensitive-data masking | E-mail, phone, card, Aadhaar, PAN and passwords/API keys become `[EMAIL]`, `[PHONE]`, ... in FAQ files, in questions before they are searched or logged, and in answers. Numbers inside web links are left alone. | section 9 |
| Monitoring | `logs/events.jsonl` → `metrics`: average and p95 latency, error rate, escalation rate, confidence, blocked questions, updates, rollbacks, health checks, denied access. Alerts in `logs/alerts.jsonl` (repeated chat alerts are muted for 30 minutes). Escalated questions (masked) in `logs/escalations.jsonl`. Dashboard: the **Monitoring** page. | section 10 |
| Service outages | Missing sources or a failing step → the update fails safely and is retried. If storage fails while chatting, the bot keeps answering from the version it already loaded ("degraded mode"); with nothing loaded it hands the question to staff. If the last version's files are lost or damaged, the next update rebuilds from every source file (critical alert). If `state.json` is damaged, the backup copy `state.backup.json` is used (critical alert). Only one update runs at a time: a second one gets `"status": "busy"` (lock file `kb_data/update.lock`). | sections 6, 10 and 11 |

## Trying the evaluation scenarios

`--now` sets the time and `--faults` pretends an outage
(`read_sources`, `build_index`, `save_version`, `health_check`, `load_version`;
`name=2` fails twice, `name=always` keeps failing).

Try them on a **copy** of the project folder, because the drills add files to `dataset/`.

```bash
export KB_TOKEN=<admin token>          # PowerShell: $env:KB_TOKEN = "<admin token>"

# First build inside the window -> "activated"
python src/main.py --now 2026-11-24T01:30 update

# Duplicate document: the same FAQ under another name -> "duplicate_files", no new version
cp dataset/dataset.csv dataset/dataset_copy.csv
python src/main.py --now 2026-11-24T01:40 update

# Failed update: build outage -> exit code 4, "next_retry" 15 minutes later
printf 'question,answer\nDo you have a mobile app?,"Yes, on Android."\n' > dataset/app.csv
python src/main.py --faults build_index=always --now 2026-11-24T01:45 update

# Health failure right after going live -> "rolled_back" + automatic_rollback alert
python src/main.py --faults health_check=always --now 2026-11-24T02:05 update

# Outside the maintenance window -> "pending_activation"; activate is refused
printf 'question,answer\nWhere is your office?,"We are fully online."\n' > dataset/office.csv
python src/main.py --now 2026-11-24T14:00 update
python src/main.py --now 2026-11-24T14:00 activate

# Simulated night: the waiting update goes live at 01:00, health checks every 30 s
python src/main.py --now 2026-11-25T00:55 scheduler --steps 20

# Unauthorised access -> exit code 2; 5 wrong tokens lock the client out
python src/main.py --token wrong status

python src/main.py versions
python src/main.py alerts
```

Exit codes: `0` ok, `1` error, `2` access denied, `3` update rejected, `4` update failed.

## Operating notes

* **First run.** `create-admin` makes the first admin token (only while there are no users).
  Keep it in a password manager; it is never shown again.
* **Scheduler.** Run `python src/main.py scheduler` as a background task (Task Scheduler on
  Windows). It needs an operator or admin token in `KB_TOKEN`.
* **Adding knowledge.** Add or edit CSV files in `dataset/`. The next update picks up only
  what changed. Check `status` and `alerts` afterwards.
* **Quality tests.** Add questions to `config/eval_set.jsonl` when you add important FAQs, so
  later updates cannot quietly break them.

## Known limitations

* The search compares pieces of words, not meaning. It passes all 35 quality tests on the
  real FAQ, but heavily reworded questions can still miss (and are passed to staff), and
  similar-looking questions can occasionally get the wrong answer. Matching by meaning would
  fix this and is planned.
* The prompt-injection check is a list of known phrases: it stops the common and disguised
  ones tested here, not every possible attack.
* Old versions are kept until you delete them from `kb_data/versions/`.
* Logs are files on one computer; several servers would need a shared log store.
