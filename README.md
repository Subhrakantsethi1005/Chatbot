# Customer Service Chatbot with a Knowledge-Base Pipeline

A Q&A chatbot for an e-learning company (Nullclass) that sells data courses and
virtual internships. Learners ask questions in a Streamlit app and get answers
from the company's FAQ sheet; questions the bot is not sure about are passed to
the support team.

## Internship tasks at a glance

All tasks are built on the training project: the same chatbot and the same FAQ
dataset (`dataset/dataset.csv`).

| Task | What was built | Code | Details | Tests |
|---|---|---|---|---|
| 1. Knowledge-base update pipeline | Versioned, tested updates of the FAQ; maintenance window; automatic rollback; monitoring | `src/main.py` | [PIPELINE.md](docs/PIPELINE.md) | 92 |
| 2. Support tickets | Unsolved chats become tickets with priority, SLA in working hours and routing | `src/tickets.py` | [TICKETS.md](docs/TICKETS.md) | 68 |
| 3. Customer files (OCR) | Read invoices, screenshots and PDFs and compare them with the customer's message | `src/evidence.py` | [FILES.md](docs/FILES.md) | 30 |
| 4. Policy documents (RAG) | Answers from the right document version, always with its source | `src/policies.py` | [POLICIES.md](docs/POLICIES.md) | 39 |
| 5. Mood and escalation | Mood of every message; unhappy or high-risk chats are escalated | `src/sentiment.py` | [SENTIMENT.md](docs/SENTIMENT.md) | 45 |
| 6. Indian languages and sessions | English, Hindi, Odia and Bengali (also in English letters); 30-minute sessions | `src/languages.py` | [LANGUAGES.md](docs/LANGUAGES.md) | 43 |

All 317 tests pass (`python -m pytest`).

## How it works

The knowledge base is kept up to date by a pipeline that only processes new or
changed files, detects duplicates, quarantines invalid files, keeps numbered
versions with rollback, runs quality tests before an update goes live, activates
updates only in a maintenance window, rolls back automatically when health checks
fail, and monitors latency, failures, confidence and escalations.
See **[docs/PIPELINE.md](docs/PIPELINE.md)** for how each part works.

When the chatbot cannot solve a problem, the conversation becomes a **support
ticket**: details are extracted (missing ones are asked for), the priority is
calculated, the ticket goes to an agent with the right skill, and the SLA
deadline is watched in working hours (75% warning, escalation after a breach).
Duplicates are merged, related reports grouped and unrelated issues separated.
See **[docs/TICKETS.md](docs/TICKETS.md)**.

Customers can also **send a screenshot, invoice, PDF or product photo**. The
chatbot reads it (OCR for pictures), finds the order ID, date, amount, product
and error code, and compares them with the customer's message: it asks which is
right when they differ and asks for a clearer file when the picture is blurred.
Unsafe files and hidden instructions are refused, slow checks move to a
background queue, and files are deleted after 24 hours.
See **[docs/FILES.md](docs/FILES.md)**.

Questions the FAQ cannot answer are looked up in our **policy documents**
(product docs, policies, troubleshooting guides) with version, product, region,
access level and effective/expiry dates. Every answer cites its source; only
documents the person may read and that are in force on the date asked about are
used (the newest version wins); the bot asks or refuses instead of guessing.
See **[docs/POLICIES.md](docs/POLICIES.md)**.

Every message also gets a **mood** (positive, neutral, negative, frustrated,
urgent, sarcastic) with confidence scores, in English, Hinglish, Hindi, Odia and
Bengali. The mood adjusts the tone of the reply (never the policy), and unhappy
or high-risk conversations (hacked account, double payment, legal threat) are
escalated: on-call after hours when urgent, otherwise the next working day.
See **[docs/SENTIMENT.md](docs/SENTIMENT.md)**.

Customers can chat in **English, Hindi, Odia and Bengali**, in their own script
or in English letters ("mera refund kab milega"), mix and switch languages, make
spelling mistakes and correct themselves. Names, order IDs, dates and product
codes are kept exactly; a session remembers the last 12 messages, ends after 30
quiet minutes and is restored if the customer returns within 24 hours.
See **[docs/LANGUAGES.md](docs/LANGUAGES.md)**.

Three extras make the chat page easier to use: **topic buttons** (refund,
certificates, payment problem, ...), **"Did you mean...?"** with the closest FAQ
questions when the bot is unsure, and **thumbs up/down** under every answer, with
the share of helpful answers on the Monitoring page.
See [docs/TICKETS.md](docs/TICKETS.md) ("Easier chat page").

The code is plain beginner-friendly Python (functions, dictionaries, pandas and
scikit-learn): `src/main.py` (chatbot and pipeline), `src/tickets.py` (tickets),
`src/evidence.py` (customer files), `src/policies.py` (policy documents),
`src/sentiment.py` (mood and escalations) and `src/languages.py` (four languages).

## Quick start

Needs **Python 3.11 or newer** (the settings file is read with `tomllib`, added in 3.11).

```bash
git clone https://github.com/Subhrakantsethi1005/Chatbot.git
cd Chatbot
pip install -r requirements.txt

# 1. create your admin token (shown once - keep it safe)
python src/main.py create-admin --name admin

# 2. build the knowledge base from dataset/ (pass the token or set KB_TOKEN).
#    --now pretends it is 01:30, inside the maintenance window, so the first
#    version goes live straight away (see the note below).
python src/main.py --token <TOKEN> --now 2026-11-24T01:30 update

# 3. start the chatbot
streamlit run src/main.py
```

**Why `--now` in step 2?** A new version only goes *live* inside the maintenance
window (default 01:00-05:00). That rule applies to the very first version too. If
you run `update` without `--now` in the daytime, the version is built and approved
(`"status": "pending_activation"`) but waits for 01:00. Until then the chatbot has
no live knowledge base, so it passes every question to the support team.

For real use, keep the scheduler running (daily update at 02:00 by default):

```bash
python src/main.py --token <TOKEN> scheduler
```

## Commands

| Command | Who | What it does |
|---|---|---|
| `python src/main.py status` | viewer | live version, waiting update, retries, quarantined files |
| `python src/main.py versions` | viewer | every version with its accuracy, grounding and status |
| `python src/main.py metrics --minutes 60` | viewer | latency, failures, confidence and escalations |
| `python src/main.py alerts` | viewer | recent alerts |
| `python src/main.py update` | operator | run an update now |
| `python src/main.py activate` | operator | put the approved update live (maintenance window only) |
| `python src/main.py scheduler` | operator | keep running: daily update, retries, activation, health checks |
| `python src/main.py rollback [--to v002]` | admin | go back to an earlier version |
| `python src/main.py add-user --name dash --role viewer` | admin | create a token for someone |
| `python src/main.py ask "Do you offer EMI?"` | anyone | ask the chatbot from the terminal |

The monitoring dashboard is the **Monitoring** page in the app's sidebar (needs a viewer token).

### Customer files

| Command | Who | What it does |
|---|---|---|
| `python src/evidence.py analyse FILE --message "..."` | anyone | check a screenshot, invoice or PDF against the customer's message |
| `python src/evidence.py recheck F-1a2b3c --message "..."` | anyone | compare a stored file with a new message |
| `python src/evidence.py jobs` | viewer | all file checks |
| `python src/evidence.py cleanup` / `process-queue` | operator | delete expired files / finish unfinished checks |

In the app, use *Send a screenshot, invoice or PDF* in the Chat page's sidebar.

### Policy documents

| Command | Who | What it does |
|---|---|---|
| `python src/policies.py ask "..."` | anyone | answer from the documents, with the source (`--as-of`, `--region`, `--product`, `--access`) |
| `python src/policies.py verify "..."` | anyone | is this statement supported by the documents? |
| `python src/policies.py documents` | viewer | every document: in force, expired, future or replaced |

### Mood and escalations

| Command | Who | What it does |
|---|---|---|
| `python src/sentiment.py analyse "..."` | anyone | the mood of a message, with confidence |
| `python src/sentiment.py message chat-1 "..."` | anyone | a message in a conversation: mood and escalations |
| `python src/sentiment.py check` | operator | escalate negative conversations unresolved for 15 minutes |
| `python src/sentiment.py escalations` | viewer | escalation records (reason, condition, summary, queue) |

### Languages and sessions

| Command | Who | What it does |
|---|---|---|
| `python src/languages.py detect "..."` | anyone | language, confidence, intents and details of a message |
| `python src/languages.py chat ravi "..."` | anyone | one message from a customer, answered in their language |
| `python src/languages.py end-idle` | operator | end sessions with no message for 30 minutes |
| `python src/languages.py show ravi` | viewer | a customer's session and summary |

### Support tickets

| Command | Who | What it does |
|---|---|---|
| `python src/tickets.py create --message "..."` | anyone | a customer reports a problem (repeat `--message` for a conversation) |
| `python src/tickets.py list` | viewer | open tickets with priority, agent and deadline |
| `python src/tickets.py show T-0001` | viewer | masked handoff summary for the agent |
| `python src/tickets.py check` | operator | apply settings, assign waiting tickets, SLA warnings and escalations |
| `python src/tickets.py watch` | operator | keep running `check` (every 5 minutes) |
| `python src/tickets.py resolve T-0001` | operator | close a ticket |
| `python src/tickets.py agent Asha --away` / `--back` | operator | staff availability |

In the app, the **Chat** page turns unanswered questions into tickets (or press
*My problem is not solved* in the sidebar), and the **Tickets** page shows them
(needs a viewer token).

## Project structure

```
src/main.py              chatbot, knowledge-base pipeline, commands, Chat and Monitoring pages
src/tickets.py           support tickets: details, priority, routing, SLA, duplicates, Tickets page
src/evidence.py          customer files: safety check, OCR, comparison, background queue, retention
src/policies.py          answers from policy documents with sources: access, dates, versions, claims
src/sentiment.py         customer mood, tone, escalations, on-call and next-working-day queues
src/languages.py         English, Hindi, Odia, Bengali: language, intents, details, sessions
tests/test_main.py       tests for the pipeline (one section per requirement)
tests/test_tickets.py    tests for the tickets (one section per requirement)
tests/test_evidence.py   tests for customer files (one section per requirement)
tests/test_policies.py   tests for the policy answers (one section per requirement)
tests/test_sentiment.py  tests for mood and escalations (one section per requirement)
tests/test_languages.py  tests for languages and sessions (one section per requirement)
tests/sample_files.py    makes the sample invoices, screenshots and unsafe files for tests and drills
config/pipeline.toml     schedule, maintenance window, thresholds, security settings
config/tickets.toml      business hours, holidays, SLA times, priority points, teams and agents
config/files.toml        allowed file types, size limit, quality limits, retention, background time
config/knowledge.toml    access levels, regions, product words, answer thresholds
config/sentiment.toml    mood word lists (5 languages), tone sentences, escalation rules
config/languages.toml    languages, word lists, the chatbot's sentences in 4 languages, session timings
config/eval_set.jsonl    quality-test questions every new version must pass
policies/                policy documents with their metadata (made-up samples)
dataset/                 FAQ files (.csv with a question and an answer column)
kb_data/                 versions, quarantine, logs, tickets and uploads (created when running, not in git)
docs/PIPELINE.md         how each pipeline requirement is met, and drills to try them
docs/TICKETS.md          how each ticket requirement is met, and drills to try them
docs/FILES.md            how each customer-file requirement is met, and drills to try them
docs/POLICIES.md         how each policy-answer requirement is met, and drills to try them
docs/SENTIMENT.md        how each mood/escalation requirement is met, and drills to try them
docs/LANGUAGES.md        how each language/session requirement is met, and drills to try them
src/langchain_helper.py  the original Google PaLM version (no longer used; PaLM is shut down)
```

## Tests

```bash
python -m pytest
```

## Sample questions

- Do you provide any virtual internship?
- Can I pay in instalments?
- I have a Mac. Can I use Power BI on it?
- How do I enable Power Pivot?
- Do you have a JavaScript course? *(passed to staff - not in the FAQ)*
