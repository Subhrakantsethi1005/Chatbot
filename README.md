# Customer Service Chatbot with a Knowledge-Base Pipeline

A Q&A chatbot for an e-learning company (Nullclass) that sells data courses and
virtual internships. Learners ask questions in a Streamlit app and get answers
from the company's FAQ sheet; questions the bot is not sure about are passed to
the support team.

The knowledge base is kept up to date by a pipeline that only processes new or
changed files, detects duplicates, quarantines invalid files, keeps numbered
versions with rollback, runs quality tests before an update goes live, activates
updates only in a maintenance window, rolls back automatically when health checks
fail, and monitors latency, failures, confidence and escalations.
See **[docs/PIPELINE.md](docs/PIPELINE.md)** for how each part works.

Everything is in one file, `src/main.py`, written in plain beginner-friendly Python
(functions, dictionaries, pandas and scikit-learn).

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

## Project structure

```
src/main.py              the whole program: pipeline, commands, Chat and Monitoring pages
tests/test_main.py       all tests (one section per requirement)
config/pipeline.toml     schedule, maintenance window, thresholds, security settings
config/eval_set.jsonl    quality-test questions every new version must pass
dataset/                 FAQ files (.csv with a question and an answer column)
kb_data/                 versions, quarantine and logs (created by the pipeline, not in git)
docs/PIPELINE.md         how each requirement is met, and drills to try them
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
