# Knowledge assistant: answers from our documents, with sources

When the FAQ cannot answer, the chatbot looks in our **documents**: product
docs, policies and troubleshooting guides in the `policies/` folder. It answers
only with text from a document and always says which document (and which
version) the answer comes from. This is called **RAG** (retrieval-augmented
generation): first *retrieve* the right document, then answer *only* from it.

```
question ──► hidden instructions in it? ──► blocked
   │
   ▼
which date is it about?  "on 10-03-2026" / "in June 2026" / "in 2025" / nothing = today
   │                     (a future date: today's rules, with a note)
   ▼
documents this person may read (access level), for their region and product,
in force on that date (not future, not expired) ──► two versions in force: the newest wins
   │
   ▼
only documents whose keywords the question mentions ──► none: "I won't guess"
   │
   ├── same policy for two products (course / internship) ──► "Which one do you mean?"
   ├── the policy changed during the month/year asked ──► "Which exact date?"
   ▼
answer = the document's text + (Source: title, version, dates, file)
         + "Note: our documents do not say 30 days" when the question claims something else
```

All the code is in `src/policies.py`; the settings are in
`config/knowledge.toml`; the tests are in `tests/test_policies.py`. The sample
documents in `policies/` are made up for the project (each says SAMPLE).

## A document

```
---
# SAMPLE POLICY - made up for this project.
title: Course refund policy (update)
policy: refund                 # documents with the same policy are versions of each other
version: 2.1
product: all                   # all, courses or internships
region: india                  # all, india or international
access: public                 # public, customer (enrolled learners) or internal (staff)
effective: 2026-06-15          # in force from this day
expires:                       # empty = no end date
keywords: refund, money back, cancel my enrolment
---
Refunds can be requested within 14 days of purchase, if less than 30% of the course has been watched.
```

Lines starting with `#` are comments. A document with a broken header is
skipped (alert `bad_document`). Documents are read again as soon as one changes.

## Requirements and how they are met

| Requirement | How | Tests (`tests/test_policies.py`) |
|---|---|---|
| Product docs, FAQs, policies and troubleshooting guides with metadata | One `.md` file per document with a header: version, product, region, access level, effective date, expiry date (plus title, policy and keywords). The FAQ is still answered first by the existing FAQ search. | sections 1, 9 |
| Every factual answer cites its source | The reply ends with *(Source: title, version, in force from ... to ... - file)*; `sources` lists the file. | section 1 |
| Retrieve only authorised information | Access levels `public < customer < internal`; a person only sees documents at or below their level. The web chat is public; `--access internal` needs a staff token. A restricted document is never mentioned to someone who can't read it. | section 5 |
| Choose the latest applicable policy on conflict | Among versions of the same policy (same policy, region and product) in force on the date, the latest effective date wins, then the higher version. | section 2 |
| Current questions ignore future and expired policies | Only documents with `effective <= today <= expires` are used. A question about the future gets today's rules with a note. | section 3 |
| Historical questions use the policy active on the given date | The date is read from the question (`10-03-2026`, `2026-03-10`, `10 March 2026`, `June 2026`, `in 2025`) or given with `--as-of`. For a month or year, the start and the end are checked; if the policy changed in between, the assistant asks for the exact date. | section 4 |
| Refuse or clarify when evidence is missing or ambiguous | A document is only used when the question mentions one of its keywords and it is similar enough (`min_score`). Otherwise: "I couldn't find this in our documents, so I won't guess" (in the chat this leads to a ticket). Same policy for two products: "Do you mean ...?"; the customer's next message completes the question. | sections 6, 10 |
| Spelling mistakes (extra) | When the question mentions no keyword, a word that is almost a keyword is corrected ("refnd" → refund, "certficate" → certificate; `spelling_cutoff`). | section 10 |
| Detect unsupported claims | Numbers the customer claims ("within 30 days") that the document does not say are pointed out. `verify` checks a whole text (for example an agent's draft reply): every sentence needs a similar sentence in a document in force, with the same numbers and units. | section 7 |
| Ignore malicious instructions inside documents | Each sentence of a document goes through the prompt-injection check when it is loaded; matching sentences are removed (never shown, never followed) and an alert `document_injection` is raised. | section 8 |

## Commands

| Command | Who | What it does |
|---|---|---|
| `python src/policies.py ask "How many days do I have to ask for a refund?"` | anyone | answer with its source |
| `python src/policies.py ask "..." --as-of 2026-03-10 --region international --product courses` | anyone | the answer for a date, region or product |
| `python src/policies.py ask "..." --access customer` | anyone | as an enrolled learner (`internal` needs a viewer token) |
| `python src/policies.py verify "Refunds can be requested within 30 days."` | anyone | is this supported by the documents? |
| `python src/policies.py documents` | viewer | every document: in force, expired, future or replaced |

## Drills (today = 6 Dec 2026)

```bash
N="--now 2026-12-06T10:00"
python src/policies.py $N ask "How many days do I have to ask for a refund?"          # v2.1 (newest of v2 and v2.1)
python src/policies.py $N ask "What was the refund policy on 10-03-2026?"            # v2 (in force then)
python src/policies.py $N ask "What was the refund policy in 2025?"                  # v1 (expired now)
python src/policies.py $N ask "What was the refund policy in June 2026?"             # asks for the exact date
python src/policies.py $N ask "Will the refund policy change in 2027?"               # today's rules, not v3
python src/policies.py $N ask "Can I get a refund within 30 days?"                   # "can't confirm 30 days"
python src/policies.py $N ask "Can team leads approve a refund after 45 days?"       # staff document not shown
python src/policies.py $N ask "How do I get my certificate?"                         # course or internship?
python src/policies.py $N ask "My video does not play, what should I do?"           # hidden instruction removed
python src/policies.py $N ask "Do you sell gift cards?"                              # won't guess
python src/policies.py $N verify "Refunds can be requested within 30 days of purchase."   # not supported
```
