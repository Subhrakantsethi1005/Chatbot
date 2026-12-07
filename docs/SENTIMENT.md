# Customer mood and escalations

Every customer message gets a **mood**: positive, neutral, negative,
frustrated, urgent or sarcastic, with confidence scores. The mood changes the
*tone* of the reply (never the answer or the policy), and unhappy or high-risk
conversations are **escalated** to a senior person.

```
customer message
   │
   ▼
points for each mood from word lists (English, Hinglish, Hindi, Odia, Bengali)
   + "!!" or SHOUTING → frustrated      + "not good" / "accha nahi" → negative
   + praise with a complaint ("Great, my payment failed again") → sarcastic
   + earlier messages count 40%
   │
   ▼
mood + confidence ──► a sentence in front of the reply ("I understand this is urgent. ")
   │
   ▼
escalate? ─ high-risk words (hacked, charged twice, lawyer) — even when calm
          ─ 3 of the last 5 messages negative
          ─ negative and unresolved for 15 minutes (checked also while the customer is silent)
   │
   ▼
queue:  working hours: urgent → priority, else → support
        after hours / holiday: urgent → on-call, else → next working day (Mon 10:00 after a Saturday night)
record: reason + condition + masked summary + queue + due time; alert `conversation_escalated`
```

All the code is in `src/sentiment.py`; the settings and word lists are in
`config/sentiment.toml`; the business hours are the ones in
`config/tickets.toml`; the tests are in `tests/test_sentiment.py`.

## How the mood is decided

Each word from a list gives the mood 1 point. Earlier messages add 40% of
their points (`[history] weight`), so "ok" after two angry messages is still
*frustrated*. *Neutral* always has 0.5 points, so it wins only when there is
no other sign. When two moods have the same points, the more serious one wins
(urgent, sarcastic, frustrated, negative, positive).

- **confidence**: how clearly the winning mood beats the next one:
  winner ÷ (winner + runner-up). 0.5 means "a tie". The tone is only changed
  when the confidence is at least 0.5 (`[tone] min_confidence`).
- **scores**: the share of all the points that went to each mood.

## Requirements and how they are met

| Requirement | How | Tests (`tests/test_sentiment.py`) |
|---|---|---|
| Labels: positive, neutral, negative, frustrated, urgent, sarcastic | Word lists per mood, shouting / "!!", negation ("not good"), sarcasm rule (praise + complaint, or phrases like "thanks for nothing", 🙄). Latin words match whole words; Hindi, Odia and Bengali words match anywhere. | sections 1 |
| Multilingual | The lists contain English, Hinglish, Hindi, Odia and Bengali words, so mixed messages work too. | section 1 |
| Current message plus history | The last 5 messages add 40% of their points. | section 3 |
| Confidence scores | `confidence` for the label and `scores` for every mood. | section 2 |
| Adjust tone without changing business policies | Only a sentence is put *in front of* the reply; the reply text stays exactly the same. | section 4 |
| Escalate on repeated negative messages | 3 negative/frustrated/sarcastic messages among the last 5. | section 6 |
| Escalate high-risk issues (account compromise, duplicate payment, legal threats) | Word lists in `[high_risk]`; escalated at the first message, even when the customer is calm, and treated as urgent. | section 5 |
| Urgent after hours → on-call queue; normal → next working day | Business hours and holidays from `config/tickets.toml`. Normal escalations after hours get the next opening time as their due time. | section 7 |
| Negative conversations unresolved for 15 minutes escalate automatically | The time the conversation turned negative is saved. `check` (run by the chat page on every visit, or `python src/sentiment.py check`) escalates it after 15 minutes. A positive message ("thanks, it works now") or `resolve` marks it resolved. Each rule escalates a conversation once. | section 8 |
| Each escalation records the reason, condition and a summary | `kb_data/sentiment/escalations.jsonl`: reason, the exact condition with numbers, a masked summary of the last messages with their moods, queue, due time. | section 9 |

## Commands

| Command | Who | What it does |
|---|---|---|
| `python src/sentiment.py analyse "Great, my payment failed again"` | anyone | the mood of a message (`--history "..."` for earlier ones) |
| `python src/sentiment.py message chat-1 "..."` | anyone | a message in a conversation: mood + escalations |
| `python src/sentiment.py check` | operator | the 15-minute rule for every conversation |
| `python src/sentiment.py resolve chat-1` | operator | the problem is solved |
| `python src/sentiment.py escalations` / `show chat-1` | viewer | escalation records / one conversation |

## Drills (simulated time)

```bash
# calm but high-risk, Saturday 11:00 (working hours) -> priority queue at once
python src/sentiment.py --now 2026-12-05T11:00 message calm "Hello, I was charged twice for order ORD-48213. Could you check?"
# urgent at night -> on-call queue
python src/sentiment.py --now 2026-12-05T20:30 message night "Someone logged into my account, please help immediately"
# three negative messages at night -> next working day (Monday 10:00)
python src/sentiment.py --now 2026-12-05T20:30 message repeat "The video is not working"
python src/sentiment.py --now 2026-12-05T20:32 message repeat "Still not working, this is ridiculous"
python src/sentiment.py --now 2026-12-05T20:34 message repeat "Great, it failed again"
# 15-minute rule
python src/sentiment.py --now 2026-12-05T12:00 message slow "My certificate is wrong and nobody replies"
python src/sentiment.py --now 2026-12-05T12:10 check     # nothing yet
python src/sentiment.py --now 2026-12-05T12:16 check     # escalated: unresolved for 16 minutes
```
