# Hindi, Odia and Bengali (plus English), with sessions

Customers can write in **English, Hindi, Odia or Bengali**, in their own
script or in English letters ("mera refund kab milega"), and mix or switch
languages. The chatbot answers in the customer's language, keeps names, order
IDs, dates and product codes exactly as written, remembers the conversation,
and ends a session after 30 quiet minutes.

```
message ──► session: last message > 30 min ago? ─ yes → end it; back within 24 h → restore its summary
   │
   ▼
language: Devanagari = Hindi, Odia script = Odia, Bengali script = Bengali,
          English letters → word lists (Hinglish, Odia, Bengali, English; English words count half)
          ─ unsure (e.g. a tie between two languages) → "Which language?"
   │
   ▼
details:  order IDs, name, dates, product codes kept exactly; "sorry / galti / ভুল" + a new value → corrected
   │
   ▼
intents:  keywords in 4 languages, misspellings allowed ("refnd"), several per message
          ─ none, but a short follow-up ("kab tak?") → "Do you mean your refund?" → "haan" answers it
          ─ none at all → "Is your question about a refund, a certificate, ...?"
   │
   ▼
reply:    greetings, order notes, corrections, questions → our own sentences in the language
          refund, certificate, payment, video, internship → the English answer from the FAQ / documents,
          with a sentence in the language explaining it is the original English (so no policy changes)
```

All the code is in `src/languages.py`; the settings, word lists and the
chatbot's sentences in all four languages are in `config/languages.toml`; the
tests are in `tests/test_languages.py`.

**Why are policy answers not translated?** There is no translation service in
the project, and a machine translation could change the meaning of a policy
("14 days" must stay "14 days"). So the answer is shown in its original English
with a short explanation in the customer's language. Everything else the
chatbot says (greetings, questions, confirmations, corrections, welcome back)
is written in each language.

In the web chat, English messages keep the normal English flow (FAQ, policy
documents, tickets, mood); Hindi, Odia and Bengali messages are answered by
`src/languages.py` with their own session.

## Requirements and how they are met

| Requirement | How | Tests (`tests/test_languages.py`) |
|---|---|---|
| Three more languages: Hindi, Odia, Bengali | Script detection + word lists for text in English letters; every chatbot sentence exists in all four languages (`[replies.*]`, `[topics.*]`). | section 1 |
| Mixed-language messages | Every word votes for its language; English words count half (they are common in Hinglish). The main language answers; `mixed` is reported. | section 1 |
| Language switching within a conversation | The language is decided again for every message; a message without words (just "ORD-48213") keeps the conversation's language. | section 1 |
| Preserve names, order IDs, dates, product codes | They are found with patterns and stored and repeated exactly as written (not even the capitals change). | section 2 |
| Context of at least 10 messages | A session keeps the last 12 messages (`context_messages`, at least 10) and the details (order ID, name, topics), so "uska status?" uses the order given earlier. | section 3 |
| Isolate simultaneous sessions | One session file per customer (`kb_data/sessions/<customer>.json`). | section 3 |
| Ask for clarification when language or intent confidence is low | Language confidence below 0.6 → "Which language?"; no intent → "Is your question about ...?"; short follow-up → "Do you mean your refund?". | section 4 |
| Spelling errors, transliteration, multiple requests, corrected information | Close matches (`spelling_cutoff` 0.8); keywords in English letters ("paisa wapas", "taka ferot"); all intents of a message are answered; a correction word plus a new order ID or name updates it and confirms it. | section 5 |
| End a session after 30 minutes of inactivity | Checked at the next message and by `end-idle`. | section 6 |
| Restore the summary within 24 hours, otherwise start a new session | The ended session's details are kept for 24 hours; the first reply says "Welcome back! Last time we talked about: refund, ORD-48213". | section 6 |
| Languages, thresholds and timings configurable | `config/languages.toml`: enabled languages, confidence, spelling cutoff, 30 minutes, 24 hours, 12 messages. | section 7 |
| Evaluation: unseen conversations, ambiguous follow-ups, session expiry | Section 8 has messages that were not used while writing the code; sections 4 and 6 cover follow-ups and expiry with a simulated clock. | sections 4, 6, 8 |

## Commands

| Command | Who | What it does |
|---|---|---|
| `python src/languages.py detect "mera refund kab milega?"` | anyone | language, confidence, intents, details |
| `python src/languages.py chat ravi "Namaste, mera naam Ravi hai"` | anyone | one message from customer `ravi` |
| `python src/languages.py end-idle` | operator | end sessions with no message for 30 minutes |
| `python src/languages.py show ravi` | viewer | a customer's session and summary |

## Drills (simulated time)

```bash
python src/languages.py --now 2026-12-05T10:00 chat ravi "Namaste, mera naam Ravi hai"
python src/languages.py --now 2026-12-05T10:01 chat ravi "mera refnd kab milega? order ORD-48213"
python src/languages.py --now 2026-12-05T10:02 chat ravi "uska status?"
python src/languages.py --now 2026-12-05T10:04 chat ravi "galti ho gayi, mera order ORD-55555 hai"
python src/languages.py --now 2026-12-05T10:05 chat ravi "certificate aur video dono ka problem hai"
python src/languages.py --now 2026-12-05T10:06 chat ravi "আমার সার্টিফিকেট কবে পাবো?"     # switches to Bengali
python src/languages.py --now 2026-12-05T10:07 chat ravi "kebe milega"                   # unsure: which language?
python src/languages.py --now 2026-12-05T10:50 chat ravi "मेरा सर्टिफिकेट कब मिलेगा?"   # 40 min later: welcome back
python src/languages.py --now 2026-12-07T11:00 chat ravi "नमस्ते"                       # 2 days later: new session
```
