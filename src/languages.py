"""Chatting in English, Hindi, Odia and Bengali, with sessions (task 6).

  1. Language    each message's language is found from its letters
                 (Devanagari = Hindi, Odia script, Bengali script) and, for
                 messages typed in English letters ("mera refund kab milega"),
                 from word lists. Mixed messages get the main language. Every
                 message can switch the language. Unsure -> we ask.
  2. Intent      what the customer wants (refund, certificate, payment, video,
                 order status, ...) from keywords in all four languages.
                 Misspelt words ("refnd") still match. Several requests in one
                 message are all answered. Unsure -> we ask.
  3. Details     names, order IDs, dates and product codes are kept exactly as
                 written. "Sorry, my order is ORD-55555" corrects the order ID.
  4. Context     a session remembers the last 12 messages and the details, so
                 "uska status?" (its status?) means the order mentioned before.
                 Every customer has their own session.
  5. Sessions    a session ends after 30 minutes without a message. A customer
                 who returns within 24 hours gets the summary of their last
                 session back; later, a new session starts.
  6. Replies     the chatbot's own sentences are written in each language
                 (config/languages.toml). Answers from the FAQ and the policy
                 documents stay in their original English, with a sentence in
                 the customer's language, so a translation never changes a policy.

Settings: config/languages.toml. Sessions: kb_data/sessions/.

Commands:
  python src/languages.py detect "mera refund kab milega?"
  python src/languages.py chat ravi "Namaste, mera naam Ravi hai"     one message from customer "ravi"
  python src/languages.py end-idle                                    end sessions idle for 30 minutes (operator)
  python src/languages.py show ravi                                   a customer's session (viewer)
Add --now 2026-12-05T10:00 to pretend it is that time.
"""

import argparse
import difflib
import os
import re
import secrets
import sys
import tomllib
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))      # so "import main" works from anywhere
import main  # noqa: E402
import tickets  # noqa: E402
from main import (  # noqa: E402
    AccessControl, AccessDenied, Clock, SettingsError, append_to_log, clean_text, from_text, read_json,
    show, to_text, write_json,
)

RULES_FILE = main.PROJECT_FOLDER / "config" / "languages.toml"
# The Unicode letters of each script (fixed by the Unicode standard).
SCRIPTS = {"hi": (0x0900, 0x097F), "bn": (0x0980, 0x09FF), "or": (0x0B00, 0x0B7F)}
# Intents answered with our own sentences; the others are looked up in the FAQ and documents.
OWN_SENTENCES = ["greeting", "thanks", "order_status", "human"]


# =============================================================================
# 1. Settings
# =============================================================================

def load_language_rules(path=None):
    path = Path(path) if path else RULES_FILE
    try:
        with open(path, "rb") as file:
            rules = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise SettingsError(f"cannot read {path}: {error}") from None
    for section in ["languages", "thresholds", "session", "romanized", "intents", "replies", "topics"]:
        if section not in rules:
            raise SettingsError(f"section [{section}] is missing in {path}")
    for language in rules["languages"]["enabled"]:
        if language not in rules["replies"] or language not in rules["topics"]:
            raise SettingsError(f"language '{language}' needs [replies.{language}] and [topics.{language}]")
    if rules["session"]["context_messages"] < 10:
        raise SettingsError("session: context_messages must be at least 10")
    return rules


# =============================================================================
# 2. Which language? What does the customer want?
# =============================================================================

def script_of(word):
    """'hi', 'or', 'bn' for words in those scripts, 'latin' for English letters, else None."""
    for character in word:
        for language, (first, last) in SCRIPTS.items():
            if first <= ord(character) <= last:
                return language
        if character.isascii() and character.isalpha():
            return "latin"
    return None


def words_of(text):
    """The words of a message, without punctuation, numbers or codes like ORD-48213."""
    words = []
    for word in text.split():
        word = word.strip(".,!?;:()'\"।").lower()
        if word and not has_digit(word):
            words.append(word)
    return words


def has_digit(text):
    return re.search(r"\d", text) is not None


def detect_language(text, rules, session_language=None):
    """Returns (language, confidence, mixed). Each word in a script or in a
    word list counts for its language; English words count half because they
    are often mixed into the other languages. Ties go to the non-English language."""
    counts = {"en": 0.0, "hi": 0.0, "or": 0.0, "bn": 0.0}
    latin_words = 0
    for word in words_of(text):
        script = script_of(word)
        if script in SCRIPTS:
            counts[script] += 1
        elif script == "latin":
            latin_words += 1
            for language in ["hi", "or", "bn"]:
                if word in rules["romanized"][language]:
                    counts[language] += 1
            if word in rules["romanized"]["en"]:
                counts["en"] += rules["thresholds"]["english_weight"]
    total = sum(counts.values())
    threshold = rules["thresholds"]["language_confidence"]
    if total == 0:
        # Only names, codes or unknown words: keep the conversation's language,
        # or assume English for English letters.
        if session_language:
            return session_language, threshold, False
        if latin_words:
            return "en", threshold, False
        return None, 0.0, False

    # The language with the most points. English is checked last and must have
    # strictly more points to win, so a tie goes to Hindi, Odia or Bengali.
    best = None
    for language in ["hi", "or", "bn", "en"]:
        if best is None or counts[language] > counts[best]:
            best = language
    # Mixed: another language has points too.
    mixed = False
    for language in counts:
        if language != best and counts[language] > 0:
            mixed = True
    return best, round(counts[best] / total, 2), mixed


def word_position(text, word):
    """Where the word is in the text, or -1. English letters must be a whole
    word ("hi" is not in "this"); other scripts are matched anywhere."""
    if word.isascii():
        # (^|\W) means "the start of the text or a character that is not a letter or digit".
        match = re.search(r"(^|\W)(" + re.escape(word) + r")(\W|$)", text)
        if match:
            return match.start(2)                  # where the word itself (group 2) starts
        return -1
    return text.find(word)


def has_word(text, word):
    return word_position(text, word) >= 0


def find_intents(text, rules):
    """What the customer wants, in the order they wrote it. A misspelt word
    ("refnd", "certficate") counts when it is close enough to a keyword."""
    lower = text.lower()
    # Words in English letters, long enough to check for spelling mistakes.
    latin = []
    for word in words_of(text):
        if word.isascii() and len(word) >= 4:
            latin.append(word)

    found = []                                               # (position in the text, intent)
    for intent, info in rules["intents"].items():
        positions = []
        for word in info["words"]:
            if has_word(lower, word):
                positions.append(word_position(lower, word))
        if not positions:                                    # try spelling mistakes
            keywords = []
            for word in info["words"]:
                if word.isascii() and " " not in word and len(word) >= 4:
                    keywords.append(word)
            for word in latin:
                # difflib finds keywords that look almost the same ("refnd" -> "refund").
                if difflib.get_close_matches(word, keywords, n=1, cutoff=rules["thresholds"]["spelling_cutoff"]):
                    positions.append(lower.find(word))
        if positions:
            found.append((min(positions), intent))
    found.sort()                                             # in the order the customer wrote them

    intents = []
    for position, intent in found:
        intents.append(intent)
    if len(intents) > 1:                                     # "hello, my refund..." -> just the refund
        without_greetings = []
        for intent in intents:
            if intent not in ["greeting", "thanks"]:
                without_greetings.append(intent)
        if without_greetings:
            intents = without_greetings
    return intents


# =============================================================================
# 3. Details kept exactly as written
# =============================================================================

# "(?i:...)" means: these words may be in capitals or small letters; the name after them is kept as written.
# "(?:...)" groups words without saving them; only the name in (...) is saved.
NAME_PATTERNS = [r"(?i:my name is|mera naam|mera nam|amar nam|amar naam|mora naa|mora nama|mo naa)\s+([A-Za-z]+)",
                 r"\b(?:I am|I'm|this is|This is)\s+([A-Z][a-z]+)",
                 r"मेरा नाम\s+(\S+)", r"আমার নাম\s+(\S+)",
                 r"ମୋ(?:ର)? ନାମ\s+(\S+)"]
DATE_PATTERN = r"\b(\d{1,2}[-/.]\d{1,2}[-/.]\d{4}|\d{4}-\d{2}-\d{2}|\d{1,2} [A-Z][a-z]{2,8} \d{4})\b"
PRODUCT_CODE_PATTERN = r"\b([A-Z]{2,5}-\d{2,4})\b"                    # e.g. PBI-101


def find_details(text):
    """Order IDs, name, dates and product codes, exactly as the customer wrote them."""
    order_ids = []
    for pattern in tickets.ORDER_PATTERNS:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            code = match.group(1).upper().replace(" ", "-").replace("#", "-")
            if has_digit(code) and code not in order_ids:
                order_ids.append(code)
    name = None
    for pattern in NAME_PATTERNS:
        match = re.search(pattern, text)
        if match and match.group(1).title() not in tickets.NOT_NAMES:
            name = match.group(1).strip("।,.!?")             # exactly as written
            break
    product_codes = []
    for code in re.findall(PRODUCT_CODE_PATTERN, text):
        if not code.startswith("ORD-"):                     # ORD-123 is an order ID, not a product
            product_codes.append(code)
    return {"order_ids": order_ids, "name": name, "dates": re.findall(DATE_PATTERN, text),
            "product_codes": product_codes}


# =============================================================================
# 4. Sessions and replies
# =============================================================================

def new_memory():
    return {"language": None, "name": None, "order_id": None, "dates": [], "product_codes": [],
            "topics": [], "last_intent": None, "pending_intent": None}


class LanguageDesk:
    """Keeps one session per customer and answers in the customer's language."""

    def __init__(self, settings, rules_file=None, clock=None):
        self.settings = settings
        self.rules_file = rules_file
        self.clock = clock if clock is not None else Clock()
        self.folder = settings["paths"]["data_folder"] / "sessions"
        self.log_file = self.folder / "ended_sessions.jsonl"
        self.rules = load_language_rules(rules_file)

    def file_for(self, customer):
        safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", customer)         # only safe letters in file names
        return self.folder / f"{safe_name}.json"

    def load(self, customer):
        record = read_json(self.file_for(customer))
        if record is None:                                             # a new customer
            record = {"customer": customer, "session": None, "previous": None}
        return record

    def save(self, record):
        write_json(self.file_for(record["customer"]), record)

    def session_language(self, customer):
        session = self.load(customer)["session"]
        if session is None:
            return None
        return session["memory"]["language"]

    def say(self, language, key, **values):
        return self.rules["replies"][language][key].format(**values)

    def topic(self, language, key):
        return self.rules["topics"][language].get(key, key)

    # ----- session start and end ---------------------------------------------------

    def open_session(self, record, now):
        """End the session after 30 idle minutes. Start a new one when needed,
        with the last summary when the customer is back within 24 hours.
        Returns the previous session's memory when it was restored."""
        limits = self.rules["session"]
        session = record["session"]
        if session:
            quiet_time = now - from_text(session["last_active"])
            if quiet_time > timedelta(minutes=limits["inactivity_minutes"]):    # quiet for 30 minutes
                self.end_session(record)
                session = None
        restored = None
        if session is None:
            memory = new_memory()
            restored_from = None
            previous = record["previous"]
            if previous:
                time_away = now - from_text(previous["ended"])
                if time_away <= timedelta(hours=limits["restore_hours"]):         # back within 24 hours
                    memory = previous["memory"]
                    memory["pending_intent"] = None
                    restored = previous
                    restored_from = previous["session"]
            record["previous"] = None
            session = {"id": "S-" + secrets.token_hex(3), "started": to_text(now), "last_active": to_text(now),
                       "messages": [], "memory": memory, "restored_from": restored_from}
            record["session"] = session
        return session, restored

    def end_session(self, record):
        session = record["session"]
        ended = from_text(session["last_active"]) + timedelta(minutes=self.rules["session"]["inactivity_minutes"])
        record["previous"] = {"session": session["id"], "ended": to_text(ended), "memory": session["memory"]}
        record["session"] = None
        append_to_log(self.log_file, {"customer": record["customer"], "session": session["id"],
                                      "started": session["started"], "ended": to_text(ended),
                                      "messages": len(session["messages"]),
                                      "summary": self.summary(session["memory"], "en")})

    def end_idle_sessions(self):
        """End every session with no message for 30 minutes (also happens when the customer writes again)."""
        now = self.clock.now()
        ended = []
        if not self.folder.exists():
            return ended                                       # no sessions yet
        for path in sorted(self.folder.glob("*.json")):
            record = read_json(path)
            if record and record.get("session"):
                idle = now - from_text(record["session"]["last_active"])
                if idle > timedelta(minutes=self.rules["session"]["inactivity_minutes"]):
                    self.end_session(record)
                    self.save(record)
                    ended.append(record["customer"])
        return ended

    def summary(self, memory, language):
        """What the session was about, e.g. 'refund, ORD-48213, Ravi'."""
        parts = []
        for topic in memory["topics"]:
            parts.append(self.topic(language, topic))
        if memory["order_id"]:
            parts.append(memory["order_id"])
        if memory["name"]:
            parts.append(memory["name"])
        if not parts:
            return "-"
        return ", ".join(parts)

    # ----- one message ----------------------------------------------------------------

    def reply(self, customer, text, answer_english):
        """Answer one customer message. `answer_english(question)` returns the
        English answer from the FAQ and the documents, or None.
        Returns {"reply", "language", "confidence", "mixed", "intents", "details", "session"}."""
        self.rules = load_language_rules(self.rules_file)
        now = self.clock.now()
        record = self.load(customer)
        session, restored = self.open_session(record, now)
        memory = session["memory"]
        text = clean_text(text or "")

        language, confidence, mixed = detect_language(text, self.rules, memory["language"])
        enabled = self.rules["languages"]["enabled"]
        details = find_details(text)
        intents = find_intents(text, self.rules)
        parts = []
        if confidence < self.rules["thresholds"]["language_confidence"] or language not in enabled:
            # Not sure which language: ask (in English, which every customer can read).
            names = []
            for code in enabled:
                names.append(self.rules["languages"]["names"][code])
            reply_language = memory["language"] or "en"
            parts.append(self.rules["replies"]["en"]["ask_language"].format(languages=", ".join(names)))
        else:
            memory["language"] = language
            reply_language = language
            if restored:
                parts.append(self.say(language, "welcome_back", summary=self.summary(memory, language)))
            corrections = self.remember_details(memory, details, text, language)
            parts += corrections
            if intents or not corrections:                     # a correction alone needs no more answer
                parts += self.answer(memory, intents, text, language, answer_english,
                                     has_new_order=bool(details["order_ids"]))

        non_empty = []
        for part in parts:
            if part:
                non_empty.append(part)
        reply = " ".join(non_empty)
        session["messages"].append({"time": to_text(now), "role": "customer", "language": language,
                                    "text": tickets.mask_for_ticket(text), "intents": intents})
        session["messages"].append({"time": to_text(now), "role": "bot", "language": reply_language, "text": reply})
        # Keep only the last 12 messages (list[-12:] means "the last 12 items").
        session["messages"] = session["messages"][-self.rules["session"]["context_messages"]:]
        session["last_active"] = to_text(now)
        self.save(record)
        return {"reply": reply, "language": language, "confidence": confidence, "mixed": mixed,
                "intents": intents, "details": details, "session": session["id"]}

    def remember_details(self, memory, details, text, language):
        """Save the details; a different order ID or name with a correction word
        ("sorry", "galti", "ভুল") is confirmed to the customer."""
        lower = text.lower()
        correcting = False
        for word in self.rules["correction"]["words"]:
            if has_word(lower, word):
                correcting = True

        # The first order ID in the message that is different from the one we know.
        new_order = None
        for order in details["order_ids"]:
            if order != memory["order_id"] and new_order is None:
                new_order = order

        notes = []
        for field, new_value in [("order_id", new_order), ("name", details["name"])]:
            if new_value and new_value != memory[field]:
                if memory[field] and correcting:
                    notes.append(self.say(language, "corrected", field=self.topic(language, field), value=new_value))
                memory[field] = new_value

        for day in details["dates"]:
            if day not in memory["dates"]:
                memory["dates"].append(day)
        memory["dates"] = memory["dates"][-5:]                         # keep the last 5 dates
        for code in details["product_codes"]:
            if code not in memory["product_codes"]:
                memory["product_codes"].append(code)
        return notes

    def answer(self, memory, intents, text, language, answer_english, has_new_order=False):
        """The reply parts for what the customer wants."""
        lower = text.lower()
        said_yes = False
        for word in self.rules["yes"]["words"]:
            if has_word(lower, word):
                said_yes = True
        if not intents and memory["pending_intent"] and said_yes:
            intents = [memory["pending_intent"]]                          # "yes" to "Do you mean your refund?"
        memory["pending_intent"] = None

        if not intents:
            follow_up_word = False
            for word in self.rules["follow_up"]["words"]:
                if has_word(lower, word):
                    follow_up_word = True
            short_message = len(words_of(text)) <= 5
            if has_new_order:
                intents = ["order_status"]                                # the customer just gave an order ID
            elif memory["last_intent"] and (short_message or follow_up_word):
                memory["pending_intent"] = memory["last_intent"]          # ambiguous follow-up: check first
                return [self.say(language, "confirm", topic=self.topic(language, memory["last_intent"]))]
            else:
                return [self.say(language, "clarify")]

        parts = []
        for intent in intents:
            if intent in OWN_SENTENCES:
                parts.append(self.own_sentence(intent, memory, language))
            else:
                if language == "en" and len(intents) == 1:
                    question = text                                       # ask the customer's own English question
                else:
                    question = self.rules["intents"][intent]["question"]  # the English question for this intent
                found = answer_english(question)
                if found is None:
                    parts.append(self.say(language, "no_answer"))
                else:
                    parts.append(f"{self.say(language, 'lead')} {found}".strip())
            if intent not in ["greeting", "thanks"]:
                memory["last_intent"] = intent
                if intent not in memory["topics"]:
                    memory["topics"].append(intent)
        return parts

    def own_sentence(self, intent, memory, language):
        if intent == "greeting":
            if memory["name"]:
                return self.say(language, "greeting_name", name=memory["name"])
            return self.say(language, "greeting")
        if intent == "order_status":
            if memory["order_id"]:
                return self.say(language, "order_noted", order_id=memory["order_id"])
            return self.say(language, "need_order")
        return self.say(language, intent)                                 # thanks, human


def answer_from_faq_and_documents(question, chat_service, knowledge=None):
    """The English answer for a question: the FAQ first, then the policy documents."""
    answer = chat_service.ask(question)
    if not answer["escalated"] and not answer["blocked"]:
        return answer["answer"]
    if knowledge is not None:
        found = knowledge.ask(question)
        if found["status"] == "answered":
            return found["reply"]
    return None


def chat_turn(conversation, text, desk, english_turn, answer_english):
    """The web chat. English messages keep the normal English flow
    (`english_turn`: FAQ, documents, tickets, mood); Hindi, Odia and Bengali
    are answered here, with their own session. Returns the reply.

    `english_turn` and `answer_english` are functions, passed in by main.py:
    english_turn(text) gives the normal English reply, and
    answer_english(question) gives the English answer from the FAQ or documents."""
    language, confidence, _ = detect_language(clean_text(text or ""), desk.rules,
                                              desk.session_language(conversation["id"]))
    english = language == "en" and confidence >= desk.rules["thresholds"]["language_confidence"]
    if english or conversation["collecting_details"]:
        return english_turn(text)
    result = desk.reply(conversation["id"], text, answer_english)
    now = to_text(desk.clock.now())
    conversation["messages"].append({"role": "customer", "text": tickets.mask_for_ticket(clean_text(text)),
                                     "raw": clean_text(text), "time": now})
    lead = desk.say(result["language"], "lead")               # "Here is the answer:" in the customer's language
    conversation["messages"].append({"role": "bot", "text": result["reply"], "time": now,
                                     "can_rate": bool(lead) and lead in result["reply"]})
    conversation["show_topics"] = False
    conversation.pop("suggestions", None)
    return result["reply"]


# =============================================================================
# 5. Command line
# =============================================================================

COMMAND_PERMISSIONS = {"end-idle": "update", "show": "view"}


def build_parser():
    parser = argparse.ArgumentParser(prog="python src/languages.py", description="Chat in four languages.")
    parser.add_argument("--config", help="main settings file (default: config/pipeline.toml)")
    parser.add_argument("--rules", help="language settings (default: config/languages.toml)")
    parser.add_argument("--token", help="your access token (default: the KB_TOKEN environment variable)")
    parser.add_argument("--now", help="pretend it is this time, e.g. 2026-12-05T10:00")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("detect", help="language, intents and details of a message")
    command.add_argument("text")
    command = commands.add_parser("chat", help="one message from a customer")
    command.add_argument("customer")
    command.add_argument("text")
    commands.add_parser("end-idle", help="end sessions without a message for 30 minutes (operator)")
    command = commands.add_parser("show", help="a customer's session and summary (viewer)")
    command.add_argument("customer")
    return parser


def cli(arguments=None):
    args = build_parser().parse_args(arguments)
    token = args.token or os.environ.get("KB_TOKEN")
    try:
        settings = main.load_settings(args.config)
        clock = Clock(datetime.fromisoformat(args.now).replace(tzinfo=None)) if args.now else Clock()
        desk = LanguageDesk(settings, args.rules, clock=clock)
        if args.command == "detect":
            language, confidence, mixed = detect_language(args.text, desk.rules)
            show({"language": language, "confidence": confidence, "mixed": mixed,
                  "intents": find_intents(args.text, desk.rules), "details": find_details(args.text)})
            return main.EXIT_OK
        if args.command == "chat":
            import policies
            chat_service = main.ChatService(settings, clock)
            knowledge = policies.KnowledgeAssistant(settings, clock=clock)

            def answer_english(question):
                return answer_from_faq_and_documents(question, chat_service, knowledge)

            show(desk.reply(args.customer, args.text, answer_english))
            return main.EXIT_OK
        AccessControl(settings, clock, main.Monitor(settings, clock)).check(
            token, COMMAND_PERMISSIONS[args.command], "cli")
        if args.command == "end-idle":
            show({"ended": desk.end_idle_sessions()})
        else:
            show(desk.load(args.customer))
        return main.EXIT_OK
    except AccessDenied as error:
        print(f"Access denied: {error}", file=sys.stderr)
        return main.EXIT_DENIED
    except (SettingsError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return main.EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(cli())
