"""Reading the customer's mood and escalating conversations (task 5).

Every customer message gets a mood label: positive, neutral, negative,
frustrated, urgent or sarcastic, with confidence scores. The words for each
mood are in config/sentiment.toml (English, Hinglish, Hindi, Odia, Bengali).

  1. Mood        words in the message give points to each mood; earlier
                 messages count too (40%). Praise together with a complaint
                 ("Great, my payment failed again") is sarcasm.
  2. Tone        a short sentence is put in front of the answer ("I'm really
                 sorry this has been so frustrating"). The answer itself, and
                 any policy in it, never changes.
  3. Escalation  a conversation goes to a senior person when
                   - a high-risk issue is mentioned (account hacked, charged
                     twice, legal threat), even if the customer is calm;
                   - 3 of the last 5 messages were negative;
                   - it has been negative and unresolved for 15 minutes.
  4. Queues      urgent + working hours -> priority queue; urgent + after
                 hours -> on-call queue; not urgent + after hours -> next
                 working day. Business hours come from config/tickets.toml.
  5. Records     each escalation saves the reason, the condition that
                 triggered it and a conversation summary (masked).

Commands:
  python src/sentiment.py analyse "Great, my payment failed again"
  python src/sentiment.py message chat-1 "I was charged twice!"   one message in a conversation
  python src/sentiment.py check                                   15-minute rule for all conversations (operator)
  python src/sentiment.py resolve chat-1                          the problem is solved (operator)
  python src/sentiment.py escalations                             all escalation records (viewer)
Add --now 2026-12-05T20:30 to pretend it is that time.
"""

import argparse
import os
import re
import secrets
import sys
import tomllib
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))      # so "import main" works from anywhere
import main  # noqa: E402
import tickets  # noqa: E402
from main import (  # noqa: E402
    AccessControl, AccessDenied, Clock, Monitor, SettingsError, append_to_log, clean_text, from_text,
    read_json, read_log, show, to_text, write_json,
)

RULES_FILE = main.PROJECT_FOLDER / "config" / "sentiment.toml"
# When two moods have the same score, the first one in this list wins.
MOODS = ["urgent", "sarcastic", "frustrated", "negative", "positive", "neutral"]


# =============================================================================
# 1. Settings
# =============================================================================

def load_sentiment_rules(path=None):
    path = Path(path) if path else RULES_FILE
    try:
        with open(path, "rb") as file:
            rules = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise SettingsError(f"cannot read {path}: {error}") from None
    for section in ["history", "tone", "escalation", "words", "sarcasm", "negation", "high_risk"]:
        if section not in rules:
            raise SettingsError(f"section [{section}] is missing in {path}")
    if rules["escalation"]["unresolved_minutes"] <= 0 or rules["escalation"]["repeated_negative"] <= 0:
        raise SettingsError("escalation: unresolved_minutes and repeated_negative must be above 0")
    return rules


# =============================================================================
# 2. The mood of a message
# =============================================================================

def has_word(text, word):
    """Latin words must be whole words ("bad" is not in "badhiya"). Hindi, Odia
    and Bengali words are matched anywhere: their letters do not have clear
    word edges for the computer."""
    if word.isascii():
        # (^|\W) means "the start of the text or a character that is not a letter or digit".
        return re.search(r"(^|\W)" + re.escape(word) + r"(\W|$)", text) is not None
    return word in text


def has_any_word(text, words):
    """Is at least one of the words in the text?"""
    for word in words:
        if has_word(text, word):
            return True
    return False


def is_negated(text, word, rules):
    """'not good', 'never helpful', 'accha nahi', 'ভালো না'."""
    # A "not" word before it, maybe with one word in between: "not very good".
    for negation in rules["negation"]["before"]:
        if re.search(r"\b" + re.escape(negation) + r"\s+(\w+\s+)?" + re.escape(word), text):
            return True
    # A "not" word right after it: "accha nahi".
    for negation in rules["negation"]["after"]:
        if re.search(re.escape(word) + r"\s*" + re.escape(negation), text):
            return True
    return False


def is_shouting(text):
    """MOSTLY CAPITAL LETTERS (at least 8 letters, more than 70% capitals)."""
    letters = 0
    capitals = 0
    for character in text:
        if character.isalpha() and character.isascii():
            letters += 1
            if character.isupper():
                capitals += 1
    return letters >= 8 and capitals > 0.7 * letters


def score_message(text, rules):
    """Points for each mood in one message, and the high-risk issues it mentions."""
    lower = text.lower()
    scores = {}
    for mood in MOODS:
        scores[mood] = 0.0

    # One point for every mood word in the message.
    for mood in ["negative", "frustrated", "urgent"]:
        for word in rules["words"][mood]:
            if has_word(lower, word):
                scores[mood] += 1
    for word in rules["words"]["positive"]:
        if has_word(lower, word):
            if is_negated(lower, word, rules):
                scores["negative"] += 1                    # "not happy" is negative
            else:
                scores["positive"] += 1

    if "!!" in text or is_shouting(text):
        scores["frustrated"] += 1

    # Sarcasm: a sarcastic phrase, or praise together with a complaint
    # ("Great, my payment failed again").
    phrase = has_any_word(lower, rules["sarcasm"]["phrases"])
    praise = has_any_word(lower, rules["sarcasm"]["praise"]) and scores["positive"] > 0
    complaint = scores["negative"] > 0 or scores["frustrated"] > 0
    if phrase or (praise and complaint):
        scores["sarcastic"] += 1 + scores["positive"]      # the praise is not meant: it counts as sarcasm
        scores["positive"] = 0

    high_risk = []
    for risk, words in rules["high_risk"].items():
        if has_any_word(lower, words):
            high_risk.append(risk)
    if high_risk:
        scores["urgent"] += 1
    return scores, high_risk


def read_mood(text, history, rules):
    """The mood of a message, using earlier messages too.

    `history` holds the points of earlier messages. Returns:
      label       the winning mood
      confidence  how clearly it beats the runner-up: winner / (winner + runner-up)
      scores      the share of all the signs that points to each mood
      points, high_risk"""
    points, high_risk = score_message(text, rules)
    weight = rules["history"]["weight"]

    # This message's points plus 40% (the weight) of the earlier messages' points.
    combined = {}
    for mood in MOODS:
        earlier_points = 0
        for earlier in history:
            earlier_points += earlier.get(mood, 0)
        combined[mood] = points[mood] + weight * earlier_points
    combined["neutral"] = 0.5                              # wins only when there is no other sign

    # The winner and the runner-up. On a tie, the mood that comes first in MOODS wins.
    label = None
    for mood in MOODS:
        if label is None or combined[mood] > combined[label]:
            label = mood
    runner_up = None
    for mood in MOODS:
        if mood != label and (runner_up is None or combined[mood] > combined[runner_up]):
            runner_up = mood
    confidence = combined[label] / (combined[label] + combined[runner_up])
    confidence = min(0.95, confidence)                     # never claim to be completely sure

    total = sum(combined.values())
    shares = {}
    for mood in MOODS:
        shares[mood] = round(combined[mood] / total, 2)
    return {"label": label, "confidence": round(confidence, 2), "scores": shares,
            "points": points, "high_risk": high_risk}


def adjust_tone(reply, mood, rules):
    """Put a fitting sentence in front of the reply. The reply itself does not change."""
    if mood["confidence"] < rules["tone"]["min_confidence"]:
        return reply
    return rules["tone"].get(mood["label"], "") + reply


# =============================================================================
# 3. Conversations and escalations
# =============================================================================

QUEUE_MESSAGES = {
    "priority": "I've passed this to a senior agent, who will contact you shortly.",
    "support": "I've passed this to a senior agent, who will look at it today.",
    "on_call": "I've passed this to our on-call team right away, even though our office is closed now.",
    "next_working_day": "Our office is closed now; a senior agent will contact you when we open ({due}).",
}


class SentimentDesk:
    """Remembers the mood of every conversation and escalates when a rule says so."""

    def __init__(self, settings, rules_file=None, ticket_rules_file=None, clock=None):
        self.settings = settings
        self.rules_file = rules_file
        self.ticket_rules_file = ticket_rules_file
        self.clock = clock if clock is not None else Clock()
        self.folder = settings["paths"]["data_folder"] / "sentiment"
        self.conversations = self.folder / "conversations"
        self.escalations_file = self.folder / "escalations.jsonl"
        self.monitor = Monitor(settings, self.clock)
        self.load_rules()

    def load_rules(self):
        """Read the settings again, so changes apply without a restart."""
        self.rules = load_sentiment_rules(self.rules_file)
        self.ticket_rules = tickets.load_rules(self.ticket_rules_file)

    def conversation(self, conversation_id):
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", conversation_id)     # only safe letters in file names
        conversation = read_json(self.conversations / f"{safe_id}.json")
        if conversation is None:                                       # a new conversation
            conversation = {"id": safe_id, "messages": [], "negative_since": None, "resolved": False,
                            "escalated": [], "escalations": []}
        return conversation

    def save(self, conversation):
        write_json(self.conversations / f"{conversation['id']}.json", conversation)

    # ----- a customer message ---------------------------------------------------

    def record(self, conversation_id, text):
        """Read the mood of a customer message, remember it and escalate when
        needed. Returns the mood plus the new escalations."""
        self.load_rules()
        now = self.clock.now()
        conversation = self.conversation(conversation_id)
        # The points of the last 5 messages (list[-5:] means "the last 5 items").
        history = []
        for message in conversation["messages"][-self.rules["history"]["messages"]:]:
            history.append(message["points"])
        mood = read_mood(clean_text(text), history, self.rules)
        conversation["messages"].append({"time": to_text(now), "text": tickets.mask_for_ticket(clean_text(text)),
                                         "label": mood["label"], "confidence": mood["confidence"],
                                         "points": mood["points"], "high_risk": mood["high_risk"]})
        if mood["label"] in self.rules["escalation"]["negative_labels"]:
            if not conversation["negative_since"]:
                conversation["negative_since"] = to_text(now)
            conversation["resolved"] = False
        elif mood["label"] == "positive":
            self.mark_resolved(conversation)                 # "thanks, it works now"
        mood["escalations"] = self.apply_rules(conversation, now)
        self.save(conversation)
        return mood

    def respond(self, conversation_id, text, reply):
        """For the web chat: record the message, adjust the tone of the reply and
        tell the customer when the conversation was escalated."""
        mood = self.record(conversation_id, text)
        reply = adjust_tone(reply, mood, self.rules)
        for escalation in mood["escalations"]:
            reply += " " + escalation["customer_message"]
        return reply

    # ----- escalation rules -------------------------------------------------------

    def apply_rules(self, conversation, now):
        """Check the three escalation rules. Each rule escalates a conversation once."""
        rules = self.rules["escalation"]
        found = []          # (key, reason, condition) for each rule that fires

        # Rule 1: the newest message (sent right now) mentions a high-risk issue.
        if conversation["messages"]:
            latest = conversation["messages"][-1]
            if latest["time"] == to_text(now):
                for risk in latest["high_risk"]:
                    risk_words = risk.replace("_", " ")             # "charged_twice" -> "charged twice"
                    found.append((f"high_risk:{risk}", f"high-risk issue: {risk_words}",
                                  f"the message mentions {risk_words} (words in [high_risk] {risk})"))

        # Rule 2: 3 of the last 5 messages were negative.
        recent = conversation["messages"][-rules["window"]:]
        negative = 0
        for message in recent:
            if message["label"] in rules["negative_labels"]:
                negative += 1
        if negative >= rules["repeated_negative"]:
            found.append(("repeated_negative", "the customer has been unhappy in several messages",
                          f"{negative} of the last {len(recent)} messages were negative "
                          f"(limit {rules['repeated_negative']} of {rules['window']})"))
        # Rule 3: negative and unresolved for 15 minutes.
        if conversation["negative_since"] and not conversation["resolved"]:
            minutes = (now - from_text(conversation["negative_since"])).total_seconds() / 60
            if minutes >= rules["unresolved_minutes"]:
                found.append(("unresolved_negative", "a negative conversation is still unresolved",
                              f"negative since {conversation['negative_since']}, unresolved for {minutes:.0f} "
                              f"minutes (limit {rules['unresolved_minutes']})"))
        new = []
        for key, reason, condition in found:
            if key not in conversation["escalated"]:
                new.append(self.escalate(conversation, key, reason, condition, now))
        return new

    def is_urgent(self, conversation):
        """Was any of the recent messages urgent or about a high-risk issue?"""
        recent = conversation["messages"][-self.rules["escalation"]["window"]:]
        for message in recent:
            if message["label"] == "urgent" or message["high_risk"]:
                return True
        return False

    def route(self, urgent, now):
        """Which queue, and by when someone must pick it up."""
        if tickets.is_business_time(now, self.ticket_rules):
            if urgent:
                return "priority", now
            return "support", now
        if urgent:
            return "on_call", now                                        # after hours, but it cannot wait
        return "next_working_day", tickets.next_business_opening(now, self.ticket_rules)

    def escalate(self, conversation, key, reason, condition, now):
        urgent = self.is_urgent(conversation)
        queue, due = self.route(urgent, now)
        record = {"id": "E-" + secrets.token_hex(3), "time": to_text(now), "conversation": conversation["id"],
                  "reason": reason, "condition": condition, "urgent": urgent, "queue": queue, "due": to_text(due),
                  "summary": self.summary(conversation),
                  "customer_message": QUEUE_MESSAGES[queue].format(due=tickets.nice_time(due))}
        conversation["escalated"].append(key)
        conversation["escalations"].append(record["id"])
        append_to_log(self.escalations_file, record)
        if urgent:
            level = "critical"
        else:
            level = "warning"
        self.monitor.raise_alert("conversation_escalated", level, f"{conversation['id']}: {reason} -> {queue} queue")
        return record

    def summary(self, conversation):
        """A short, masked summary for the person who takes over."""
        messages = conversation["messages"]
        # The last 5 messages, e.g. "[10:05 frustrated 80%] my video still does not play"
        lines = []
        for message in messages[-5:]:
            clock_time = message["time"][11:16]                       # "2026-12-05T10:05:00" -> "10:05"
            lines.append(f"[{clock_time} {message['label']} {message['confidence']:.0%}] {message['text'][:120]}")
        risks = []
        for message in messages:
            for risk in message["high_risk"]:
                if risk not in risks:
                    risks.append(risk)
        risks.sort()

        mood_now = "unknown"
        if messages:
            mood_now = messages[-1]["label"]
        negative_since = conversation["negative_since"] or "-"
        risk_text = "none"
        if risks:
            risk_text = ", ".join(risks)
        head = (f"{len(messages)} customer messages; mood now: {mood_now}; "
                f"negative since: {negative_since}; high-risk: {risk_text}.")
        return head + " Last messages: " + " | ".join(lines)

    # ----- time-based check and resolving ---------------------------------------

    def check(self, conversation_id=None):
        """Run the rules for every open conversation, or just one (the 15-minute
        rule needs this, because it fires when the customer is NOT writing)."""
        self.load_rules()
        now = self.clock.now()
        new = []
        if conversation_id:
            paths = [self.conversations / f"{self.conversation(conversation_id)['id']}.json"]
        elif self.conversations.exists():
            paths = sorted(self.conversations.glob("*.json"))
        else:
            paths = []                                         # no conversations yet
        for path in paths:
            conversation = read_json(path)
            if conversation and not conversation["resolved"]:
                found = self.apply_rules(conversation, now)
                if found:
                    self.save(conversation)
                    new += found
        return new

    def mark_resolved(self, conversation):
        conversation["resolved"] = True
        conversation["negative_since"] = None
        # Forget these two rules, so a new problem later may be escalated again.
        keep = []
        for key in conversation["escalated"]:
            if key not in ["repeated_negative", "unresolved_negative"]:
                keep.append(key)
        conversation["escalated"] = keep

    def resolve(self, conversation_id):
        conversation = self.conversation(conversation_id)
        self.mark_resolved(conversation)
        self.save(conversation)
        return conversation

    def escalation_records(self):
        return read_log(self.escalations_file)


# =============================================================================
# 4. Command line
# =============================================================================

COMMAND_PERMISSIONS = {"check": "update", "resolve": "update", "escalations": "view", "show": "view"}


def build_parser():
    parser = argparse.ArgumentParser(prog="python src/sentiment.py", description="Customer mood and escalations.")
    parser.add_argument("--config", help="main settings file (default: config/pipeline.toml)")
    parser.add_argument("--rules", help="mood settings (default: config/sentiment.toml)")
    parser.add_argument("--token", help="your access token (default: the KB_TOKEN environment variable)")
    parser.add_argument("--now", help="pretend it is this time, e.g. 2026-12-05T20:30")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("analyse", help="the mood of a message (nothing is saved)")
    command.add_argument("text")
    command.add_argument("--history", action="append", default=[], help="an earlier message (repeat for more)")
    command = commands.add_parser("message", help="a customer message in a conversation")
    command.add_argument("conversation")
    command.add_argument("text")
    commands.add_parser("check", help="escalate negative conversations unresolved for too long (operator)")
    command = commands.add_parser("resolve", help="mark a conversation as solved (operator)")
    command.add_argument("conversation")
    commands.add_parser("escalations", help="all escalation records (viewer)")
    command = commands.add_parser("show", help="one conversation with the mood of each message (viewer)")
    command.add_argument("conversation")
    return parser


def cli(arguments=None):
    args = build_parser().parse_args(arguments)
    token = args.token or os.environ.get("KB_TOKEN")
    try:
        settings = main.load_settings(args.config)
        clock = Clock(datetime.fromisoformat(args.now).replace(tzinfo=None)) if args.now else Clock()
        desk = SentimentDesk(settings, args.rules, clock=clock)
        if args.command == "analyse":
            history = []
            for text in args.history:
                points, _ = score_message(clean_text(text), desk.rules)
                history.append(points)
            mood = read_mood(clean_text(args.text), history, desk.rules)
            show({"label": mood["label"], "confidence": mood["confidence"], "scores": mood["scores"],
                  "high_risk": mood["high_risk"]})
            return main.EXIT_OK
        if args.command == "message":
            mood = desk.record(args.conversation, args.text)
            show({"label": mood["label"], "confidence": mood["confidence"], "high_risk": mood["high_risk"],
                  "escalations": mood["escalations"]})
            return main.EXIT_OK
        AccessControl(settings, clock, desk.monitor).check(token, COMMAND_PERMISSIONS[args.command], "cli")
        if args.command == "check":
            show({"escalated": desk.check()})
        elif args.command == "resolve":
            show({"resolved": desk.resolve(args.conversation)["id"]})
        elif args.command == "escalations":
            show(desk.escalation_records())
        else:
            show(desk.conversation(args.conversation))
        return main.EXIT_OK
    except AccessDenied as error:
        print(f"Access denied: {error}", file=sys.stderr)
        return main.EXIT_DENIED
    except (SettingsError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return main.EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(cli())
