"""Support tickets for the customer-service chatbot (task 2).

When the chatbot cannot solve a customer's problem, the conversation becomes a
structured support ticket:

  1. Details     the customer, order, product, issue, evidence and contact
                 details are read from the conversation. Missing mandatory
                 details are asked for before the ticket is created.
  2. Priority    points for severity, upset words, waiting time, customer
                 impact and repeat contacts, plus the SLA rule "this kind of
                 issue is never below priority X".
  3. Routing     to an agent with the right skill who is available and has the
                 fewest open tickets, during business hours. Otherwise the
                 ticket waits in a queue.
  4. SLA         a deadline counted in working hours (weekends and holidays do
                 not count), a warning when 75% of the time is used up and an
                 escalation to the team lead when the deadline is missed.
  5. Duplicates  the same customer with the same issue -> added to the open
                 ticket. Different customers with the same issue -> grouped.
                 One conversation with two unrelated issues -> two tickets.
  6. Handoff     a summary for the agent, with personal data masked.

Settings: config/tickets.toml. Tickets are saved in kb_data/tickets/.

Commands (staff need an access token, the same tokens as main.py):
  python src/tickets.py create --message "..."     a customer reports a problem
  python src/tickets.py list                       open tickets (viewer)
  python src/tickets.py show T-0001                handoff summary (viewer)
  python src/tickets.py check                      SLA warnings, breaches, queue (operator)
  python src/tickets.py watch --steps 20           keep checking (operator)
  python src/tickets.py resolve T-0001             close a ticket (operator)
  python src/tickets.py agent Asha --away          staff availability (operator)
Add --now 2026-12-05T18:30 to any command to pretend it is that time.

Sections in this file
   1. Settings                 5. The ticket desk
   2. Working hours            6. Web chat and Tickets page
   3. Reading the conversation 7. Command line
   4. Similar texts
"""

import argparse
import os
import re
import secrets
import sys
import time
import tomllib
from datetime import datetime, timedelta
from pathlib import Path

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parent))      # so "import main" works from anywhere
import main  # noqa: E402
from main import (  # noqa: E402
    AccessControl, AccessDenied, Clock, Monitor, SettingsError, append_to_log, clean_text,
    find_prompt_injection, from_text, load_settings, mask_personal_data, parse_time, read_json, show,
    to_text, write_json,
)


# =============================================================================
# 1. Settings
# =============================================================================

RULES_FILE = main.PROJECT_FOLDER / "config" / "tickets.toml"
PRIORITIES = ["P1", "P2", "P3", "P4"]            # P1 is the most urgent
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SECTIONS = ["business_hours", "sla", "priority", "details", "issue_types", "products", "teams", "agents"]

# How the chatbot asks for a missing detail.
DETAIL_QUESTIONS = {
    "customer_name": "your name",
    "contact": "an email address or phone number we can reach you on",
    "order_id": "your order ID (for example ORD-48213)",
    "product": "which course or product this is about",
}


def load_rules(path=None):
    """Read config/tickets.toml and check it, so a mistake is reported straight away."""
    path = Path(path) if path else RULES_FILE
    try:
        with open(path, "rb") as file:
            rules = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise SettingsError(f"cannot read {path}: {error}") from None
    for section in SECTIONS:
        if section not in rules:
            raise SettingsError(f"section [{section}] is missing in {path}")

    hours = rules["business_hours"]
    if not hours["days"] or any(day not in DAY_NAMES for day in hours["days"]):
        raise SettingsError(f"business_hours: days must be some of {', '.join(DAY_NAMES)}")
    if parse_time(hours["start"]) >= parse_time(hours["end"]):
        raise SettingsError("business_hours: start must be before end")
    try:
        hours["holidays"] = [datetime.strptime(day, "%Y-%m-%d").date() for day in hours.get("holidays", [])]
    except ValueError:
        raise SettingsError("business_hours: holidays must look like 2026-12-25") from None

    sla = rules["sla"]
    sla.setdefault("warning_at", 0.75)
    for priority in PRIORITIES:
        if not isinstance(sla.get(priority), (int, float)) or sla[priority] <= 0:
            raise SettingsError(f"sla: {priority} must be a number of working hours above 0")
    if not 0 < sla["warning_at"] < 1:
        raise SettingsError("sla: warning_at must be between 0 and 1 (0.75 = 75%)")

    rules["priority"].setdefault("incident_size", 3)
    rules["details"].setdefault("mandatory", ["customer_name", "contact"])
    if "general" not in rules["issue_types"]:
        raise SettingsError("issue_types: a 'general' issue type is needed")
    for name, issue in rules["issue_types"].items():
        issue.setdefault("keywords", [])
        issue.setdefault("severity", 1)
        issue.setdefault("mandatory", [])
        issue.setdefault("minimum_priority", "P4")
        if issue.get("team") not in rules["teams"]:
            raise SettingsError(f"issue_types.{name}: team '{issue.get('team')}' is not in [teams]")
        if issue["minimum_priority"] not in PRIORITIES:
            raise SettingsError(f"issue_types.{name}: minimum_priority must be one of {PRIORITIES}")
        for detail in issue["mandatory"]:
            if detail not in DETAIL_QUESTIONS:
                raise SettingsError(f"issue_types.{name}: unknown mandatory detail '{detail}'")
    for agent in rules["agents"]:
        agent.setdefault("available", True)
        agent.setdefault("max_open_tickets", 5)
        for skill in agent["skills"]:
            if skill not in rules["issue_types"]:
                raise SettingsError(f"agent {agent['name']}: unknown skill '{skill}'")
    return rules


# =============================================================================
# 2. Working hours: SLA time only counts while the support team works
# =============================================================================

def working_period(day, rules):
    """The start and end of work on this day, or None on weekends and holidays."""
    hours = rules["business_hours"]
    if DAY_NAMES[day.weekday()] not in hours["days"] or day in hours["holidays"]:
        return None
    return (datetime.combine(day, parse_time(hours["start"])),
            datetime.combine(day, parse_time(hours["end"])))


def is_business_time(when, rules):
    period = working_period(when.date(), rules)
    return period is not None and period[0] <= when < period[1]


def next_business_opening(when, rules):
    """`when` itself if the team is working then, otherwise when work starts next."""
    day = when.date()
    for _ in range(400):
        period = working_period(day, rules)
        if period and when < period[1]:
            return max(when, period[0])
        day += timedelta(days=1)
    raise SettingsError("there is no working day in the next year: check business_hours")


def add_working_hours(start, hours, rules):
    """The moment when `hours` working hours have passed after `start`.
    Nights, weekends and holidays are skipped."""
    remaining = timedelta(hours=hours)
    current = start
    while True:
        current = next_business_opening(current, rules)
        end_of_day = working_period(current.date(), rules)[1]
        if remaining <= end_of_day - current:
            return current + remaining
        remaining -= end_of_day - current
        current = end_of_day


def working_hours_between(start, end, rules):
    """How many working hours lie between start and end."""
    total = timedelta()
    day = start.date()
    while day <= end.date():
        period = working_period(day, rules)
        if period:
            begin, finish = max(start, period[0]), min(end, period[1])
            if finish > begin:
                total += finish - begin
        day += timedelta(days=1)
    return total.total_seconds() / 3600


def nice_time(when):
    """2026-12-07 10:00 -> 'Mon 07 Dec, 10:00'"""
    return f"{when:%a %d %b, %H:%M}"


# =============================================================================
# 3. Reading the conversation: details, issue types, mood, waiting time
# =============================================================================

EMAIL_PATTERN = main.PERSONAL_DATA_PATTERNS[0][1]
PHONE_PATTERNS = [pattern for label, pattern in main.PERSONAL_DATA_PATTERNS if label == "PHONE"]

NAME_PATTERNS = [
    r"\b(?:[Mm]y name is|I am|I'm|[Nn]ame\s*:)\s+([A-Z][a-z]+(?: [A-Z][a-z]+)?)",
    r"\b[Mm]y name is\s+([a-z]+)",                      # "my name is rahul"
]
NOT_NAMES = ["Not", "Very", "Still", "Unable", "Facing", "Having", "Getting", "Trying", "So", "Really",
             "Writing", "Waiting", "Sorry", "From", "Here", "Just", "Also", "Already", "Done"]

# ORD-48213, INV 2291 ... or a code after the word "order".
ORDER_PATTERNS = [
    r"\b((?:ORD|INV|NC)[- #]?\d{4,})\b",
    r"\border\s*(?:id|no\.?|number|#)?\s*(?:is|:|#|-)?\s*#?\s*([A-Z0-9][A-Z0-9-]{3,})",
]
TRANSACTION_PATTERN = (r"\b(?:transaction|txn|utr|reference|ref)\s*(?:id|no\.?|number)?\s*(?:is|:|#|-)?\s*"
                       r"([A-Z0-9]{8,})")

EVIDENCE_WORDS = ["screenshot", "receipt", "invoice", "bank statement", "photo", "attached", "attachment",
                  "confirmation email", "error message", "error code", "recording"]

# Upset words. Strong ones give 2 points, mild ones 1 (2 or more mild ones: 2).
STRONG_UPSET_WORDS = ["worst", "fraud", "scam", "cheated", "cheat", "unacceptable", "furious", "angry",
                      "pathetic", "ridiculous", "useless", "disgusting", "legal action", "consumer court",
                      "never again", "horrible", "terrible"]
MILD_UPSET_WORDS = ["disappointed", "frustrated", "annoyed", "upset", "not happy", "unhappy", "still not",
                    "no response", "no reply", "urgent", "urgently", "asap", "immediately"]

# Words that say many people are affected.
IMPACT_WORDS = ["all students", "every student", "everyone", "whole batch", "entire batch", "many students",
                "all of us", "my whole team", "nobody can", "no one can", "all learners", "other students"]

NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                "ten": 10}
UNIT_HOURS = {"hour": 1, "hr": 1, "day": 24, "week": 168, "month": 720}
NUMBER = r"(\d+|a|an|one|two|three|four|five|six|seven|ten)"
UNIT = r"(hour|hr|day|week|month)s?"
WAITING_PATTERNS = [
    r"\b(?:for|since|from|past|last|over)\s+(?:the\s+)?(?:last\s+|past\s+)?" + NUMBER + r"\s*" + UNIT + r"\b",
    r"\b" + NUMBER + r"\s*" + UNIT + r"\s+ago\b",
]


def mask_for_ticket(text):
    """Personal data masking from main.py, plus payment transaction IDs."""
    text = mask_personal_data(text)
    return re.sub(TRANSACTION_PATTERN, lambda match: match.group(0).replace(match.group(1), "[TRANSACTION]"),
                  text, flags=re.IGNORECASE)


def contains_word(text, word):
    """True if `word` (or phrase) appears in `text` as a whole word."""
    return re.search(r"\b" + re.escape(word) + r"\b", text) is not None


def find_customer_name(text, rules):
    product_words = [word for words in rules["products"].values() for word in words]
    for pattern in NAME_PATTERNS:
        for match in re.finditer(pattern, text):
            name = match.group(1).strip()
            first_word = name.split()[0]
            if first_word.title() in NOT_NAMES or name.lower() in product_words:
                continue
            return name.title()
    return None


def find_order_id(text):
    for pattern in ORDER_PATTERNS:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            code = match.group(1).upper().replace(" ", "-").replace("#", "-")
            if any(character.isdigit() for character in code):
                return code
    return None


def same_order(first, second):
    """ORD-48213 and 48213 are the same order. A missing order ID matches anything."""
    if not first or not second:
        return True
    return re.sub(r"\D", "", first) == re.sub(r"\D", "", second)


def find_product(text, rules):
    lower = text.lower()
    for product, words in rules["products"].items():
        if any(contains_word(lower, word) for word in words):
            return product
    return None


def detect_issue_type(text, rules):
    """The issue type whose keywords appear most often (ties: the first in the settings)."""
    lower = text.lower()
    best, best_hits = "general", 0
    for name, issue in rules["issue_types"].items():
        hits = sum(1 for word in issue["keywords"] if contains_word(lower, word))
        if hits > best_hits:
            best, best_hits = name, hits
    return best


def find_upset_words(text):
    """Returns (points 0-2, the words found)."""
    lower = text.lower()
    strong = [word for word in STRONG_UPSET_WORDS if contains_word(lower, word)]
    mild = [word for word in MILD_UPSET_WORDS if contains_word(lower, word)]
    shouting = "!!" in text or any(word.isupper() and word.isalpha() and len(word) >= 4 for word in text.split())
    if shouting:
        mild.append("shouting (!! or CAPITALS)")
    if strong:
        return 2, strong + mild
    return min(len(mild), 2), mild


def find_waiting_hours(text):
    """How long the customer says they have been waiting ("for 3 days" -> 72)."""
    lower = text.lower()
    hours = 24 if re.search(r"\b(since|from) yesterday\b", lower) else 0
    for pattern in WAITING_PATTERNS:
        for number, unit in re.findall(pattern, lower):
            amount = int(number) if number.isdigit() else NUMBER_WORDS[number]
            hours = max(hours, amount * UNIT_HOURS[unit])
    return hours


def extract_details(text, rules):
    """Everything we can read from the customer's messages (not yet masked)."""
    email = re.search(EMAIL_PATTERN, text)
    phone = None
    for pattern in PHONE_PATTERNS:
        match = re.search(pattern, text)
        if match:
            phone = match.group(0)
            break
    transaction = None
    for match in re.finditer(TRANSACTION_PATTERN, text, re.IGNORECASE):
        if any(character.isdigit() for character in match.group(1)):
            transaction = match.group(1).upper()
            break
    lower = text.lower()
    upset_points, upset_words = find_upset_words(text)
    return {
        "customer_name": find_customer_name(text, rules),
        "email": email.group(0) if email else None,
        "phone": phone,
        "transaction_id": transaction,
        "evidence": [word for word in EVIDENCE_WORDS if contains_word(lower, word)],
        "upset_points": upset_points,
        "upset_words": upset_words,
        "impact_words": [word for word in IMPACT_WORDS if contains_word(lower, word)],
        "waiting_hours": find_waiting_hours(text),
    }


def split_sentences(texts):
    sentences = []
    for text in texts:
        for part in re.split(r"(?<=[.!?])\s+|\n+|\s+and also\s+|\s+also,?\s+", text):
            if part.strip():
                sentences.append(part.strip())
    return sentences


def split_into_issues(texts, rules):
    """Group the customer's sentences into separate issues.

    Each sentence gets an issue type. Issue types handled by the same team stay
    one ticket ("I can't log in" + "the page shows an error" = one problem).
    Issue types of different teams are unrelated issues and become separate
    tickets ("my payment failed" + "my certificate is missing" = two tickets).
    Sentences without an issue (greetings, contact details) belong to all.

    Returns a list of {"issue_type", "sentences", "own_sentences"}."""
    teams = {}          # team -> {"types": {issue type: count}, "sentences": [...]}
    shared = []
    for sentence in split_sentences(texts):
        issue_type = detect_issue_type(sentence, rules)
        if issue_type == "general":
            shared.append(sentence)
            continue
        team = rules["issue_types"][issue_type]["team"]
        group = teams.setdefault(team, {"types": {}, "sentences": []})
        group["types"][issue_type] = group["types"].get(issue_type, 0) + 1
        group["sentences"].append(sentence)

    if not teams:
        return [{"issue_type": "general", "sentences": shared, "own_sentences": shared}]
    issues = []
    for group in teams.values():
        # The most mentioned type of this team; on a tie the more severe one.
        issue_type = max(group["types"], key=lambda name: (group["types"][name],
                                                            rules["issue_types"][name]["severity"]))
        issues.append({"issue_type": issue_type, "sentences": group["sentences"] + shared,
                       "own_sentences": group["sentences"]})
    return issues


# =============================================================================
# 4. Similar texts (to group reports of the same problem)
# =============================================================================

def text_similarity(first, second):
    """0 = nothing in common, 1 = the same text. Compares pieces of words,
    like the FAQ search in main.py."""
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    try:
        vectors = vectorizer.fit_transform([first.lower(), second.lower()])
    except ValueError:            # no letters at all
        return 0.0
    return float(cosine_similarity(vectors[0], vectors[1])[0][0])


RELATED_SIMILARITY = 0.25       # how alike two reports must be to count as the same problem
RELATED_WITHIN_HOURS = 48       # only reports from the last two days are grouped


# =============================================================================
# 5. The ticket desk
# =============================================================================

class TicketDesk:
    """Creates, prioritises, routes and watches support tickets.

    The settings file is read again before every action, so changes to the SLA
    rules, holidays or staff apply while the system is running."""

    def __init__(self, settings, rules_file=None, clock=None):
        self.settings = settings
        self.rules_file = rules_file or RULES_FILE
        self.clock = clock if clock is not None else Clock()
        self.folder = settings["paths"]["data_folder"] / "tickets"
        self.tickets_file = self.folder / "tickets.json"
        self.log_file = self.folder / "ticket_log.jsonl"
        self.monitor = Monitor(settings, self.clock)
        self.rules = load_rules(self.rules_file)

    # ----- saving -------------------------------------------------------------

    def load(self):
        data = read_json(self.tickets_file, None) or {}
        data.setdefault("next_ticket", 1)
        data.setdefault("next_group", 1)
        data.setdefault("tickets", {})
        data.setdefault("agents_away", [])          # names of agents marked away while running
        data.setdefault("incidents_reported", [])   # groups we already raised an alert for
        return data

    def save(self, data):
        write_json(self.tickets_file, data)

    def note(self, ticket, event, detail=""):
        """Write something that happened to a ticket in its history and in the
        ticket log (masked, so the log never holds personal data)."""
        entry = {"time": to_text(self.clock.now()), "event": event, "detail": mask_for_ticket(detail)}
        ticket["history"].append(entry)
        append_to_log(self.log_file, {"ticket": ticket["id"], **entry})

    def open_tickets(self, data):
        return [ticket for ticket in data["tickets"].values() if ticket["status"] != "resolved"]

    # ----- from a conversation to tickets -------------------------------------

    def tickets_from_conversation(self, conversation):
        """Turn the customer's messages into tickets.

        Returns {"status": "need_more_info", "missing": [...], "reply": question}
        when mandatory details are missing, otherwise {"status": "done",
        "results": [one result per issue], "reply": message for the customer}."""
        self.rules = load_rules(self.rules_file)
        start = conversation.get("ticket_start") or 0
        messages = [message for message in conversation["messages"][start:] if message["role"] == "customer"]
        texts = [clean_text(message["text"]) for message in messages]
        if not texts:
            return {"status": "need_more_info", "missing": ["issue"],
                    "reply": "Please describe your problem, and I will create a support ticket for you."}
        full_text = "\n".join(texts)
        details = extract_details(full_text, self.rules)
        issues = split_into_issues(texts, self.rules)
        if not details["customer_name"]:
            details["customer_name"] = conversation.get("customer_name")     # they answered just "Meena"
        if not details["customer_name"]:
            details["customer_name"] = self.known_name(details)    # a returning customer

        # Order and product: from the issue's own sentences. With one issue,
        # anything said in the conversation counts.
        missing = []
        for issue in issues:
            own_text = " ".join(issue["own_sentences"] if len(issues) > 1 else texts)
            issue["order_id"] = find_order_id(own_text)
            issue["product"] = find_product(own_text, self.rules)
            if not issue["product"] and len(issues) > 1:
                issue["product"] = find_product(" ".join(issue["sentences"]), self.rules)
            present = {
                "customer_name": details["customer_name"],
                "contact": details["email"] or details["phone"],
                "order_id": issue["order_id"],
                "product": issue["product"],
            }
            needed = self.rules["details"]["mandatory"] + self.rules["issue_types"][issue["issue_type"]]["mandatory"]
            for detail in needed:
                if not present[detail] and detail not in missing:
                    missing.append(detail)
        if missing:
            questions = [DETAIL_QUESTIONS[detail] for detail in missing]
            listed = questions[0] if len(questions) == 1 else ", ".join(questions[:-1]) + " and " + questions[-1]
            return {"status": "need_more_info", "missing": missing,
                    "reply": f"I'm sorry I couldn't solve this myself. To create a support ticket, "
                             f"please share {listed}."}

        first_time = from_text(messages[0].get("time")) or self.clock.now()
        hours_waited = (self.clock.now() - first_time).total_seconds() / 3600
        details["waiting_hours"] = max(details["waiting_hours"], round(hours_waited, 1))
        details["suspicious"] = find_prompt_injection(full_text) is not None
        results = [self.open_ticket(details, issue, conversation) for issue in issues]
        reply = " ".join(result["reply"] for result in results)
        if len(results) > 1:
            reply = f"You mentioned {len(results)} different problems, so I created a ticket for each. " + reply
        return {"status": "done", "results": results, "reply": reply}

    def known_name(self, details):
        """The name from an earlier ticket with the same e-mail or phone, so a
        returning customer is not asked for their name again."""
        email = (details["email"] or "").lower()
        phone = re.sub(r"\D", "", details["phone"] or "")
        for ticket in self.load()["tickets"].values():
            if ticket["customer_key"] in [email, phone] and ticket["customer"]["name"]:
                return ticket["customer"]["name"]
        return None

    def open_ticket(self, details, issue, conversation):
        """Create one ticket, or add to the customer's open ticket for the same issue."""
        rules = self.rules
        now = self.clock.now()
        data = self.load()
        customer_key = ((details["email"] or "").lower() or re.sub(r"\D", "", details["phone"] or "")
                        or "conversation:" + conversation["id"])
        masked_text = mask_for_ticket(" ".join(issue["sentences"]))
        problem = mask_for_ticket(" ".join(issue["own_sentences"]) or " ".join(issue["sentences"]))

        # 1. The same customer about the same issue again: a duplicate.
        for ticket in self.open_tickets(data):
            if (ticket["customer_key"] == customer_key and ticket["issue_type"] == issue["issue_type"]
                    and same_order(ticket["order_id"], issue["order_id"])):
                ticket["repeat_contacts"] += 1
                ticket["messages"].append(masked_text)
                ticket["order_id"] = ticket["order_id"] or issue["order_id"]
                ticket["upset_points"] = max(ticket["upset_points"], details["upset_points"])
                ticket["upset_words"] = sorted(set(ticket["upset_words"] + details["upset_words"]))
                old_priority = ticket["priority"]
                self.update_priority(ticket, data)
                self.set_deadline(ticket)
                self.note(ticket, "duplicate_request",
                          f"the customer reported the same issue again (contact {ticket['repeat_contacts'] + 1})")
                self.save(data)
                change = (f" and raised its priority from {old_priority} to {ticket['priority']}"
                          if ticket["priority"] != old_priority else "")
                return {"status": "duplicate", "ticket_id": ticket["id"],
                        "reply": f"You already have an open ticket {ticket['id']} for this "
                                 f"{issue['issue_type'].replace('_', ' ')} issue. I added your new message to it{change}."}

        # 2. A new ticket.
        number = data["next_ticket"]
        data["next_ticket"] += 1
        issue_rules = rules["issue_types"][issue["issue_type"]]
        ticket = {
            "id": f"T-{number:04d}",
            "created": to_text(now),
            "status": "new",
            "customer_key": customer_key,
            "customer": {"name": details["customer_name"], "email": details["email"], "phone": details["phone"]},
            "order_id": issue["order_id"],
            "product": issue["product"],
            "issue_type": issue["issue_type"],
            "issue": problem[:400],
            "evidence": details["evidence"],
            "transaction_id": details["transaction_id"],
            "messages": [masked_text],
            "team": issue_rules["team"],
            "assigned_to": None,
            "queue_reason": None,
            "upset_points": details["upset_points"],
            "upset_words": details["upset_words"],
            "waiting_hours": details["waiting_hours"],
            "impact_words": details["impact_words"],
            "repeat_contacts": 0,
            "suspicious_text": details["suspicious"],
            "group": None,
            "priority": None,
            "priority_points": 0,
            "priority_reasons": [],
            "sla_hours": None,
            "deadline": None,
            "warned": False,
            "breached": False,
            "escalated_to": None,
            "history": [],
        }
        data["tickets"][ticket["id"]] = ticket
        self.note(ticket, "created", f"{issue['issue_type']} issue from {details['customer_name']}")
        if ticket["suspicious_text"]:
            self.note(ticket, "suspicious_text", "the message contains instructions aimed at the chatbot; "
                                                 "they were treated as plain text")

        # 3. Other customers with the same problem: group the reports.
        self.group_related(ticket, data)
        # 4. Priority, deadline and the right agent.
        self.update_priority(ticket, data)
        self.set_deadline(ticket)
        self.route(ticket, data)
        self.save(data)
        return {"status": "created", "ticket_id": ticket["id"], "reply": self.customer_message(ticket)}

    def customer_message(self, ticket):
        """What the chatbot tells the customer after creating a ticket."""
        kind = ticket["issue_type"].replace("_", " ")
        deadline = from_text(ticket["deadline"])
        text = f"I created support ticket {ticket['id']} for your {kind} issue (priority {ticket['priority']})."
        if ticket["status"] == "assigned":
            text += f" Our {ticket['team'].replace('_', ' ')} team is on it."
        elif not is_business_time(self.clock.now(), self.rules):
            hours = self.rules["business_hours"]
            opening = next_business_opening(self.clock.now(), self.rules)
            text += (f" Our support team works {hours['days'][0]}-{hours['days'][-1]}, "
                     f"{hours['start']}-{hours['end']}, so we will start on it {nice_time(opening)}.")
        else:
            text += " All the right specialists are busy right now, so your ticket is waiting first in line."
        return text + f" You will hear from us by {nice_time(deadline)}."

    # ----- priority -----------------------------------------------------------

    def update_priority(self, ticket, data):
        """Priority from points: severity, upset words, waiting time, impact and
        repeat contacts. Then the SLA rule: an issue type's minimum priority."""
        rules = self.rules
        issue_rules = rules["issue_types"][ticket["issue_type"]]
        points = issue_rules["severity"]
        reasons = [f"{ticket['issue_type']} issue: severity {issue_rules['severity']}"]
        if ticket["upset_points"]:
            points += ticket["upset_points"]
            reasons.append(f"upset customer ({', '.join(ticket['upset_words'])}): +{ticket['upset_points']}")
        if ticket["waiting_hours"] >= 24:
            points += 2
            reasons.append(f"waiting {ticket['waiting_hours']:g} hours: +2")
        elif ticket["waiting_hours"] >= 4:
            points += 1
            reasons.append(f"waiting {ticket['waiting_hours']:g} hours: +1")
        group_size = self.group_size(ticket, data)
        if ticket["impact_words"]:
            points += 2
            reasons.append(f"many people affected ({', '.join(ticket['impact_words'])}): +2")
        elif group_size >= rules["priority"]["incident_size"]:
            points += 2
            reasons.append(f"{group_size} customers report the same problem: +2")
        if ticket["repeat_contacts"]:
            extra = min(ticket["repeat_contacts"], 2)
            points += extra
            reasons.append(f"customer contacted us {ticket['repeat_contacts'] + 1} times: +{extra}")

        priority = "P4"
        for level in ["P3", "P2", "P1"]:
            if points >= rules["priority"][level]:
                priority = level
        minimum = issue_rules["minimum_priority"]
        if PRIORITIES.index(priority) > PRIORITIES.index(minimum):
            reasons.append(f"SLA rule: {ticket['issue_type']} issues are at least {minimum}")
            priority = minimum

        if ticket["priority"] and priority != ticket["priority"]:
            self.note(ticket, "priority_changed", f"{ticket['priority']} -> {priority}")
        ticket["priority"] = priority
        ticket["priority_points"] = points
        ticket["priority_reasons"] = reasons

    # ----- grouping related reports -------------------------------------------

    def group_size(self, ticket, data):
        if not ticket["group"]:
            return 1
        return sum(1 for other in self.open_tickets(data) if other["group"] == ticket["group"])

    def group_related(self, ticket, data):
        """Different customers reporting the same problem (same issue type, same
        product and similar words, within two days) are put in one group. A big
        group raises an incident alert and the priority of all its tickets."""
        created = from_text(ticket["created"])
        related = []
        for other in self.open_tickets(data):
            if other["id"] == ticket["id"] or other["customer_key"] == ticket["customer_key"]:
                continue
            if other["issue_type"] != ticket["issue_type"]:
                continue
            if ticket["product"] and other["product"] and ticket["product"] != other["product"]:
                continue
            if created - from_text(other["created"]) > timedelta(hours=RELATED_WITHIN_HOURS):
                continue
            if text_similarity(ticket["issue"], other["issue"]) >= RELATED_SIMILARITY:
                related.append(other)
        if not related:
            return
        group = next((other["group"] for other in related if other["group"]), None)
        if not group:
            group = f"G-{data['next_group']:03d}"
            data["next_group"] += 1
        for member in related + [ticket]:
            if member["group"] != group:
                member["group"] = group
                self.note(member, "grouped", f"same problem as other customers (group {group})")

        size = self.group_size(ticket, data)
        if size >= self.rules["priority"]["incident_size"] and group not in data["incidents_reported"]:
            data["incidents_reported"].append(group)
            self.monitor.raise_alert("possible_incident", "warning",
                                     f"{size} customers report the same {ticket['issue_type']} problem "
                                     f"(group {group}): {ticket['issue'][:80]}")
            for member in self.open_tickets(data):
                if member["group"] == group and member["id"] != ticket["id"]:
                    self.update_priority(member, data)
                    self.set_deadline(member)

    # ----- routing ------------------------------------------------------------

    def agent_is_available(self, agent, data):
        return agent["available"] and agent["name"] not in data["agents_away"]

    def workload(self, name, data):
        return sum(1 for ticket in self.open_tickets(data) if ticket["assigned_to"] == name)

    def route(self, ticket, data):
        """Give the ticket to the agent with the right skill who is available and
        has the fewest open tickets. Outside business hours, or when nobody
        suitable is free, the ticket waits in the queue."""
        now = self.clock.now()
        if not is_business_time(now, self.rules):
            opening = next_business_opening(now, self.rules)
            self.put_in_queue(ticket, f"outside business hours; work starts {nice_time(opening)}")
            return
        skilled = [agent for agent in self.rules["agents"] if ticket["issue_type"] in agent["skills"]]
        if not skilled:      # nobody has this skill at all: the general team helps
            skilled = [agent for agent in self.rules["agents"] if "general" in agent["skills"]]
        free = [agent for agent in skilled
                if self.agent_is_available(agent, data)
                and self.workload(agent["name"], data) < agent["max_open_tickets"]]
        if not free:
            reason = f"no {ticket['issue_type'].replace('_', ' ')} agent is available"
            if ticket["queue_reason"] != reason:
                self.monitor.raise_alert("team_unavailable", "warning",
                                         f"{ticket['id']} is waiting: {reason} (team {ticket['team']})")
            self.put_in_queue(ticket, reason)
            return
        chosen = min(free, key=lambda agent: (self.workload(agent["name"], data), agent["name"]))
        ticket["status"] = "assigned"
        ticket["assigned_to"] = chosen["name"]
        ticket["queue_reason"] = None
        self.note(ticket, "assigned", f"to {chosen['name']} ({self.workload(chosen['name'], data)} open tickets)")

    def put_in_queue(self, ticket, reason):
        if ticket["status"] != "queued" or ticket["queue_reason"] != reason:
            self.note(ticket, "queued", reason)
        ticket["status"] = "queued"
        ticket["assigned_to"] = None
        ticket["queue_reason"] = reason

    # ----- SLA ----------------------------------------------------------------

    def set_deadline(self, ticket):
        """Deadline = created time + the SLA hours of the priority, in working hours."""
        hours = self.rules["sla"][ticket["priority"]]
        deadline = to_text(add_working_hours(from_text(ticket["created"]), hours, self.rules))
        if ticket["deadline"] and deadline != ticket["deadline"]:
            self.note(ticket, "deadline_changed", f"{ticket['deadline']} -> {deadline} ({ticket['priority']}, {hours:g} working hours)")
        ticket["sla_hours"] = hours
        ticket["deadline"] = deadline

    def check(self):
        """Run regularly (the watch command does it every few minutes).

        For every open ticket: apply the current settings (SLA rules may have
        changed), give waiting tickets to agents who are free now, move tickets
        away from agents who became unavailable, warn at 75% of the SLA time and
        escalate to the team lead when the deadline is missed."""
        self.rules = load_rules(self.rules_file)
        now = self.clock.now()
        data = self.load()
        actions = []
        for ticket in sorted(self.open_tickets(data), key=lambda t: (t["priority"], t["created"])):
            old = {"priority": ticket["priority"], "deadline": ticket["deadline"], "status": ticket["status"]}
            self.update_priority(ticket, data)
            self.set_deadline(ticket)
            if ticket["deadline"] != old["deadline"]:
                actions.append({"ticket": ticket["id"], "event": "deadline_changed",
                                "from": old["deadline"], "to": ticket["deadline"], "priority": ticket["priority"]})

            if ticket["status"] == "assigned":
                agent = next((a for a in self.rules["agents"] if a["name"] == ticket["assigned_to"]), None)
                if agent is None or not self.agent_is_available(agent, data):
                    self.note(ticket, "agent_unavailable", f"{ticket['assigned_to']} is no longer available")
                    ticket["status"] = "new"
                    ticket["assigned_to"] = None
            if ticket["status"] in ["new", "queued"]:
                self.route(ticket, data)
                if ticket["status"] == "assigned":
                    actions.append({"ticket": ticket["id"], "event": "assigned", "to": ticket["assigned_to"]})

            deadline = from_text(ticket["deadline"])
            used = working_hours_between(from_text(ticket["created"]), now, self.rules) / ticket["sla_hours"]
            if now >= deadline and not ticket["breached"]:
                ticket["breached"] = True
                ticket["warned"] = True
                ticket["escalated_to"] = self.rules["teams"][ticket["team"]]["lead"]
                self.note(ticket, "sla_breached", f"deadline {ticket['deadline']} missed; escalated to "
                                                  f"{ticket['escalated_to']}")
                self.monitor.raise_alert("sla_breach", "critical",
                                         f"{ticket['id']} ({ticket['priority']}) missed its deadline; "
                                         f"escalated to {ticket['escalated_to']}")
                actions.append({"ticket": ticket["id"], "event": "escalated", "to": ticket["escalated_to"]})
            elif used >= self.rules["sla"]["warning_at"] and not ticket["warned"]:
                ticket["warned"] = True
                self.note(ticket, "sla_warning", f"{used:.0%} of the SLA time used; deadline {ticket['deadline']}")
                self.monitor.raise_alert("sla_warning", "warning",
                                         f"{ticket['id']} ({ticket['priority']}) has used {used:.0%} of its "
                                         f"SLA time; deadline {nice_time(deadline)}")
                actions.append({"ticket": ticket["id"], "event": "warning", "used": round(used, 2)})
        self.save(data)
        return actions

    # ----- staff actions ------------------------------------------------------

    def set_agent_available(self, name, available):
        self.rules = load_rules(self.rules_file)
        if name not in [agent["name"] for agent in self.rules["agents"]]:
            raise SettingsError(f"there is no agent called '{name}' in {self.rules_file}")
        data = self.load()
        if available and name in data["agents_away"]:
            data["agents_away"].remove(name)
        if not available and name not in data["agents_away"]:
            data["agents_away"].append(name)
        self.save(data)
        return self.check()            # move or assign tickets straight away

    def resolve(self, ticket_id, user="agent"):
        data = self.load()
        ticket = data["tickets"].get(ticket_id)
        if ticket is None:
            raise SettingsError(f"there is no ticket {ticket_id}")
        ticket["status"] = "resolved"
        ticket["resolved"] = to_text(self.clock.now())
        self.note(ticket, "resolved", f"by {user}")
        self.save(data)
        return {"ticket": ticket_id, "status": "resolved"}

    def list_tickets(self, include_resolved=False):
        data = self.load()
        rows = []
        for ticket in data["tickets"].values():
            if ticket["status"] == "resolved" and not include_resolved:
                continue
            rows.append({"id": ticket["id"], "status": ticket["status"], "priority": ticket["priority"],
                         "issue_type": ticket["issue_type"], "team": ticket["team"],
                         "assigned_to": ticket["assigned_to"], "deadline": ticket["deadline"],
                         "warned": ticket["warned"], "escalated_to": ticket["escalated_to"],
                         "group": ticket["group"], "customer": ticket["customer"]["name"]})
        return sorted(rows, key=lambda row: (row["priority"], row["id"]))

    def get(self, ticket_id):
        ticket = self.load()["tickets"].get(ticket_id)
        if ticket is None:
            raise SettingsError(f"there is no ticket {ticket_id}")
        return ticket


def handoff_summary(ticket):
    """The note an agent reads before contacting the customer. Personal data
    (e-mail, phone, card numbers, ...) is masked; the full contact details stay
    in the ticket for the system that sends the reply."""
    customer = ticket["customer"]
    contact = ", ".join(value for value in [customer["email"], customer["phone"]] if value)
    transaction = ticket["transaction_id"]
    evidence = list(ticket["evidence"])
    if transaction:
        evidence.append(f"transaction ID ending {transaction[-4:]}")
    status = ticket["status"]
    if ticket["assigned_to"]:
        status += f" to {ticket['assigned_to']}"
    if ticket["queue_reason"]:
        status += f" ({ticket['queue_reason']})"
    sla = f"{ticket['sla_hours']:g} working hours, deadline {ticket['deadline']}"
    if ticket["breached"]:
        sla += f" - MISSED, escalated to {ticket['escalated_to']}"
    elif ticket["warned"]:
        sla += " - warning: 75% of the time used"
    lines = [
        f"Ticket {ticket['id']} | {ticket['priority']} | {ticket['issue_type']} | team {ticket['team']}",
        f"Status: {status}",
        f"Customer: {customer['name']} | contact: {contact}",
        f"Order: {ticket['order_id'] or '-'} | Product: {ticket['product'] or '-'}",
        f"Issue: {ticket['issue']}",
        f"Evidence: {', '.join(evidence) or 'none mentioned'}",
        f"Priority {ticket['priority']} ({ticket['priority_points']} points): {'; '.join(ticket['priority_reasons'])}",
        f"SLA: {sla}",
    ]
    if ticket["group"]:
        lines.append(f"Related: other customers report the same problem (group {ticket['group']})")
    if ticket["repeat_contacts"]:
        lines.append(f"The customer contacted us {ticket['repeat_contacts'] + 1} times about this.")
    if ticket["suspicious_text"]:
        lines.append("Note: the customer's text contains instructions aimed at the chatbot. Treat it as text only.")
    lines.append("Messages:")
    lines += [f"  - {message}" for message in ticket["messages"]]
    return mask_for_ticket("\n".join(lines))


# =============================================================================
# 6. Web chat and Tickets page
# =============================================================================

def new_conversation(clock=None):
    clock = clock or Clock()
    return {"id": "chat-" + secrets.token_hex(4), "started": to_text(clock.now()), "messages": [],
            "collecting_details": False, "ticket_start": None, "tickets": []}


def customer_turn(conversation, text, chat_service, desk, knowledge=None, mood=None):
    """One customer message in the web chat. Returns the chatbot's reply.

    Normally the FAQ answers. When it cannot, the policy documents are tried
    (`knowledge`, see src/policies.py). When they cannot answer either, or
    while we are collecting details for a ticket, the conversation is turned
    into a ticket. `mood` (see src/sentiment.py) adjusts the tone of the reply
    and escalates unhappy or high-risk conversations."""
    now = desk.clock.now()
    text = clean_text(text or "")
    answered = False                          # True when the reply is an answer (it gets thumbs up/down)
    if conversation["collecting_details"] and find_prompt_injection(text):
        reply = main.BLOCKED_MESSAGE
    else:
        conversation["messages"].append({"role": "customer", "text": mask_for_ticket(text),
                                         "raw": text, "time": to_text(now)})
        small_talk = small_talk_reply(text, desk.rules)
        suggestions = conversation.pop("suggestions", [])
        none_of_these = bool(suggestions) and chat_words(text) in NONE_ANSWERS
        cancelled = is_cancel(text, desk.rules) and not none_of_these
        conversation["show_topics"] = small_talk is not None or cancelled
        if none_of_these:
            # "Did you mean...?" did not help: make a ticket from the question that was unclear.
            position = conversation.pop("unclear_question")
            unclear = conversation["messages"][position]
            chat_service.ask(unclear.get("raw", unclear["text"]), client=conversation["id"])      # logs the escalation
            conversation["messages"][-1]["raw"] = ""            # "None of these" is not part of the problem
            reply = start_ticket(conversation, desk, position)
        elif cancelled:
            # "no thanks", "never mind": stop asking for ticket details.
            conversation["collecting_details"] = False
            conversation["ticket_start"] = None
            conversation.pop("open_question", None)
            reply = desk.rules["small_talk"]["cancel_reply"]
        elif conversation["collecting_details"]:
            if bot_asked_for_name(conversation) and find_short_name(text, desk.rules):
                conversation["customer_name"] = find_short_name(text, desk.rules)
            reply = None
            if is_new_question(text, desk.rules):
                # The customer asked something new instead of giving their details:
                # answer it if we can, and stop waiting for the ticket details.
                reply = answer_from_faq_or_documents(conversation, text, chat_service, knowledge)
                if reply is not None:
                    answered = True
                    conversation["collecting_details"] = False
                    conversation["ticket_start"] = None
                    reply += " " + EARLIER_PROBLEM_NOTE
            if reply is None:
                reply = finish_ticket(conversation, desk)
        elif knowledge is not None and conversation.get("open_question"):
            # The customer answers our question, e.g. "course or internship?",
            # or asks something new (a longer question that we can answer).
            reply = None
            if is_new_question(text, desk.rules) and len(text.split()) >= 4:
                earlier_question = conversation.pop("open_question")
                reply = answer_from_faq_or_documents(conversation, text, chat_service, knowledge)
                if reply is None:
                    conversation["open_question"] = earlier_question
            if reply is None:
                reply = ask_documents(conversation, text, knowledge)
            answered = reply is not None
            if reply is None:
                reply = start_ticket(conversation, desk)
        elif small_talk is not None:
            reply = small_talk                                 # "hi", "thanks", "bye": no ticket
        else:
            reply = answer_from_faq_or_documents(conversation, text, chat_service, knowledge, suggest=desk.rules)
            answered = reply is not None
            if reply is None:
                reply = start_ticket(conversation, desk)       # nobody could answer: start a ticket
        if conversation.get("open_question") or conversation.get("suggestions") or reply == main.BLOCKED_MESSAGE:
            answered = False                                   # we asked something back, or refused
        if mood is not None and not cancelled:
            reply = mood.respond(conversation["id"], text, reply)
    conversation["messages"].append({"role": "bot", "text": reply, "time": to_text(now), "can_rate": answered})
    return reply


EARLIER_PROBLEM_NOTE = ("(If you still need help with your earlier problem, press \"My problem is not solved\" "
                        "in the sidebar.)")
QUESTION_WORDS = ["what", "how", "why", "when", "where", "which", "who", "can", "could", "do", "does", "is",
                  "are", "will", "would", "should", "may"]


SUGGESTION_MESSAGE = "I'm not sure I understood. Did you mean one of these?"
NONE_OF_THESE = "None of these"
NONE_ANSWERS = [["none", "of", "these"], ["none"], ["no"], ["nope"], ["neither"]]


def without_repeated_letters(word):
    """'hiii' -> 'hi', 'thanksss' -> 'thanks' (people stretch words in chat)."""
    return re.sub(r"(.)\1+", r"\1", word)


def chat_words(text):
    """"What's up??" -> ["whats", "up"]: small letters, no signs, no stretched letters."""
    text = text.lower().replace("'", "").replace("\u2019", "")
    words = []
    for word in re.findall(r"[a-z]+", text):
        words.append(without_repeated_letters(word))
    return words


def is_cancel(text, rules):
    """True when the whole message says no ("no thanks", "never mind", "cancel")."""
    for phrase in rules.get("small_talk", {}).get("cancel_phrases", []):
        if chat_words(text) == chat_words(phrase):
            return True
    return False


def small_talk_reply(text, rules):
    """A friendly reply when the whole message is everyday talk: a greeting,
    thanks or goodbye ("Hii", "thank you so much", "bye") or one of the phrases
    in the settings ("how are you?", "help"). None for anything else."""
    talk = rules.get("small_talk")
    if not talk:
        return None
    lists = {}
    for kind in ["goodbye", "thanks", "greeting", "filler"]:
        lists[kind] = []
        for word in talk[kind + "_words"]:
            lists[kind].append(without_repeated_letters(word))

    words = chat_words(text)
    without_greeting = list(words)
    while without_greeting and without_greeting[0] in lists["greeting"]:
        without_greeting.pop(0)               # "hi how are you" -> "how are you"
    for phrase in talk.get("phrases", []):
        for say in phrase["say"]:
            if without_greeting == chat_words(say):
                return phrase["reply"]

    kinds_found = []
    for word in words:
        kind_of_word = None
        for kind in ["goodbye", "thanks", "greeting", "filler"]:
            if word in lists[kind]:
                kind_of_word = kind
                break
        if kind_of_word is None:
            return None                       # a real word ("refund", "course"...): not small talk
        kinds_found.append(kind_of_word)

    for kind in ["goodbye", "thanks", "greeting"]:
        if kind in kinds_found:
            return talk[kind + "_reply"]
    return None                               # only filler words, or no words at all


# Words around a name ("this is Meena", "Meena, order id ORD-48213").
NAME_LABELS = ["i", "am", "im", "it", "its", "is", "this", "my", "name", "myself", "and", "here", "email", "mail",
               "e", "phone", "mobile", "number", "order", "id", "contact"]
MORE_NOT_NAMES = ["yes", "yeah", "yep", "sure", "student", "customer", "learner", "user", "new", "course", "help",
                  "confused", "tired", "sad", "problem", "issue", "question", "ticket", "support", "hurry", "quick"]


def bot_asked_for_name(conversation):
    """Did our last message ask for the customer's name?"""
    for message in reversed(conversation["messages"]):
        if message["role"] == "bot":
            return DETAIL_QUESTIONS["customer_name"] in message["text"]
    return False


def find_short_name(text, rules):
    """The name when the customer answers only "Meena", "rahul sharma" or
    "Meena, meena@example.com". None when the message says anything else."""
    rest = re.sub(EMAIL_PATTERN, " ", text)
    for pattern in PHONE_PATTERNS + [ORDER_PATTERNS[0]]:
        rest = re.sub(pattern, " ", rest, flags=re.IGNORECASE)
    if re.search(r"\d", rest) or "?" in rest:
        return None

    names = []
    for word in re.findall(r"[^\W\d_]+", rest):
        if word.lower() not in NAME_LABELS:
            names.append(word)
    if not names or len(names) > 3:
        return None

    # Words that are certainly not a name: common English words and our own topics.
    not_names = set(ENGLISH_STOP_WORDS) | set(MORE_NOT_NAMES) | set(QUESTION_WORDS)
    phrases = NOT_NAMES + EVIDENCE_WORDS + STRONG_UPSET_WORDS + MILD_UPSET_WORDS
    for issue in rules["issue_types"].values():
        phrases = phrases + issue["keywords"]
    for product_words in rules["products"].values():
        phrases = phrases + product_words
    for kind in ["greeting_words", "thanks_words", "goodbye_words", "filler_words"]:
        phrases = phrases + rules.get("small_talk", {}).get(kind, [])
    for phrase in phrases:
        not_names.update(phrase.lower().split())
    for name in names:
        if name.lower() in not_names:
            return None
    return " ".join(names).title()


def is_new_question(text, rules):
    """True when the customer asks something new ("Can I pay by UPI?") instead of
    giving the details we asked for (name, e-mail, phone, order ID)."""
    if re.search(EMAIL_PATTERN, text) or find_customer_name(text, rules) or find_order_id(text):
        return False
    for pattern in PHONE_PATTERNS:
        if re.search(pattern, text):
            return False
    words = re.findall(r"[a-z]+", text.lower())
    if text.endswith("?"):
        return True
    return len(words) >= 3 and words[0] in QUESTION_WORDS


def suggest_questions(conversation, text, chat_service, rules):
    """"Did you mean one of these?" when some FAQ questions are close. None when
    nothing is close, or when the customer reports a problem (that needs a ticket)."""
    upset_points, _ = find_upset_words(text)
    plain_question = is_new_question(text, rules) and not text.lower().startswith("why")
    if find_order_id(text) or upset_points or (detect_issue_type(text, rules) != "general" and not plain_question):
        return None
    found = chat_service.suggestions(text)
    if not found:
        return None
    conversation["suggestions"] = found                                  # the chat page shows them as buttons
    conversation["unclear_question"] = len(conversation["messages"]) - 1
    return SUGGESTION_MESSAGE


def answer_from_faq_or_documents(conversation, text, chat_service, knowledge, suggest=None):
    """The FAQ's answer, or the policy documents' answer. None when neither can
    answer. With `suggest` (the ticket rules) it may also ask "Did you mean...?"."""
    def try_other_sources(question):
        # Called by the chat service when the FAQ cannot answer.
        reply = None
        if knowledge is not None:
            reply = ask_documents(conversation, question, knowledge)
        if reply is None and suggest:
            reply = suggest_questions(conversation, question, chat_service, suggest)
        return reply

    answer = chat_service.ask(text, client=conversation["id"], fallback=try_other_sources)
    if answer["escalated"] and not answer["blocked"] and answer["reason"] != "empty":
        return None
    return answer["answer"]


def ask_documents(conversation, text, knowledge):
    """Try the policy documents. Returns the reply, or None when they have no answer."""
    question = (conversation.pop("open_question", "") + " " + text).strip()
    found = knowledge.ask(question)
    if found["status"] == "clarify":
        conversation["open_question"] = question          # the next message completes the question
    if found["status"] in ["answered", "clarify"]:
        return found["reply"]
    return None


def start_ticket(conversation, desk, position=None):
    """Start a ticket from message number `position` (default: the last message)."""
    conversation["collecting_details"] = True
    conversation["ticket_start"] = len(conversation["messages"]) - 1 if position is None else position
    return finish_ticket(conversation, desk)


def ask_for_ticket(conversation, desk):
    """The customer pressed "my problem is not solved": make a ticket from their last message on."""
    conversation.pop("suggestions", None)
    customer_messages = [i for i, m in enumerate(conversation["messages"]) if m["role"] == "customer"]
    conversation["collecting_details"] = True
    conversation["ticket_start"] = customer_messages[-1] if customer_messages else len(conversation["messages"])
    reply = finish_ticket(conversation, desk)
    conversation["messages"].append({"role": "bot", "text": reply, "time": to_text(desk.clock.now())})
    return reply


def finish_ticket(conversation, desk):
    # The desk reads the raw text (it needs the e-mail to contact the customer);
    # everything it stores or shows is masked.
    raw = {"id": conversation["id"], "ticket_start": conversation["ticket_start"],
           "customer_name": conversation.get("customer_name"),
           "messages": [{"role": m["role"], "text": m.get("raw", m["text"]), "time": m["time"]}
                        for m in conversation["messages"]]}
    result = desk.tickets_from_conversation(raw)
    if result["status"] == "done":
        conversation["collecting_details"] = False
        conversation["ticket_start"] = None
        conversation["tickets"] += [item["ticket_id"] for item in result["results"]]
        for message in conversation["messages"]:
            message.pop("raw", None)            # not needed any more
    return result["reply"]


def show_tickets_page(st):
    st.title("Support tickets")
    token = st.text_input("Access token", type="password", key="tickets_token",
                          help="Create one with: python src/main.py add-user --name agent1 --role viewer")
    if not token:
        return
    settings = load_settings()
    desk = TicketDesk(settings)
    access = AccessControl(settings, desk.clock, desk.monitor)
    try:
        access.check(token, "view", "web-tickets")
    except AccessDenied as error:
        st.error(f"Access denied: {error}")
        return
    show_all = st.checkbox("Show resolved tickets too")
    rows = desk.list_tickets(include_resolved=show_all)
    columns = st.columns(4)
    columns[0].metric("Open tickets", sum(1 for row in rows if row["status"] != "resolved"))
    columns[1].metric("Waiting in queue", sum(1 for row in rows if row["status"] == "queued"))
    columns[2].metric("SLA warnings", sum(1 for row in rows if row["warned"] and not row["escalated_to"]))
    columns[3].metric("Escalated", sum(1 for row in rows if row["escalated_to"]))
    if not rows:
        st.info("No tickets yet.")
        return
    st.dataframe(rows)
    chosen = st.selectbox("Handoff summary for", [row["id"] for row in rows])
    st.text(handoff_summary(desk.get(chosen)))


# =============================================================================
# 7. Command line:  python src/tickets.py <command>
# =============================================================================

COMMAND_PERMISSIONS = {"list": "view", "show": "view", "check": "update", "watch": "update",
                       "resolve": "update", "agent": "update"}


def build_parser():
    parser = argparse.ArgumentParser(prog="python src/tickets.py", description="Support tickets for the chatbot.")
    parser.add_argument("--config", help="main settings file (default: config/pipeline.toml)")
    parser.add_argument("--rules", help="ticket settings file (default: config/tickets.toml)")
    parser.add_argument("--token", help="your access token (default: the KB_TOKEN environment variable)")
    parser.add_argument("--now", help="pretend it is this time, e.g. 2026-12-05T18:30")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("create", help="a customer reports a problem (no token needed)")
    command.add_argument("--message", action="append", required=True,
                         help="a customer message; repeat --message for a conversation")
    command = commands.add_parser("list", help="open tickets (viewer)")
    command.add_argument("--all", action="store_true", help="include resolved tickets")
    command = commands.add_parser("show", help="handoff summary of a ticket (viewer)")
    command.add_argument("ticket")
    commands.add_parser("check", help="SLA warnings, breaches, waiting tickets (operator)")
    command = commands.add_parser("watch", help="run check again and again (operator)")
    command.add_argument("--steps", type=int, help="stop after this many checks (default: run forever)")
    command.add_argument("--every-minutes", type=float, default=5)
    command = commands.add_parser("resolve", help="close a ticket (operator)")
    command.add_argument("ticket")
    command = commands.add_parser("agent", help="mark an agent away or back (operator)")
    command.add_argument("name")
    state = command.add_mutually_exclusive_group(required=True)
    state.add_argument("--away", action="store_true")
    state.add_argument("--back", action="store_true")
    return parser


def cli(arguments=None):
    """Run one command and return the exit code."""
    args = build_parser().parse_args(arguments)
    token = args.token or os.environ.get("KB_TOKEN")
    try:
        settings = load_settings(args.config)
        clock = Clock(datetime.fromisoformat(args.now).replace(tzinfo=None)) if args.now else Clock()
        desk = TicketDesk(settings, args.rules, clock)

        if args.command == "create":
            conversation = new_conversation(clock)
            for text in args.message:
                conversation["messages"].append({"role": "customer", "text": text, "time": to_text(clock.now())})
            conversation["ticket_start"] = 0
            result = desk.tickets_from_conversation(conversation)
            show(result)
            return main.EXIT_OK

        access = AccessControl(settings, clock, desk.monitor)
        user = access.check(token, COMMAND_PERMISSIONS[args.command], "cli")
        if args.command == "list":
            show(desk.list_tickets(include_resolved=args.all))
        elif args.command == "show":
            print(handoff_summary(desk.get(args.ticket)))
        elif args.command == "check":
            show(desk.check())
        elif args.command == "watch":
            step = 0
            while args.steps is None or step < args.steps:
                for action in desk.check():
                    action["time"] = to_text(clock.now())
                    show(action)
                step += 1
                if args.now:
                    clock.advance(minutes=args.every_minutes)      # simulated time: no waiting
                else:
                    time.sleep(args.every_minutes * 60)
        elif args.command == "resolve":
            show(desk.resolve(args.ticket, user))
        elif args.command == "agent":
            show(desk.set_agent_available(args.name, available=args.back))
        return main.EXIT_OK
    except AccessDenied as error:
        print(f"Access denied: {error}", file=sys.stderr)
        return main.EXIT_DENIED
    except (SettingsError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return main.EXIT_ERROR
    except KeyboardInterrupt:
        return main.EXIT_OK


if __name__ == "__main__":
    raise SystemExit(cli())
