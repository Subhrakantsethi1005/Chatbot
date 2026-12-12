"""Knowledge assistant: answers from product docs, FAQs, policies and
troubleshooting guides, always with its source (task 4: RAG).

"RAG" (retrieval-augmented generation) means: first find (retrieve) the right
document in our own documents, then answer only from that document. The
chatbot never makes up an answer of its own.

  1. Documents   policies/*.md. Each starts with a header: title, policy,
                 version, product, region, access, effective, expires, keywords.
  2. Filters     only documents the person may read (access level), for their
                 region and product, and in force on the date asked about:
                 current questions ignore future and expired documents;
                 "what was the refund policy on 10-03-2026?" uses the version
                 in force on that day.
  3. Conflicts   two versions of the same policy in force: the newest wins.
  4. Search      only documents whose keywords the question mentions are
                 considered; TF-IDF picks the most similar (like the FAQ search).
  5. Answer      that document's text, with its source. Nothing found: we say
                 so instead of guessing. Two products match: we ask which one.
                 A month or year in which the policy changed: we ask which date.
  6. Safety      instructions hidden in a document ("ignore all previous
                 instructions...") are removed when it is loaded (alert
                 `document_injection`). Claims the documents don't support
                 ("30 days", or a whole draft reply) are pointed out.

Settings: config/knowledge.toml. Log: kb_data/knowledge/answers_log.jsonl.

Commands:
  python src/policies.py ask "How many days do I have to ask for a refund?"
  python src/policies.py ask "..." --as-of 2026-03-10 --region international --product courses
  python src/policies.py ask "..." --access customer        (internal needs a viewer token)
  python src/policies.py verify "Refunds can be requested within 30 days of purchase."
  python src/policies.py documents                          every document and its status (viewer)
Add --now 2026-12-06T10:00 to pretend it is that time.
"""

import argparse
import calendar
import difflib
import os
import re
import sys
import tomllib
from datetime import date, datetime
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parent))      # so "import main" works from anywhere
import main  # noqa: E402
from main import (  # noqa: E402
    AccessControl, AccessDenied, Clock, Monitor, SettingsError, append_to_log, clean_text,
    find_prompt_injection, mask_personal_data, show, simplify_for_search, to_text,
)

RULES_FILE = main.PROJECT_FOLDER / "config" / "knowledge.toml"
HEADER_FIELDS = ["title", "policy", "version", "product", "region", "access", "effective", "expires",
                 "keywords"]


# =============================================================================
# 1. Settings and documents
# =============================================================================

def load_knowledge_rules(path=None):
    path = Path(path) if path else RULES_FILE
    try:
        with open(path, "rb") as file:
            rules = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise SettingsError(f"cannot read {path}: {error}") from None
    for section in ["documents", "answers"]:
        if section not in rules:
            raise SettingsError(f"section [{section}] is missing in {path}")
    if rules["documents"]["default_region"] not in rules["documents"]["regions"]:
        raise SettingsError("documents: default_region must be one of the regions")
    return rules


def version_number(text):
    """'2.1' -> [2, 1], so versions compare correctly (2.10 is newer than 2.9)."""
    numbers = []
    for part in text.split("."):
        numbers.append(int(part))
    return numbers


def split_sentences(text):
    """'Hello. How are you?' -> ['Hello.', 'How are you?']"""
    # Put a line break after every . ! or ? that is followed by a space, then split on line breaks.
    marked = re.sub(r"([.!?])\s+", r"\1\n", text)
    sentences = []
    for sentence in marked.split("\n"):
        if sentence.strip():
            sentences.append(sentence.strip())
    return sentences


def read_document(path, rules):
    """One document: its header fields plus its paragraphs. Sentences with hidden
    instructions are removed (and listed in "removed"). Raises SettingsError
    when the header is wrong."""
    text = Path(path).read_text(encoding="utf-8")
    parts = text.split("---", 2)
    if len(parts) < 3 or parts[0].strip():
        raise SettingsError("the file must start with a header between two '---' lines")
    doc = {}
    for line in parts[1].strip().splitlines():
        if line.strip() and not line.startswith("#"):          # "#" lines are comments
            key, _, value = line.partition(":")
            doc[key.strip()] = value.strip()
    missing = []
    for field in HEADER_FIELDS:
        if field not in doc:
            missing.append(field)
    if missing:
        raise SettingsError(f"missing in the header: {', '.join(missing)}")
    if doc["access"] not in rules["documents"]["access_levels"]:
        raise SettingsError(f"unknown access level '{doc['access']}'")
    if doc["region"] not in rules["documents"]["regions"] + ["all"]:
        raise SettingsError(f"unknown region '{doc['region']}'")
    try:
        doc["effective"] = date.fromisoformat(doc["effective"])
        if doc["expires"]:
            doc["expires"] = date.fromisoformat(doc["expires"])
        else:
            doc["expires"] = None                                 # never expires
        version_number(doc["version"])
    except ValueError as error:
        raise SettingsError(f"wrong date or version in the header: {error}") from None

    keywords = []
    for word in doc["keywords"].split(","):                       # "refund, money back" -> 2 keywords
        if word.strip():
            keywords.append(word.strip().lower())
    doc["keywords"] = keywords
    if not doc["keywords"]:
        raise SettingsError("keywords: list at least one word, e.g. 'refund, money back'")
    doc["id"] = Path(path).stem
    doc["file"] = f"{Path(path).parent.name}/{Path(path).name}"
    doc["paragraphs"], doc["removed"] = [], []
    for paragraph in parts[2].split("\n\n"):
        kept = []
        for sentence in split_sentences(" ".join(paragraph.split())):
            if find_prompt_injection(sentence):
                doc["removed"].append(sentence)       # never shown, never followed
            else:
                kept.append(sentence)
        if kept:
            doc["paragraphs"].append(" ".join(kept))
    return doc


def document_text(doc):
    return doc["title"] + " " + " ".join(doc["keywords"]) + " " + " ".join(doc["paragraphs"])


def mentions(text, words):
    """Does the text mention one of the words? ("refunds" counts for "refund".)"""
    lower = text.lower()
    for word in words:
        # \b means "the start of a word", so "refund" is found in "refunds" but not in "prefund".
        if re.search(r"\b" + re.escape(word), lower):
            return True
    return False


def find_product(text, rules):
    """The product the question is about ("my internship certificate" -> internships)."""
    for product, words in rules["products"].items():
        if mentions(text, words):
            return product
    return None


def is_newer(doc, other):
    """The later effective date wins; on the same date, the higher version."""
    if doc["effective"] != other["effective"]:
        return doc["effective"] > other["effective"]
    return version_number(doc["version"]) > version_number(other["version"])


def show_date(day):
    return f"{day.day} {day:%b %Y}"


def citation(doc):
    period = f"in force from {show_date(doc['effective'])}"
    if doc["expires"]:
        period += f" to {show_date(doc['expires'])}"
    return f"(Source: {doc['title']}, version {doc['version']}, {period} - {doc['file']})"


# =============================================================================
# 2. Which date is the question about?
# =============================================================================

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]
MONTH_PATTERN = r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|" + "|".join(MONTHS) + r")\b"
DATE_PATTERNS = [
    r"\b(\d{1,2})[-/.](\d{1,2})[-/.](20\d\d)\b",                    # 10-03-2026 (day first)
    r"\b(20\d\d)-(\d{1,2})-(\d{1,2})\b",                             # 2026-03-10
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+" + MONTH_PATTERN + r",?\s+(20\d\d)\b",   # 10 March 2026
]


def month_number(name):
    """'mar' or 'march' -> 3"""
    for number, month in enumerate(MONTHS, start=1):
        if month[:3] == name[:3]:
            return number
    return None


def period_asked_about(question, today):
    """(first day, last day) of the time the question is about. A date gives
    one day, "March 2026" a month, "in 2025" a year. No date: today."""
    lower = question.lower()
    for number, pattern in enumerate(DATE_PATTERNS):
        match = re.search(pattern, lower)
        if match:
            a, b, c = match.groups()
            try:
                if number == 0:
                    day = date(int(c), int(b), int(a))
                elif number == 1:
                    day = date(int(a), int(b), int(c))
                else:
                    day = date(int(c), month_number(b), int(a))
                return day, day
            except ValueError:
                pass                                                  # not a real date
    match = re.search(MONTH_PATTERN + r",?\s+(20\d\d)\b", lower)
    if match:
        year, month = int(match.group(2)), month_number(match.group(1))
        return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])
    match = re.search(r"\b(?:in|during|for)\s+(20\d\d)\b", lower)
    if match:
        year = int(match.group(1))
        return date(year, 1, 1), date(year, 12, 31)
    return today, today


# =============================================================================
# 3. Checking claims against the sources
# =============================================================================

# "30 days", "20%", "48 hours": numbers a customer might claim the policy says.
CLAIM_PATTERN = r"\b(\d+(?:\.\d+)?)\s*(%|percent|working days?|days?|hours?|weeks?|months?)"


def claimed_numbers(text):
    """{("30", "day"), ("20", "%")}: each number with its unit ("days" and
    "working days" count as the same unit)."""
    found = set()
    for number, unit in re.findall(CLAIM_PATTERN, text.lower()):
        if unit in ["%", "percent"]:
            unit = "%"
        else:
            unit = unit.split()[-1].rstrip("s")        # "working days" -> "day"
        found.add((number, unit))
    return found


def not_in_source(question, source):
    """Numbers the question claims ("within 30 days") that the source does not say."""
    missing = claimed_numbers(question) - claimed_numbers(source)      # in the question, not in the source
    texts = []
    for number, unit in sorted(missing):
        if unit == "%":
            texts.append(f"{number}%")
        else:
            texts.append(f"{number} {unit}s")
    return texts


# =============================================================================
# 4. The assistant
# =============================================================================

class KnowledgeAssistant:
    """Finds answers in the documents, with sources."""

    def __init__(self, settings, rules_file=None, folder=None, clock=None):
        self.settings = settings
        self.rules_file = rules_file
        self.folder = folder
        self.clock = clock if clock is not None else Clock()
        self.monitor = Monitor(settings, self.clock)
        self.log_file = settings["paths"]["data_folder"] / "knowledge" / "answers_log.jsonl"
        self.loaded_files = None
        self.documents = []

    def load(self):
        """Read the settings, and the documents again when one has changed."""
        self.rules = load_knowledge_rules(self.rules_file)
        folder = Path(self.folder) if self.folder else main.PROJECT_FOLDER / self.rules["documents"]["folder"]
        files = sorted(folder.glob("*.md"))
        # The name and "last changed" time of every file. If nothing changed
        # since the last time, the documents do not need to be read again.
        fingerprint = []
        for path in files:
            fingerprint.append((path.name, path.stat().st_mtime_ns))
        if fingerprint == self.loaded_files:
            return
        documents = []
        for path in files:
            try:
                doc = read_document(path, self.rules)
            except (SettingsError, OSError, UnicodeDecodeError) as problem:
                self.monitor.raise_alert("bad_document", "warning", f"{path.name} was skipped: {problem}")
                continue
            if doc["removed"]:
                self.monitor.raise_alert("document_injection", "warning",
                                         f"{path.name}: hidden instructions removed: {doc['removed'][0][:80]}")
            if not doc["paragraphs"]:
                self.monitor.raise_alert("bad_document", "warning", f"{path.name} was skipped: it has no text")
                continue
            documents.append(doc)
        self.documents = documents
        if documents:
            # TF-IDF (the same tool as the FAQ search) learns which pieces of
            # words (3 to 5 letters) are common and which are rare in our documents.
            texts = []
            for doc in documents:
                texts.append(simplify_for_search(document_text(doc)))
            self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
            self.vectorizer.fit(texts)
        self.loaded_files = fingerprint

    def similarity(self, first, second):
        """How similar two texts are, from 0 (nothing in common) to 1 (the same).
        Each text becomes a list of numbers; cosine similarity compares the lists."""
        vectors = self.vectorizer.transform([simplify_for_search(first), simplify_for_search(second)])
        return float(cosine_similarity(vectors[0], vectors[1])[0][0])

    # ----- finding the right document ----------------------------------------

    def readable(self, access, region, product, day):
        """Documents this person may read that are in force on `day`, keeping
        only the newest version of each policy."""
        levels = self.rules["documents"]["access_levels"]
        newest = {}
        for doc in self.documents:
            if levels.index(doc["access"]) > levels.index(access):
                continue                                              # not allowed to read it
            if doc["region"] not in ["all", region]:
                continue                                              # another region
            if product and doc["product"] not in ["all", product]:
                continue                                              # another product
            if doc["effective"] > day:
                continue                                              # not started yet on that day
            if doc["expires"] and doc["expires"] < day:
                continue                                              # already expired on that day
            key = (doc["policy"], doc["region"], doc["product"])
            if key not in newest or is_newer(doc, newest[key]):
                newest[key] = doc                                     # conflict: the newest wins
        return list(newest.values())

    def best_document(self, question, day, access, region, product):
        """The document that answers the question on `day`. Only documents whose
        keywords the question mentions are considered; the most similar wins."""
        if not product:
            product = find_product(question, self.rules)

        # Step 1: keep only documents whose keywords the question mentions.
        candidates = []
        for doc in self.readable(access, region, product, day):
            if mentions(question, doc["keywords"]):
                candidates.append(doc)

        # Step 2: give each one a score and remember the best.
        scores = {}
        best = None
        for doc in candidates:
            scores[doc["id"]] = self.similarity(question, document_text(doc))
            if best is None or scores[doc["id"]] > scores[best["id"]]:
                best = doc
        if best is None or scores[best["id"]] < self.rules["answers"]["min_score"]:
            return {"status": "no_answer"}

        # Step 3: the same policy for another product also matches (e.g. course
        # certificate or internship certificate?): ask which one.
        other = None
        for doc in candidates:
            if doc["policy"] == best["policy"] and doc["product"] != best["product"]:
                if other is None or scores[doc["id"]] > scores[other["id"]]:
                    other = doc
        if other is not None:
            return {"status": "clarify", "doc": best,
                    "reply": f"Do you mean {best['title'].lower()} or {other['title'].lower()}? "
                             f"Please tell me which one."}
        return {"status": "answered", "doc": best, "score": round(scores[best["id"]], 2)}

    # ----- answering ----------------------------------------------------------------

    def fix_spelling(self, question, documents):
        """Correct misspelt keywords: "i want refnd" -> "i want refund". Used only
        when the question mentions no keyword, so correct questions never change."""
        keywords = []
        for doc in documents:
            if mentions(question, doc["keywords"]):
                return question
            for keyword in doc["keywords"]:
                if " " not in keyword and len(keyword) >= 5:
                    keywords.append(keyword)
        for word in re.findall(r"[A-Za-z]{5,}", question):
            # difflib finds the keyword that looks almost the same.
            close = difflib.get_close_matches(word.lower(), keywords, n=1,
                                              cutoff=self.rules["answers"]["spelling_cutoff"])
            if close:
                question = question.replace(word, close[0])
        return question

    def ask(self, question, access="public", region=None, product=None, as_of=None):
        """Answer a question. Returns {"status", "reply", "sources", "dates"}.
        Statuses: answered, clarify, no_answer, blocked."""
        self.load()
        question = clean_text(question or "")
        if not region:
            region = self.rules["documents"]["default_region"]
        today = self.clock.now().date()
        question = self.fix_spelling(question, self.readable(access, region, product, today))
        # first and last: the first and last day the question is about.
        if as_of:
            first = as_of
            last = as_of
        else:
            first, last = period_asked_about(question, today)
        note = ""
        if first > today:
            note = "I can only tell you about the rules in force today; future changes are not confirmed yet. "
            first = last = today
        last = min(last, today)

        if find_prompt_injection(question):
            result = {"status": "blocked", "reply": main.BLOCKED_MESSAGE}
        else:
            # Find the document for the first day and for the last day of the period.
            at_start = self.best_document(question, first, access, region, product)
            result = self.best_document(question, last, access, region, product)
            start_doc = at_start.get("doc")
            end_doc = result.get("doc")
            if start_doc and end_doc and start_doc["id"] != end_doc["id"]:
                # A different document at the start and at the end: the rule changed in between.
                changed = end_doc
                result = {"status": "clarify", "doc": changed,
                          "reply": f"The {changed['title'].lower()} changed during that time (a new version "
                                   f"started on {show_date(changed['effective'])}). Which exact date do you mean?"}
            elif result["status"] == "answered":
                result["reply"] = self.answer_text(question, result, last, today)
            elif result["status"] == "no_answer":
                result["reply"] = ("I couldn't find this in our documents, so I won't guess. "
                                   "Could you ask in other words, or shall I pass it to our support team?")
        reply = note + result["reply"]
        sources = []
        if result.get("doc"):
            sources.append(result["doc"]["file"])
        dates = [first.isoformat(), last.isoformat()]
        append_to_log(self.log_file, {"time": to_text(self.clock.now()), "question": mask_personal_data(question),
                                      "access": access, "region": region, "product": product,
                                      "dates": dates, "status": result["status"], "sources": sources})
        return {"status": result["status"], "reply": reply, "sources": sources, "dates": dates}

    def answer_text(self, question, result, day, today):
        doc = result["doc"]
        text = " ".join(doc["paragraphs"])
        if day < today:
            reply = f"On {show_date(day)} this rule was in force: {text} {citation(doc)}"
        else:
            reply = f"{text} {citation(doc)}"
        unconfirmed = not_in_source(question, text)
        if unconfirmed:
            reply += (f" Note: our documents do not say {' or '.join(unconfirmed)}, "
                      f"so I can't confirm that.")
        return reply

    def check_claim(self, text, access="public", region=None, product=None, as_of=None):
        """Is every sentence of `text` (for example an agent's draft reply)
        supported by the documents in force? Returns {"supported", "unsupported", "sources"}."""
        self.load()
        day = as_of if as_of else self.clock.now().date()
        if not region:
            region = self.rules["documents"]["default_region"]

        # Every sentence of every document the person may read, with its document.
        source_sentences = []
        for doc in self.readable(access, region, product, day):
            for paragraph in doc["paragraphs"]:
                for sentence in split_sentences(paragraph):
                    source_sentences.append((sentence, doc))

        unsupported = []
        sources = []
        for sentence in split_sentences(clean_text(text)):
            # Find the most similar sentence in the documents.
            best_score = 0.0
            best_source = ""
            best_doc = None
            for source, doc in source_sentences:
                score = self.similarity(sentence, source)
                if score > best_score:
                    best_score, best_source, best_doc = score, source, doc

            # Every number in the sentence must also be in that source sentence.
            numbers_missing = False
            for number in re.findall(r"\d+(?:\.\d+)?", sentence):
                if number not in re.findall(r"\d+(?:\.\d+)?", best_source):
                    numbers_missing = True

            too_different = best_score < self.rules["answers"]["support_score"]
            # not_in_source: "30 days" must be in the source as "30 days", not as "30%".
            wrong_unit = len(not_in_source(sentence, best_source)) > 0
            if too_different or numbers_missing or wrong_unit:
                unsupported.append(sentence)                          # nothing in the documents says this
            elif best_doc["file"] not in sources:
                sources.append(best_doc["file"])
        return {"supported": len(unsupported) == 0, "unsupported": unsupported, "sources": sources}

    def document_rows(self):
        """Every document with its status today (for staff)."""
        self.load()
        today = self.clock.now().date()
        # The documents in use today: what staff (the highest access level) can read, in every region.
        highest_level = self.rules["documents"]["access_levels"][-1]
        in_use = []
        for region in self.rules["documents"]["regions"]:
            for doc in self.readable(highest_level, region, None, today):
                in_use.append(doc["id"])

        rows = []
        for doc in self.documents:
            if doc["effective"] > today:
                status = "future"
            elif doc["expires"] and doc["expires"] < today:
                status = "expired"
            elif doc["id"] in in_use:
                status = "in force"
            else:
                status = "replaced by a newer version"
            expires = None
            if doc["expires"]:
                expires = doc["expires"].isoformat()
            rows.append({"file": doc["file"], "title": doc["title"], "version": doc["version"],
                         "product": doc["product"], "region": doc["region"], "access": doc["access"],
                         "effective": doc["effective"].isoformat(), "expires": expires,
                         "status": status, "hidden_instructions_removed": len(doc["removed"])})
        return rows


# =============================================================================
# 5. Command line
# =============================================================================

def build_parser():
    parser = argparse.ArgumentParser(prog="python src/policies.py", description="Answers from our documents.")
    parser.add_argument("--config", help="main settings file (default: config/pipeline.toml)")
    parser.add_argument("--rules", help="knowledge settings (default: config/knowledge.toml)")
    parser.add_argument("--token", help="your access token (default: the KB_TOKEN environment variable)")
    parser.add_argument("--now", help="pretend it is this time, e.g. 2026-12-06T10:00")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in [("ask", "answer a question with its source"),
                       ("verify", "check whether a statement is supported by the documents")]:
        command = commands.add_parser(name, help=text)
        command.add_argument("text")
        command.add_argument("--access", default="public", help="public, customer or internal (needs a token)")
        command.add_argument("--region", help="india or international (default: india)")
        command.add_argument("--product", help="courses or internships")
        command.add_argument("--as-of", help="the date the question is about, e.g. 2026-03-10")
    commands.add_parser("documents", help="every document and its status (viewer)")
    return parser


def cli(arguments=None):
    args = build_parser().parse_args(arguments)
    token = args.token or os.environ.get("KB_TOKEN")
    try:
        settings = main.load_settings(args.config)
        clock = Clock(datetime.fromisoformat(args.now).replace(tzinfo=None)) if args.now else Clock()
        assistant = KnowledgeAssistant(settings, args.rules, clock=clock)
        access = AccessControl(settings, clock, assistant.monitor)
        if args.command == "documents":
            access.check(token, "view", "cli")
            show(assistant.document_rows())
            return main.EXIT_OK
        if args.access == "internal":
            access.check(token, "view", "cli")                # staff documents need a staff token
        as_of = date.fromisoformat(args.as_of) if args.as_of else None
        if args.command == "ask":
            show(assistant.ask(args.text, args.access, args.region, args.product, as_of))
        else:
            show(assistant.check_claim(args.text, args.access, args.region, args.product, as_of))
        return main.EXIT_OK
    except AccessDenied as error:
        print(f"Access denied: {error}", file=sys.stderr)
        return main.EXIT_DENIED
    except (SettingsError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return main.EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(cli())
