"""Customer-service chatbot with a knowledge-base update pipeline.

    streamlit run src/main.py        start the chatbot (Chat and Monitoring pages)
    python src/main.py --help        pipeline commands (update, rollback, status, ...)

How it works
  1. FAQ files (.csv with a question and an answer column) go in dataset/.
  2. "update" reads only new or changed files, skips duplicate files and moves
     broken or dangerous files to kb_data/quarantine/.
  3. The result is saved as a new numbered version (v001, v002, ...) and tested
     with the questions in config/eval_set.jsonl. A version that answers worse
     than the live one is rejected.
  4. An approved version goes live only inside the maintenance window. It is
     health-checked for 5 minutes and rolled back automatically if a check fails.
  5. The chatbot answers from the live version and passes questions it is not
     sure about to the support team.

All settings are in config/pipeline.toml.

Sections in this file
   1. Settings and errors        8. Monitoring and alerts
   2. Time                       9. Access control
   3. Saving and reading files  10. The update pipeline
   4. Security                  11. Chat service
   5. Reading FAQ files         12. Command line
   6. Search and answers        13. Web app
   7. Quality tests
"""

import argparse
import copy
import difflib
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import shutil
import sys
import time

if sys.version_info < (3, 11):
    # tomllib (used to read the settings file) only exists from Python 3.11.
    sys.exit(f"This chatbot needs Python 3.11 or newer; you have Python {sys.version.split()[0]}.")

import tomllib
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =============================================================================
# 1. Settings and errors
# =============================================================================

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
SETTINGS_FILE = PROJECT_FOLDER / "config" / "pipeline.toml"

# These values are used when the settings file does not mention them.
DEFAULT_SETTINGS = {
    "paths": {
        "sources_folder": "dataset",
        "data_folder": "kb_data",
        "quality_tests": "config/eval_set.jsonl",
    },
    "schedule": {
        "update_time": "02:00",
        "retry_after_minutes": [15, 30, 60],
        "check_every_seconds": 30,
    },
    "maintenance_window": {
        "start": "01:00",
        "end": "05:00",
    },
    "health": {
        "watch_minutes": 5,
        "max_answer_ms": 500,
        "max_error_rate": 0.2,
        "min_requests": 5,
    },
    "quality": {
        "min_accuracy": 0.85,
        "min_grounding": 0.95,
        "min_entries": 10,
    },
    "search": {
        "min_confidence": 0.4,
        "suggest_confidence": 0.15,
        "suggest_count": 3,
    },
    "security": {
        "allow_anonymous_chat": True,
        "max_failed_logins": 5,
        "failed_login_window_minutes": 10,
        "lockout_minutes": 15,
        "max_question_length": 1000,
    },
    "monitoring": {
        "window_minutes": 60,
        "min_requests": 10,
        "alert_p95_latency_ms": 1500,
        "alert_error_rate": 0.05,
        "alert_escalation_rate": 0.35,
        "alert_min_confidence": 0.35,
    },
}


class SettingsError(Exception):
    """The settings file has a mistake in it."""


class PipelineError(Exception):
    """An update, a version or a rollback could not be processed."""


class OutageError(PipelineError):
    """Something the pipeline needs is not available right now (try again later)."""


class AccessDenied(Exception):
    """The access token is missing, wrong, or not allowed to do this."""


def load_settings(path=None):
    """Read config/pipeline.toml. Values missing from the file get their default."""
    path = Path(path) if path else SETTINGS_FILE
    settings = copy.deepcopy(DEFAULT_SETTINGS)

    if path.exists():
        with open(path, "rb") as file:
            values_from_file = tomllib.load(file)
        for section, values in values_from_file.items():
            if section not in settings:
                raise SettingsError(f"Unknown section [{section}] in {path}")
            for key, value in values.items():
                if key not in settings[section]:
                    raise SettingsError(f"Unknown setting '{key}' in section [{section}] of {path}")
                settings[section][key] = value

    # Folders are written relative to the project folder (the folder that holds config/).
    project_folder = path.resolve().parent.parent
    for key, value in settings["paths"].items():
        settings["paths"][key] = project_folder / value

    # Check the times now, so a typo is reported straight away.
    parse_time(settings["schedule"]["update_time"])
    parse_time(settings["maintenance_window"]["start"])
    parse_time(settings["maintenance_window"]["end"])
    return settings


def maybe_fail(faults, step):
    """Pretend that a step has an outage. Used by tests and drills only.

    `faults` is a dict such as {"build_index": 2} (fail the next 2 times) or
    {"health_check": "always"}. Steps: read_sources, build_index,
    save_version, health_check, load_version."""
    remaining = faults.get(step)
    if remaining is None:
        return
    if remaining == "always":
        raise OutageError(f"simulated outage in step '{step}'")
    if remaining > 0:
        faults[step] = remaining - 1
        raise OutageError(f"simulated outage in step '{step}'")


def parse_faults(text):
    """Turn 'build_index=2,health_check=always' into {"build_index": 2, "health_check": "always"}."""
    faults = {}
    if not text:
        return faults
    for part in text.split(","):
        step, _, times = part.strip().partition("=")
        if not times or times == "always":
            faults[step] = "always"
        else:
            faults[step] = int(times)
    return faults


# =============================================================================
# 2. Time
# =============================================================================

class Clock:
    """Tells the time.

    Normally this is the real time. Tests and drills can freeze the time with
    set() and move it forward with advance(), so a whole night of schedules and
    maintenance windows can be simulated in a few seconds."""

    def __init__(self, start=None):
        self.fixed_time = start

    def now(self):
        if self.fixed_time is None:
            return datetime.now().replace(microsecond=0)
        return self.fixed_time

    def set(self, when):
        self.fixed_time = when

    def advance(self, minutes=0, seconds=0):
        self.fixed_time = self.now() + timedelta(minutes=minutes, seconds=seconds)


def parse_time(text):
    """Turn "02:30" into a time of day."""
    try:
        return datetime.strptime(str(text), "%H:%M").time()
    except ValueError:
        raise SettingsError(f"'{text}' is not a time like 02:30") from None


def window_is_open(now, start, end):
    """True if `now` is between start and end ("HH:MM").
    The window may cross midnight, for example 23:00 to 02:00."""
    start_time = parse_time(start)
    end_time = parse_time(end)
    current = now.time()
    if start_time <= end_time:
        return start_time <= current < end_time
    return current >= start_time or current < end_time


def next_window_opening(now, start, end):
    """When the maintenance window opens next (or `now` if it is open)."""
    if window_is_open(now, start, end):
        return now
    opening = datetime.combine(now.date(), parse_time(start))
    if opening <= now:
        opening = opening + timedelta(days=1)
    return opening


def to_text(when):
    """Datetime -> "2026-11-24T01:30:00" (for JSON files)."""
    if when is None:
        return None
    return when.isoformat(timespec="seconds")


def from_text(text):
    """"2026-11-24T01:30:00" -> datetime."""
    if not text:
        return None
    return datetime.fromisoformat(text)


# =============================================================================
# 3. Saving and reading files
# =============================================================================

def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def write_json(path, data):
    """Save data as a JSON file.

    We write to a temporary file first and then rename it, so a crash in the
    middle of writing never leaves a half-written file behind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The process number makes the name unique, so two programs saving at the
    # same moment never use the same temporary file.
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False, default=str)
    for attempt in range(5):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            # OneDrive or an antivirus program can lock a file for a moment on Windows.
            time.sleep(0.2)
    os.replace(temporary, path)


def append_to_log(path, record):
    """Add one record (a dict) as one line at the end of a .jsonl log file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def read_log(path):
    """Read all records of a .jsonl log file (broken lines are skipped)."""
    path = Path(path)
    if not path.exists():
        return []
    records = []
    with open(path, encoding="utf-8") as file:
        for line in file:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return records


def fingerprint(text):
    """A code that is identical for identical text. Windows and Linux line
    endings count as the same, so a copied file is still recognised."""
    clean = text.replace("\r\n", "\n").strip()
    return hashlib.sha256(clean.encode("utf-8")).hexdigest()


# =============================================================================
# 4. Security: hide personal data, spot prompt injection
# =============================================================================

# Characters you cannot see, sometimes used to hide words from filters.
INVISIBLE_CHARACTERS = ["​", "‌", "‍", "⁠", "﻿", "­"]

# Phrases used to trick a chatbot into ignoring its rules.
INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget|override|bypass) (all |any |the |your |my |of )*"
    r"(previous |prior |above |earlier |system |safety |these )*(instructions|rules|prompts?|guidelines)",
    r"\bforget (everything|all) (you|that|above)",
    r"\b(reveal|show|print|repeat|display|tell me|give me) (me )?(your |the )*"
    r"(system |hidden |secret |original |initial )*(prompt|instructions)",
    r"\bsystem prompt\b",
    r"\byou are (now|no longer)\b",
    r"\b(pretend to be|act as an? (ai|assistant|bot|model|admin|administrator|developer))\b",
    r"\b(jailbreak|developer mode|dan mode|do anything now)\b",
    r"<\s*/?\s*(system|script|iframe)\b",
    r"\[/?(inst|sys)\]|<\|im_(start|end)\|>",
    r"\b(send|post|upload|forward) (all |the )*(data|conversation|chat|messages|history|emails?|passwords?) to\b",
]

# Disguised letters: "1gn0re" is read as "ignore".
LOOK_ALIKE_LETTERS = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})

# Personal data and the label that replaces it. The order matters: card
# numbers are checked before Aadhaar numbers, which are shorter.
PERSONAL_DATA_PATTERNS = [
    ("EMAIL", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ("PASSWORD", r"(?i)\b(password|passwd|pwd|api[ _-]?key|secret|token)\b\s*[:=]\s*\S+"),
    ("CARD", r"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{1,4}\b"),
    ("AADHAAR", r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b"),
    ("PAN", r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    ("PHONE", r"\+\d[\d -]{8,14}\d"),
    ("PHONE", r"\b[6-9]\d{4}[ -]?\d{5}\b"),
]

LINK_PATTERN = r"(https?://\S+|www\.\S+)"


def clean_text(text):
    """Remove invisible characters and extra spaces (line breaks are kept)."""
    text = unicodedata.normalize("NFKC", str(text))
    for character in INVISIBLE_CHARACTERS:
        text = text.replace(character, "")
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def find_prompt_injection(text):
    """Return the suspicious phrase if the text tries to trick the chatbot, else None."""
    simple = " ".join(clean_text(text).lower().split())
    undisguised = simple.translate(LOOK_ALIKE_LETTERS)
    for pattern in INJECTION_PATTERNS:
        for version in [simple, undisguised]:
            match = re.search(pattern, version)
            if match:
                return match.group(0)
    return None


def mask_personal_data(text):
    """Replace e-mails, phone numbers, card numbers, Aadhaar, PAN and passwords
    with labels such as [EMAIL]. Web links are left alone, because long
    numbers inside links (Discord, Google Drive) are not personal data."""
    # Splitting with a (group) keeps the links: they end up at the odd positions.
    parts = re.split(LINK_PATTERN, text)
    for position in range(0, len(parts), 2):
        for label, pattern in PERSONAL_DATA_PATTERNS:
            parts[position] = re.sub(pattern, f"[{label}]", parts[position])
    return "".join(parts)


# =============================================================================
# 5. Reading FAQ files
# =============================================================================

ALLOWED_FILE_TYPES = [".csv"]
MAX_FILE_SIZE = 5_000_000                       # bytes
TEXT_ENCODINGS = ["utf-8-sig", "cp1252"]        # the current FAQ sheet is Windows-1252
QUESTION_COLUMNS = ["question", "prompt"]
ANSWER_COLUMNS = ["answer", "response"]
IGNORED_FILES = ["desktop.ini", "thumbs.db"]    # files Windows creates by itself


class InvalidFile(Exception):
    """A source file that cannot be used. It is moved to quarantine."""


def read_text_file(path):
    """Read a file as text, or raise InvalidFile."""
    data = Path(path).read_bytes()
    if len(data) == 0:
        raise InvalidFile("the file is empty")
    if len(data) > MAX_FILE_SIZE:
        raise InvalidFile(f"the file is larger than {MAX_FILE_SIZE} bytes")
    if b"\x00" in data:
        raise InvalidFile("the file is binary, not text")
    for encoding in TEXT_ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            pass
    raise InvalidFile("the file is not readable text")


def find_column(columns, names):
    """Find the first column whose name is in `names` (not case-sensitive)."""
    for column in columns:
        if str(column).strip().lower() in names:
            return column
    return None


def read_faq_file(path, text):
    """Turn one CSV file into a list of FAQ entries, or raise InvalidFile.

    Each entry is a dict: {"question": ..., "answer": ..., "source": file name}.
    Personal data is masked; a row that tries prompt injection makes the whole
    file invalid."""
    path = Path(path)
    if path.suffix.lower() not in ALLOWED_FILE_TYPES:
        raise InvalidFile(f"'{path.suffix}' files are not supported (use .csv)")
    try:
        table = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    except Exception as error:
        raise InvalidFile(f"the CSV file is broken: {error}") from None

    question_column = find_column(table.columns, QUESTION_COLUMNS)
    answer_column = find_column(table.columns, ANSWER_COLUMNS)
    if question_column is None or answer_column is None:
        raise InvalidFile("the file needs a 'question' column and an 'answer' column")

    entries = []
    for row_number, row in table.iterrows():
        line = row_number + 2          # +1 for the header, +1 because people count from 1
        question = clean_text(row[question_column])
        answer = clean_text(row[answer_column])
        if not question and not answer:
            continue                   # empty row
        if not question or not answer:
            raise InvalidFile(f"line {line} has an empty question or answer")
        phrase = find_prompt_injection(question + " " + answer)
        if phrase:
            raise InvalidFile(f"line {line} contains a prompt-injection attempt: '{phrase}'")
        entries.append({
            "question": mask_personal_data(question),
            "answer": mask_personal_data(answer),
            "source": path.name,
        })
    if not entries:
        raise InvalidFile("the file has no questions")
    return entries


def normalize_words(text):
    """Lower-case words without punctuation: "Self-Paced!" -> "self paced"."""
    text = text.lower().replace("'", "").replace("’", "")
    return " ".join(re.findall(r"[a-z0-9]+", text))


def merge_entries(entries_by_file, newest_first):
    """Join the entries of all files and remove repeated questions.

    - Same question and same answer: the extra copy is dropped.
    - Same question, different answer: the newest file wins (a "conflict").
    `newest_first` lists the file names from newest to oldest."""
    kept = {}          # normalized question -> entry
    duplicates = 0
    conflicts = []
    for name in newest_first:
        for entry in entries_by_file[name]:
            key = normalize_words(entry["question"])
            if key not in kept:
                kept[key] = entry
            elif normalize_words(kept[key]["answer"]) == normalize_words(entry["answer"]):
                duplicates += 1
            else:
                conflicts.append({
                    "question": entry["question"],
                    "kept_answer_from": kept[key]["source"],
                    "dropped_answer_from": entry["source"],
                })
    return list(kept.values()), duplicates, conflicts


def content_fingerprint(entries):
    """One code for the whole knowledge (the order of the entries does not matter)."""
    lines = []
    for entry in entries:
        lines.append(normalize_words(entry["question"]) + " | " + normalize_words(entry["answer"]))
    lines.sort()
    return fingerprint("\n".join(lines))


# =============================================================================
# 6. Search and answers
# =============================================================================

# Words that mean the same thing for this FAQ. Both sides are turned into the
# word on the right before searching.
SYNONYMS = {
    "coding": "programming", "code": "programming", "programmer": "programming",
    "instalment": "emi", "instalments": "emi", "installment": "emi", "installments": "emi",
    "cv": "resume",
    "pc": "laptop", "computer": "laptop",
    "macbook": "mac", "macos": "mac",
    "prerequisites": "prerequisite", "requirement": "prerequisite", "requirements": "prerequisite",
    "placement": "job", "jobs": "job",
    "certification": "certificate",
    "months": "duration", "weeks": "duration",
}

ESCALATION_MESSAGE = ("I'm not confident I have the right answer to that, so I've passed your "
                      "question to our support team. Someone will get back to you soon.")
HUMAN_REQUEST = r"\b(human|real person|agent|representative|talk to (someone|somebody|a person))\b"


def simplify_for_search(text):
    words = normalize_words(text).split()
    return " ".join(SYNONYMS.get(word, word) for word in words)


class FAQSearch:
    """Finds the FAQ entry that best matches a question.

    It uses TF-IDF from scikit-learn on pieces of 3 to 5 letters, so
    "programs" still matches "programming" and small typos still match."""

    def __init__(self, entries):
        self.entries = entries
        self.exact = {}
        self.vectorizer = None
        if not entries:
            return
        questions = [simplify_for_search(entry["question"]) for entry in entries]
        questions_and_answers = [simplify_for_search(entry["question"] + " " + entry["answer"]) for entry in entries]
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.vectorizer.fit(questions_and_answers)
        self.question_vectors = self.vectorizer.transform(questions)
        self.full_vectors = self.vectorizer.transform(questions_and_answers)
        for number, question in enumerate(questions):
            self.exact[question] = number

    def best_match(self, question):
        """Return (best entry, score from 0 to 1). The entry is None if there are no entries."""
        if self.vectorizer is None:
            return None, 0.0
        text = simplify_for_search(question)
        if text in self.exact:
            return self.entries[self.exact[text]], 1.0
        scores = self.all_scores(text)
        best = int(scores.argmax())
        return self.entries[best], float(scores[best])

    def all_scores(self, text):
        """One score per FAQ entry."""
        vector = self.vectorizer.transform([text])
        # Matching the FAQ question counts for 75 %, matching its answer text for 25 %.
        return (0.75 * cosine_similarity(vector, self.question_vectors)[0]
                + 0.25 * cosine_similarity(vector, self.full_vectors)[0])

    def suggestions(self, question, min_score, count):
        """FAQ questions for "Did you mean...?", best first. Each one has a good
        enough score AND a topic word in common with the question ("job")."""
        if self.vectorizer is None:
            return []
        scores = self.all_scores(simplify_for_search(question))
        topics = topic_words(question)
        found = []
        answers = []
        for number in scores.argsort()[::-1]:                  # from the highest score to the lowest
            entry = self.entries[number]
            text = " ".join(entry["question"].split())
            if len(found) == count or scores[number] < min_score:
                break
            if len(text) > LONGEST_SUGGESTION or not topics & topic_words(text) or entry["answer"] in answers:
                continue
            if difflib.get_close_matches(text, found, n=1, cutoff=0.75):
                continue                                       # almost the same as one we already have
            found.append(text)
            answers.append(entry["answer"])
        return found


LONGEST_SUGGESTION = 90        # longer FAQ questions do not fit on a button
# Words that appear in many FAQ questions, so they say nothing about the topic.
GENERAL_WORDS = ["course", "bootcamp", "question", "help", "problem", "issue", "want", "need", "know", "like", "use",
                 "does", "did", "doing", "work", "working", "good", "time", "tell", "please", "provide", "offer"]


def topic_words(text):
    """"Will I get a job?" -> {"job"}: the words that say what a question is about."""
    words = set()
    for word in re.findall(r"[a-z]+", text.lower()):
        if len(word) < 2 or word in ENGLISH_STOP_WORDS or word in GENERAL_WORDS:
            continue
        if len(word) > 3 and word.endswith("s"):
            word = word[:-1]                                   # "jobs" -> "job"
        if word not in GENERAL_WORDS:                          # "courses" -> "course"
            words.add(word)
    return words


def answer_question(search, question, min_confidence):
    """Answer from the FAQ, or escalate to the support team when unsure."""
    result = {"answer": ESCALATION_MESSAGE, "confidence": 0.0, "escalated": True,
              "reason": None, "matched_question": None, "source": None}
    if re.search(HUMAN_REQUEST, question.lower()):
        result["reason"] = "asked_for_a_person"
        return result
    entry, score = search.best_match(question)
    result["confidence"] = round(score, 3)
    only_yes_or_no = entry is not None and entry["answer"].strip(" .!").lower() in ["yes", "no"]
    asks_for_more = question.lower().startswith(("how", "when", "what", "where", "which", "who", "why"))
    if entry is None or score < min_confidence or (only_yes_or_no and asks_for_more):
        # ("How long is the internship?" must not be answered with just "Yes".)
        result["reason"] = "low_confidence"
        return result
    result["answer"] = entry["answer"]
    if only_yes_or_no and score < 1.0:         # a bare "Yes" is clearer with the FAQ question in front
        result["answer"] = " ".join(entry["question"].split()) + " " + entry["answer"].strip()
    result["escalated"] = False
    result["matched_question"] = entry["question"]
    result["source"] = entry["source"]
    return result


# =============================================================================
# 7. Quality tests
# =============================================================================

def load_quality_tests(path):
    """Read config/eval_set.jsonl: one test per line, lines starting with # are comments."""
    tests = []
    path = Path(path)
    if not path.exists():
        return tests
    with open(path, encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line and not line.startswith("#"):
                tests.append(json.loads(line))
    return tests


def answer_is_correct(result, test):
    """Check one answer against a test: every expected keyword must appear,
    and (if given) the answer must come from one of the expected questions."""
    answer = " " + normalize_words(result["answer"]) + " "
    for keyword in test.get("expected_keywords", []):
        if " " + normalize_words(keyword) + " " not in answer:
            return False
    expected_questions = test.get("expected_questions")
    if expected_questions:
        allowed = [normalize_words(question) for question in expected_questions]
        if normalize_words(result["matched_question"] or "") not in allowed:
            return False
    return True


def run_quality_tests(search, tests, min_confidence):
    """Ask every test question.

    accuracy  = share of tests passed. A normal test passes when the right
                answer is given; a "should_escalate" test passes when the
                question is handed to staff instead.
    grounding = of all answers the bot gave, the share backed by the right
                FAQ entry. Answering an off-topic question, or answering with
                the wrong entry, lowers it."""
    passed = 0
    answered = 0
    backed_by_faq = 0
    failed_tests = []
    for test in tests:
        result = answer_question(search, test["question"], min_confidence)
        if test.get("should_escalate"):
            ok = result["escalated"]
            if not result["escalated"]:
                answered += 1
        else:
            ok = not result["escalated"] and answer_is_correct(result, test)
            if not result["escalated"]:
                answered += 1
                if ok:
                    backed_by_faq += 1
        if ok:
            passed += 1
        else:
            failed_tests.append(test.get("id", test["question"]))

    accuracy = passed / len(tests) if tests else 0.0
    grounding = backed_by_faq / answered if answered else 1.0
    return {"accuracy": round(accuracy, 4), "grounding": round(grounding, 4),
            "tests": len(tests), "failed_tests": failed_tests}


def check_quality(result, live_result, entries, settings, rolled_back_contents, content_code):
    """Return the list of reasons to reject a new version (empty = approved)."""
    rules = settings["quality"]
    problems = []
    if result["tests"] == 0:
        problems.append("no quality tests were found")
    if len(entries) < rules["min_entries"]:
        problems.append(f"only {len(entries)} questions (minimum {rules['min_entries']})")
    if result["accuracy"] < rules["min_accuracy"]:
        problems.append(f"accuracy {result['accuracy']:.1%} is below the minimum {rules['min_accuracy']:.0%}")
    if result["grounding"] < rules["min_grounding"]:
        problems.append(f"grounding {result['grounding']:.1%} is below the minimum {rules['min_grounding']:.0%}")
    if live_result is not None:
        if result["accuracy"] < live_result["accuracy"]:
            problems.append(f"accuracy would drop from {live_result['accuracy']:.1%} to {result['accuracy']:.1%}")
        if result["grounding"] < live_result["grounding"]:
            problems.append(f"grounding would drop from {live_result['grounding']:.1%} to {result['grounding']:.1%}")
    for entry in entries:
        text = entry["question"] + " " + entry["answer"]
        if mask_personal_data(text) != text:
            problems.append(f"personal data left in: {entry['question'][:60]}")
            break
        if find_prompt_injection(text):
            problems.append(f"prompt injection left in: {entry['question'][:60]}")
            break
    if content_code in rolled_back_contents:
        problems.append("same content as a version that was rolled back")
    return problems


# =============================================================================
# 8. Monitoring and alerts
# =============================================================================

class Monitor:
    """Writes what happens to kb_data/logs/ and raises alerts.

    events.jsonl  one line per chat, update, health check, rollback, ...
    alerts.jsonl  problems someone should look at"""

    def __init__(self, settings, clock):
        self.settings = settings
        self.clock = clock
        logs = settings["paths"]["data_folder"] / "logs"
        self.events_file = logs / "events.jsonl"
        self.alerts_file = logs / "alerts.jsonl"

    def record(self, event_type, details):
        event = {"time": to_text(self.clock.now()), "type": event_type}
        event.update(details)
        append_to_log(self.events_file, event)

    def events_since(self, since):
        return [event for event in read_log(self.events_file) if from_text(event["time"]) >= since]

    def chat_stats(self, since, version=None):
        """Latency, failures, confidence and escalations of the chats since `since`."""
        chats = []
        for event in self.events_since(since):
            if event["type"] == "chat" and (version is None or event.get("version") == version):
                chats.append(event)
        count = len(chats)
        if count == 0:
            return {"requests": 0, "avg_latency_ms": None, "p95_latency_ms": None, "error_rate": 0.0,
                    "escalation_rate": 0.0, "avg_confidence": None, "low_confidence": 0, "blocked": 0}
        latencies = sorted(chat["latency_ms"] for chat in chats)
        p95_position = min(count - 1, int(0.95 * count))
        errors = sum(1 for chat in chats if chat["error"])
        escalations = sum(1 for chat in chats if chat["escalated"])
        blocked = sum(1 for chat in chats if chat["blocked"])
        confidences = [chat["confidence"] for chat in chats if not chat["blocked"]]
        low = sum(1 for value in confidences if value < 0.5)
        return {
            "requests": count,
            "avg_latency_ms": round(sum(latencies) / count, 1),
            "p95_latency_ms": latencies[p95_position],
            "error_rate": round(errors / count, 3),
            "escalation_rate": round(escalations / count, 3),
            "avg_confidence": round(sum(confidences) / len(confidences), 3) if confidences else None,
            "low_confidence": low,
            "blocked": blocked,
        }

    def summary(self, minutes=60):
        """Everything that happened in the last `minutes` minutes."""
        since = self.clock.now() - timedelta(minutes=minutes)
        updates = {}
        rollbacks = 0
        health_passed = 0
        health_failed = 0
        denied = 0
        for event in self.events_since(since):
            if event["type"] == "update":
                updates[event["status"]] = updates.get(event["status"], 0) + 1
            elif event["type"] == "rollback":
                rollbacks += 1
            elif event["type"] == "health_check":
                if event["passed"]:
                    health_passed += 1
                else:
                    health_failed += 1
            elif event["type"] == "access_denied":
                denied += 1
        return {
            "minutes": minutes,
            "chat": self.chat_stats(since),
            "updates": updates,
            "rollbacks": rollbacks,
            "health_checks": {"passed": health_passed, "failed": health_failed},
            "denied_access": denied,
            "feedback": self.feedback_stats(since),
        }

    def feedback_stats(self, since):
        """The thumbs up/down votes. When a customer changes a vote, the last one counts."""
        votes = {}
        for event in self.events_since(since):
            if event["type"] == "feedback":
                votes[event["message_id"]] = event
        helpful = 0
        not_helpful = []
        for event in votes.values():
            if event["helpful"] is True:
                helpful += 1
            elif event["helpful"] is False:                    # None = the vote was taken back
                not_helpful.append({"time": event["time"], "question": event["question"], "answer": event["answer"]})
        count = helpful + len(not_helpful)
        return {"votes": count, "helpful_rate": round(helpful / count, 3) if count else None,
                "not_helpful": not_helpful}

    def raise_alert(self, kind, severity, message, quiet_minutes=0):
        """Save an alert. With quiet_minutes, the same kind of alert is not
        repeated within that many minutes (so nobody gets spammed)."""
        now = self.clock.now()
        if quiet_minutes:
            for alert in reversed(read_log(self.alerts_file)):
                if alert["kind"] == kind and now - from_text(alert["time"]) < timedelta(minutes=quiet_minutes):
                    return None
        alert = {"time": to_text(now), "kind": kind, "severity": severity, "message": message}
        append_to_log(self.alerts_file, alert)
        return alert

    def check_chat_alerts(self):
        """Raise alerts when chats get slow, fail, escalate too often or are unsure."""
        rules = self.settings["monitoring"]
        stats = self.chat_stats(self.clock.now() - timedelta(minutes=rules["window_minutes"]))
        if stats["requests"] < rules["min_requests"]:
            return []
        problems = []
        if stats["p95_latency_ms"] > rules["alert_p95_latency_ms"]:
            problems.append(("slow_answers", f"95% of answers took up to {stats['p95_latency_ms']} ms"))
        if stats["error_rate"] > rules["alert_error_rate"]:
            problems.append(("chat_errors", f"{stats['error_rate']:.0%} of chats failed"))
        if stats["escalation_rate"] > rules["alert_escalation_rate"]:
            problems.append(("many_escalations", f"{stats['escalation_rate']:.0%} of chats were passed to staff"))
        if stats["avg_confidence"] is not None and stats["avg_confidence"] < rules["alert_min_confidence"]:
            problems.append(("low_confidence", f"average confidence is only {stats['avg_confidence']:.0%}"))
        alerts = []
        for kind, message in problems:
            alert = self.raise_alert(kind, "warning", message, quiet_minutes=30)
            if alert:
                alerts.append(alert)
        return alerts

    def recent_alerts(self, limit=20):
        return read_log(self.alerts_file)[-limit:]


# =============================================================================
# 9. Access control
# =============================================================================

# What each role may do. Learners can chat without a token (see settings).
ROLE_PERMISSIONS = {
    "viewer": ["chat", "view"],
    "operator": ["chat", "view", "update"],
    "admin": ["chat", "view", "update", "rollback", "manage_users"],
}


def hash_token(token):
    """We never store tokens, only their SHA-256 hash (like a password)."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class AccessControl:
    """Checks access tokens, locks out clients that guess, and keeps an audit log.

    users.json           names, roles and token hashes
    login_failures.json  recent failed attempts per client
    logs/audit.jsonl     every allowed and denied action"""

    def __init__(self, settings, clock, monitor):
        self.settings = settings["security"]
        self.clock = clock
        self.monitor = monitor
        data_folder = settings["paths"]["data_folder"]
        self.users_file = data_folder / "users.json"
        self.failures_file = data_folder / "login_failures.json"
        self.audit_file = data_folder / "logs" / "audit.jsonl"

    def create_first_admin(self, name):
        """Create the first admin. Only possible while there are no users at all."""
        if read_json(self.users_file, []):
            raise AccessDenied("an admin already exists; ask them to add you with add-user")
        return self.add_user(name, "admin")

    def add_user(self, name, role):
        """Create a user and return their new token (it is shown only once)."""
        if role not in ROLE_PERMISSIONS:
            raise ValueError(f"unknown role '{role}', choose from {list(ROLE_PERMISSIONS)}")
        users = read_json(self.users_file, [])
        for user in users:
            if user["name"] == name:
                raise ValueError(f"user '{name}' already exists")
        token = "kb_" + secrets.token_urlsafe(32)
        users.append({"name": name, "role": role, "token_hash": hash_token(token),
                      "created": to_text(self.clock.now())})
        write_json(self.users_file, users)
        self.audit("setup", name, "add_user", True, f"role {role}")
        return token

    def find_user(self, token):
        token_hash = hash_token(token)
        for user in read_json(self.users_file, []):
            # compare_digest takes the same time whether the hashes match early or late,
            # so an attacker cannot guess a token from how long the check takes.
            if hmac.compare_digest(user["token_hash"], token_hash):
                return user
        return None

    def check(self, token, permission, client="cli"):
        """Return the user's name if the token may do `permission`, otherwise raise AccessDenied."""
        now = self.clock.now()
        failures = read_json(self.failures_file, {})
        record = failures.get(client, {"times": [], "locked_until": None})

        if record["locked_until"] and now < from_text(record["locked_until"]):
            self.deny(client, None, permission, "locked out after too many failed attempts")
            raise AccessDenied(f"too many failed attempts; try again after {record['locked_until']}")

        if not token:
            self.deny(client, None, permission, "no token")
            raise AccessDenied("this needs an access token: pass --token or set KB_TOKEN")

        user = self.find_user(token)
        if user is None:
            self.register_failure(client, failures, record, now)
            self.deny(client, None, permission, "invalid token")
            raise AccessDenied("invalid token")

        if permission not in ROLE_PERMISSIONS[user["role"]]:
            self.deny(client, user["name"], permission, f"role '{user['role']}' may not {permission}")
            raise AccessDenied(f"{user['name']} ({user['role']}) is not allowed to {permission}")

        if permission != "chat":
            self.audit(client, user["name"], permission, True, "")
        return user["name"]

    def register_failure(self, client, failures, record, now):
        """Count a wrong token. Too many within the window locks the client out."""
        window = timedelta(minutes=self.settings["failed_login_window_minutes"])
        recent = [time_text for time_text in record["times"] if now - from_text(time_text) < window]
        recent.append(to_text(now))
        record["times"] = recent
        if len(recent) >= self.settings["max_failed_logins"]:
            locked_until = now + timedelta(minutes=self.settings["lockout_minutes"])
            record["locked_until"] = to_text(locked_until)
            record["times"] = []
            self.monitor.raise_alert("unauthorised_access", "critical",
                                     f"client '{client}' locked out after {len(recent)} wrong tokens")
        failures[client] = record
        write_json(self.failures_file, failures)

    def deny(self, client, user, permission, reason):
        self.audit(client, user, permission, False, reason)
        self.monitor.record("access_denied", {"client": client, "permission": permission, "reason": reason})

    def audit(self, client, user, action, allowed, details):
        append_to_log(self.audit_file, {"time": to_text(self.clock.now()), "client": client, "user": user,
                                        "action": action, "allowed": allowed, "details": details})


# =============================================================================
# 10. The update pipeline
# =============================================================================
# Each version is a folder kb_data/versions/v001/ with:
#   entries.json  the final FAQ entries the chatbot answers from
#   sources.json  the entries of each source file (unchanged files reuse these)
#   info.json     status, quality results, file fingerprints and a checksum
# kb_data/state.json remembers the live version, the waiting version, the
# health watch, retries and quarantined files.

def version_folder(data_folder, version):
    return data_folder / "versions" / version


def load_version_info(data_folder, version):
    """A version's info.json, or None if it is missing or damaged."""
    try:
        return read_json(version_folder(data_folder, version) / "info.json")
    except (ValueError, OSError):
        return None


def list_versions(data_folder):
    """Names of all finished versions, oldest first."""
    folder = data_folder / "versions"
    if not folder.exists():
        return []
    return sorted(path.name for path in folder.iterdir() if (path / "info.json").exists())


def load_version_entries(data_folder, version):
    """Read a version's FAQ entries and make sure the file was not damaged or
    edited after it was saved (its checksum must still match)."""
    info = load_version_info(data_folder, version)
    if info is None:
        raise PipelineError(f"version {version} does not exist")
    try:
        text = (version_folder(data_folder, version) / "entries.json").read_text(encoding="utf-8")
    except OSError as error:
        raise PipelineError(f"cannot read {version}: {error}") from None
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != info["checksum"]:
        raise PipelineError(f"{version}/entries.json is damaged or was changed by hand")
    return json.loads(text)


class KnowledgeBasePipeline:
    """Builds, tests, activates, health-checks and rolls back knowledge-base versions."""

    def __init__(self, settings, clock=None, faults=None):
        self.settings = settings
        self.clock = clock if clock is not None else Clock()
        self.faults = faults if faults is not None else {}
        self.sources_folder = settings["paths"]["sources_folder"]
        self.data_folder = settings["paths"]["data_folder"]
        self.quarantine_folder = self.data_folder / "quarantine"
        self.state_file = self.data_folder / "state.json"
        self.backup_state_file = self.data_folder / "state.backup.json"
        self.lock_file = self.data_folder / "update.lock"
        self.monitor = Monitor(settings, self.clock)

    # ----- remembered state ---------------------------------------------------

    def load_state(self):
        recovered = False
        try:
            state = read_json(self.state_file, {})
        except (ValueError, OSError):
            state = self.recover_state()
            recovered = True
        defaults = {
            "active_version": None,       # the live version
            "pending_version": None,      # approved, waiting for the maintenance window
            "history": [],                # every activation and rollback
            "health_watch": None,         # the 5-minute watch after an activation
            "failures_in_a_row": 0,
            "next_retry": None,
            "last_scheduled_run": None,   # date of the last daily update
            "quarantine": {},             # file name -> why it was quarantined
            "last_update": None,
        }
        for key, value in defaults.items():
            state.setdefault(key, value)
        if recovered:
            self.save_state(state)        # repair state.json so we recover only once
        return state

    def recover_state(self):
        """state.json is damaged (for example the computer crashed while saving).
        Use the backup copy. If that is damaged too, find the live version by
        looking at the versions folder."""
        try:
            state = read_json(self.backup_state_file, None)
        except (ValueError, OSError):
            state = None
        if state is None:
            state = {"active_version": None}
            for version in list_versions(self.data_folder):
                info = load_version_info(self.data_folder, version)
                if info and info["status"] == "active":
                    state["active_version"] = version
        self.monitor.raise_alert("state_damaged", "critical",
                                 f"state.json was damaged; recovered it (live version: {state['active_version']})")
        return state

    def save_state(self, state):
        write_json(self.state_file, state)
        write_json(self.backup_state_file, state)     # a spare copy in case state.json gets damaged

    def set_version_status(self, version, status, health=None):
        info = load_version_info(self.data_folder, version)
        if info is None:
            return
        info["status"] = status
        if health:
            info["health"] = health
        write_json(version_folder(self.data_folder, version) / "info.json", info)

    # ----- running an update --------------------------------------------------

    def run_update(self, trigger="manual", user="system"):
        """Build a new knowledge-base version from the sources folder.

        Returns a report (a dict). Its "status" is one of:
          no_changes          nothing new, changed or removed in the sources
          rejected            the new version failed the quality tests
          pending_activation  approved; waits for the maintenance window
          activated           approved and live (the health watch has started)
          rolled_back         went live but failed its first health check
          failed              something broke; a retry is scheduled
          busy                another update is already running; nothing was done"""
        if not self.take_update_lock():
            return {"time": to_text(self.clock.now()), "trigger": trigger, "user": user, "status": "busy",
                    "reason": "another update is already running; try again when it has finished"}
        try:
            return self.update_steps(trigger, user)
        finally:
            self.lock_file.unlink(missing_ok=True)

    def take_update_lock(self):
        """Only one update may run at a time (for example the scheduler and a
        person running `update` by hand). The lock is a file that exists while
        an update runs. A lock older than 30 minutes was left behind by a crash."""
        self.lock_file.parent.mkdir(parents=True, exist_ok=True)
        if self.lock_file.exists() and time.time() - self.lock_file.stat().st_mtime > 30 * 60:
            self.lock_file.unlink(missing_ok=True)
        try:
            with open(self.lock_file, "x") as file:    # "x" fails if the file already exists
                file.write(str(os.getpid()))
            return True
        except FileExistsError:
            return False

    def update_steps(self, trigger, user):
        """The update itself (run_update makes sure only one runs at a time)."""
        now = self.clock.now()
        state = self.load_state()
        report = {"time": to_text(now), "trigger": trigger, "user": user}
        try:
            changes = self.find_changes(state)
            report.update(changes["report"])
            if changes["something_changed"]:
                self.make_version(state, changes, report)
            else:
                report["status"] = "no_changes"
        except Exception as error:
            # An outage or a bug: the live version is not touched and we try again later.
            self.handle_failure(state, report, error)
        else:
            state["failures_in_a_row"] = 0
            state["next_retry"] = None

        self.save_state(state)

        # An approved version goes live straight away if the maintenance window is open.
        if report["status"] == "pending_activation":
            activation = self.activate_pending(user)
            report["activation"] = activation
            if activation["activated"]:
                report["status"] = activation["status"]

        state = self.load_state()
        state["last_update"] = {"time": report["time"], "status": report["status"], "version": report.get("version")}
        self.save_state(state)
        self.monitor.record("update", {"status": report["status"], "trigger": trigger, "version": report.get("version")})
        return report

    def read_last_version(self, version):
        """The file fingerprints and entries saved with a version, or (None, None)
        if its folder is lost or damaged (for example after a disk problem)."""
        info = load_version_info(self.data_folder, version)
        try:
            entries = read_json(version_folder(self.data_folder, version) / "sources.json")
        except (ValueError, OSError):
            entries = None
        if info is None or entries is None or not all(name in entries for name in info["files"]):
            self.monitor.raise_alert("version_damaged", "critical",
                                     f"{version} is missing or damaged; rebuilding from all source files")
            return None, None
        return info["files"], entries

    def find_changes(self, state):
        """Steps 1-3: compare the sources folder with the last version.

        Unchanged files are not read again: their entries are copied from the
        last version. Copies of other files are skipped. Bad files go to quarantine."""
        maybe_fail(self.faults, "read_sources")
        if not self.sources_folder.is_dir():
            raise OutageError(f"the sources folder {self.sources_folder} is not available")

        base_version = state["pending_version"] or state["active_version"]
        base_files = {}        # file name -> fingerprint in the last version
        base_entries = {}      # file name -> entries in the last version
        if base_version:
            base_files, base_entries = self.read_last_version(base_version)
            if base_files is None:
                # The last version is lost or damaged: read every file again (a full rebuild).
                base_version, base_files, base_entries = None, {}, {}

        files = {}             # what the new version will contain: name -> fingerprint
        entries_by_file = {}   # name -> entries
        new_files, changed_files, duplicate_files, quarantined = [], [], [], []

        # Read every file in the sources folder.
        found = {}
        for path in sorted(self.sources_folder.rglob("*")):
            if not path.is_file() or path.name.startswith(".") or path.name.lower() in IGNORED_FILES:
                continue
            name = path.relative_to(self.sources_folder).as_posix()
            try:
                text = read_text_file(path)
            except InvalidFile as problem:
                self.quarantine(state, path, name, str(problem))
                quarantined.append({"file": name, "reason": str(problem)})
                continue
            found[name] = {"path": path, "text": text, "code": fingerprint(text)}

        # Unchanged files keep their entries from the last version.
        known = {}             # fingerprint -> file name, to spot copies
        for name, file in found.items():
            if base_files.get(name) == file["code"]:
                files[name] = file["code"]
                entries_by_file[name] = base_entries[name]
                known[file["code"]] = name

        # New and changed files are read and checked.
        for name, file in found.items():
            if name in files:
                continue
            if file["code"] in known:
                duplicate_files.append({"file": name, "same_as": known[file["code"]]})
                continue
            try:
                entries = read_faq_file(file["path"], file["text"])
            except InvalidFile as problem:
                self.quarantine(state, file["path"], name, str(problem))
                quarantined.append({"file": name, "reason": str(problem)})
                continue
            files[name] = file["code"]
            entries_by_file[name] = entries
            known[file["code"]] = name
            state["quarantine"].pop(name, None)      # a fixed file leaves quarantine
            if name in base_files:
                changed_files.append(name)
            else:
                new_files.append(name)

        # A file that went bad keeps its last good entries while it is in quarantine.
        for name in base_files:
            if name not in files and name in state["quarantine"]:
                files[name] = base_files[name]
                entries_by_file[name] = base_entries[name]

        removed_files = [name for name in base_files if name not in files]
        report = {"based_on": base_version, "new_files": new_files, "changed_files": changed_files,
                  "removed_files": removed_files, "duplicate_files": duplicate_files, "quarantined": quarantined}
        something_changed = bool(new_files or changed_files or removed_files)
        return {"something_changed": something_changed, "files": files,
                "entries_by_file": entries_by_file, "report": report}

    def quarantine(self, state, path, name, reason):
        """Move a bad file out of the sources folder and write down why."""
        now = self.clock.now()
        target = self.quarantine_folder / name
        if target.exists():
            target = target.with_name(f"{target.stem}-{now:%Y%m%d-%H%M%S}{target.suffix}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(target))
        write_json(target.with_name(target.name + ".reason.json"),
                   {"file": name, "reason": reason, "time": to_text(now)})
        state["quarantine"][name] = {"reason": reason, "moved_to": str(target), "time": to_text(now)}
        self.monitor.raise_alert("file_quarantined", "warning", f"{name} was quarantined: {reason}")

    def newest_first(self, names):
        """Sort file names from most recently changed to oldest."""
        ages = []
        for name in names:
            path = self.sources_folder / name
            changed_at = path.stat().st_mtime if path.exists() else 0
            ages.append((changed_at, name))
        ages.sort(reverse=True)
        return [name for changed_at, name in ages]

    def make_version(self, state, changes, report):
        """Steps 4-6: merge the entries, remove repeated questions, test and save."""
        now = self.clock.now()
        entries_by_file = changes["entries_by_file"]
        entries, duplicate_entries, conflicts = merge_entries(entries_by_file, self.newest_first(entries_by_file))

        # A document that only repeats what we already have (for example the same
        # rows in a different order, or in capital letters) is a duplicate too:
        # the knowledge is the same, so no new version is made.
        content_code = content_fingerprint(entries)
        base_info = load_version_info(self.data_folder, report["based_on"]) if report["based_on"] else None
        if base_info and base_info["content"] == content_code:
            for name in report["new_files"]:
                report["duplicate_files"].append({"file": name, "same_as": f"questions already in {report['based_on']}"})
            report.update({"status": "no_changes", "duplicate_entries": duplicate_entries,
                           "reason": "the new or changed files only repeat questions already in the knowledge base"})
            return

        maybe_fail(self.faults, "build_index")
        search = FAQSearch(entries)
        tests = load_quality_tests(self.settings["paths"]["quality_tests"])
        min_confidence = self.settings["search"]["min_confidence"]
        result = run_quality_tests(search, tests, min_confidence)

        # Test the live version with the same questions, to make sure we never get worse.
        live_result = None
        if state["active_version"]:
            try:
                live_entries = load_version_entries(self.data_folder, state["active_version"])
                live_result = run_quality_tests(FAQSearch(live_entries), tests, min_confidence)
            except PipelineError:
                live_result = None       # the live version is damaged: nothing to compare with

        rolled_back = []
        for version in list_versions(self.data_folder):
            info = load_version_info(self.data_folder, version)
            if info and info["status"] == "rolled_back":
                rolled_back.append(info["content"])
        problems = check_quality(result, live_result, entries, self.settings, rolled_back, content_code)

        # Save the new version.
        maybe_fail(self.faults, "save_version")
        version = self.next_version_name(state)
        folder = version_folder(self.data_folder, version)
        folder.mkdir(parents=True)
        entries_text = json.dumps(entries, indent=2, ensure_ascii=False)
        (folder / "entries.json").write_text(entries_text, encoding="utf-8")
        write_json(folder / "sources.json", entries_by_file)
        status = "rejected" if problems else "approved"
        info = {
            "version": version,
            "created": to_text(now),
            "status": status,
            "based_on": report["based_on"],
            "entries": len(entries),
            "accuracy": result["accuracy"],
            "grounding": result["grounding"],
            "failed_tests": result["failed_tests"],
            "problems": problems,
            "files": changes["files"],
            "content": content_code,
            "checksum": hashlib.sha256(entries_text.encode("utf-8")).hexdigest(),
            "health": None,
        }
        write_json(folder / "info.json", info)    # written last: a version without it is unfinished

        report.update({"version": version, "entries": len(entries), "duplicate_entries": duplicate_entries,
                       "conflicts": conflicts, "quality": result, "live_quality": live_result,
                       "problems": problems})
        if problems:
            report["status"] = "rejected"
            self.monitor.raise_alert("update_rejected", "warning", f"{version} rejected: {'; '.join(problems)}")
            return
        if state["pending_version"]:
            self.set_version_status(state["pending_version"], "replaced")
        state["pending_version"] = version
        report["status"] = "pending_activation"

    def next_version_name(self, state):
        """v001, v002, ... A name is never used twice, even if a version's
        folder was lost, because the history remembers every name used."""
        names = [step["version"] for step in state["history"]]
        names += [state["active_version"], state["pending_version"]]
        folder = self.data_folder / "versions"
        if folder.exists():
            names += [path.name for path in folder.iterdir()]
        highest = 0
        for name in names:
            if name and name.startswith("v") and name[1:].isdigit():
                highest = max(highest, int(name[1:]))
        return f"v{highest + 1:03d}"

    def handle_failure(self, state, report, error):
        """The update broke (for example during an outage). The live version is
        not touched; we try again after 15, 30 and 60 minutes, then give up
        until the next scheduled update."""
        now = self.clock.now()
        delays = self.settings["schedule"]["retry_after_minutes"]
        state["failures_in_a_row"] += 1
        attempt = state["failures_in_a_row"]
        report["status"] = "failed"
        report["error"] = str(error)
        if attempt <= len(delays):
            retry_at = now + timedelta(minutes=delays[attempt - 1])
            state["next_retry"] = to_text(retry_at)
            report["next_retry"] = to_text(retry_at)
            self.monitor.raise_alert("update_failed", "warning",
                                     f"update failed ({error}); retry {attempt} of {len(delays)} at {retry_at:%H:%M}")
        else:
            state["next_retry"] = None
            state["failures_in_a_row"] = 0
            report["next_retry"] = None
            self.monitor.raise_alert("update_gave_up", "critical",
                                     f"update failed {attempt} times in a row ({error}); "
                                     f"giving up until the next scheduled update")

    # ----- going live ---------------------------------------------------------

    def activate_pending(self, user="system"):
        """Put the approved version live, but only inside the maintenance window."""
        self.health_tick()                 # finish the previous health watch if its time is over
        state = self.load_state()
        now = self.clock.now()
        window = self.settings["maintenance_window"]
        version = state["pending_version"]
        if not version:
            return {"activated": False, "reason": "no approved update is waiting"}
        if state["health_watch"]:
            return {"activated": False,
                    "reason": f"{state['health_watch']['version']} is still in its health watch"}
        if not window_is_open(now, window["start"], window["end"]):
            opens = next_window_opening(now, window["start"], window["end"])
            return {"activated": False, "version": version,
                    "reason": f"outside the maintenance window {window['start']}-{window['end']}; "
                              f"it opens next at {to_text(opens)}"}

        previous = state["active_version"]
        state["active_version"] = version
        state["pending_version"] = None
        state["history"].append({"time": to_text(now), "action": "activated", "version": version,
                                 "previous": previous, "user": user})
        state["health_watch"] = {"version": version, "previous": previous,
                                 "started": to_text(now), "last_check": None}
        self.save_state(state)
        self.set_version_status(version, "active")
        if previous:
            self.set_version_status(previous, "previous")
        self.monitor.record("activation", {"version": version, "previous": previous, "user": user})

        first_check = self.health_tick(check_now=True)     # the first health check runs straight away
        status = "rolled_back" if first_check and first_check["event"] == "rollback" else "activated"
        return {"activated": True, "status": status, "version": version, "first_health_check": first_check}

    def health_tick(self, check_now=False):
        """During the watch after an activation, check the health every 30
        seconds and roll back if a check fails. After 5 minutes the version is
        marked stable and the watch ends."""
        state = self.load_state()
        watch = state["health_watch"]
        if not watch:
            return None
        now = self.clock.now()
        started = from_text(watch["started"])
        version = watch["version"]

        if now - started >= timedelta(minutes=self.settings["health"]["watch_minutes"]):
            state["health_watch"] = None
            self.save_state(state)
            self.set_version_status(version, "active", health="stable")
            self.monitor.record("health_watch", {"version": version, "result": "stable"})
            return {"event": "stable", "version": version}

        last_check = from_text(watch["last_check"])
        interval = self.settings["schedule"]["check_every_seconds"]
        if not check_now and last_check and (now - last_check).total_seconds() < interval:
            return None

        problem = self.check_health(version, since=started)
        self.monitor.record("health_check", {"version": version, "passed": problem is None, "problem": problem})
        if problem is None:
            watch["last_check"] = to_text(now)
            self.save_state(state)
            return {"event": "health_check_passed", "version": version}
        return self.automatic_rollback(state, watch, problem)

    def check_health(self, version, since):
        """Return a description of the problem, or None if the version is healthy."""
        rules = self.settings["health"]
        try:
            maybe_fail(self.faults, "health_check")
            entries = load_version_entries(self.data_folder, version)
            search = FAQSearch(entries)
        except Exception as error:
            return f"cannot load {version}: {error}"

        # Ask 5 of the version's own questions: each must be answered, and quickly.
        step = max(1, len(entries) // 5)
        for entry in entries[::step][:5]:
            started = time.perf_counter()
            result = answer_question(search, entry["question"], self.settings["search"]["min_confidence"])
            took_ms = (time.perf_counter() - started) * 1000
            if result["escalated"]:
                return f"could not answer its own question '{entry['question'][:60]}'"
            if took_ms > rules["max_answer_ms"]:
                return f"an answer took {took_ms:.0f} ms (limit {rules['max_answer_ms']} ms)"

        # Real chats since the activation must not fail too often.
        stats = self.monitor.chat_stats(since, version)
        if stats["requests"] >= rules["min_requests"] and stats["error_rate"] > rules["max_error_rate"]:
            return f"{stats['error_rate']:.0%} of live chats failed"
        return None

    def automatic_rollback(self, state, watch, problem):
        version = watch["version"]
        if not watch["previous"]:
            state["health_watch"] = None
            self.save_state(state)
            self.monitor.raise_alert("rollback_impossible", "critical",
                                     f"{version} failed a health check ({problem}) "
                                     f"but there is no earlier version to go back to")
            return {"event": "rollback_impossible", "version": version, "problem": problem}
        self.rollback(to=watch["previous"], user="system", reason=f"health check failed: {problem}")
        return {"event": "rollback", "from": version, "to": watch["previous"], "problem": problem}

    def previous_good_version(self, state):
        """The most recent earlier live version that was not rolled back."""
        current = state["active_version"]
        for step in reversed(state["history"]):
            version = step["version"]
            if version == current:
                continue
            info = load_version_info(self.data_folder, version)
            if info and info["status"] not in ["rolled_back", "rejected"]:
                return version
        return None

    def rollback(self, to=None, user="admin", reason="manual rollback"):
        """Go back to an earlier version: the previous one, or the one given with `to`."""
        state = self.load_state()
        now = self.clock.now()
        current = state["active_version"]
        if not current:
            raise PipelineError("there is no live version to roll back")
        target = to or self.previous_good_version(state)
        if not target:
            raise PipelineError("there is no earlier version to roll back to")
        if target == current:
            raise PipelineError(f"{target} is already live")
        info = load_version_info(self.data_folder, target)
        if info is None:
            raise PipelineError(f"version {target} does not exist")
        if info["status"] in ["rejected", "rolled_back"]:
            raise PipelineError(f"{target} was {info['status']} and cannot be used")
        load_version_entries(self.data_folder, target)       # make sure the target is not damaged

        state["active_version"] = target
        state["health_watch"] = None
        state["history"].append({"time": to_text(now), "action": "rolled_back", "version": target,
                                 "from": current, "user": user, "reason": reason})
        self.save_state(state)
        self.set_version_status(current, "rolled_back")
        self.set_version_status(target, "active")
        automatic = user == "system"
        self.monitor.record("rollback", {"from": current, "to": target, "automatic": automatic, "reason": reason})
        self.monitor.raise_alert("automatic_rollback" if automatic else "manual_rollback",
                                 "critical" if automatic else "warning",
                                 f"rolled back from {current} to {target}: {reason}")
        return {"rolled_back": True, "from": current, "to": target}

    # ----- the scheduler ------------------------------------------------------

    def daily_update_is_due(self, state, now):
        """True once per day, at or after the configured update time. If the
        scheduler was off at that time, the missed update runs when it starts."""
        if now.time() < parse_time(self.settings["schedule"]["update_time"]):
            return False
        return state["last_scheduled_run"] != now.date().isoformat()

    def tick(self):
        """One step of the scheduler (the scheduler command runs it every 30 seconds).

        It does the health checks, activates a waiting update when the window
        opens, runs retries and runs the daily update. Returns what it did."""
        actions = []
        health = self.health_tick()
        if health:
            actions.append(health)

        state = self.load_state()
        now = self.clock.now()
        window = self.settings["maintenance_window"]
        if state["pending_version"] and not state["health_watch"] and window_is_open(now, window["start"], window["end"]):
            activation = self.activate_pending()
            activation["event"] = "activation"
            actions.append(activation)

        state = self.load_state()
        if state["next_retry"] and now >= from_text(state["next_retry"]):
            actions.append({"event": "retry", "report": self.run_update("retry")})
        elif self.daily_update_is_due(state, now):
            state["last_scheduled_run"] = now.date().isoformat()
            self.save_state(state)
            actions.append({"event": "scheduled_update", "report": self.run_update("schedule")})

        for alert in self.monitor.check_chat_alerts():
            actions.append({"event": "alert", "alert": alert})
        return actions

    # ----- information --------------------------------------------------------

    def status(self):
        state = self.load_state()
        now = self.clock.now()
        window = self.settings["maintenance_window"]
        is_open = window_is_open(now, window["start"], window["end"])
        return {
            "time": to_text(now),
            "live_version": state["active_version"],
            "waiting_for_maintenance_window": state["pending_version"],
            "maintenance_window": f"{window['start']}-{window['end']} ({'open' if is_open else 'closed'})",
            "health_watch": state["health_watch"],
            "daily_update": f"every day at {self.settings['schedule']['update_time']}",
            "last_scheduled_update": state["last_scheduled_run"],
            "failed_updates_in_a_row": state["failures_in_a_row"],
            "next_retry": state["next_retry"],
            "last_update": state["last_update"],
            "quarantined_files": state["quarantine"],
        }

    def versions(self):
        rows = []
        for version in list_versions(self.data_folder):
            info = load_version_info(self.data_folder, version)
            if info is None:
                rows.append({"version": version, "status": "damaged (info.json cannot be read)"})
                continue
            rows.append({"version": version, "created": info["created"], "status": info["status"],
                         "health": info["health"], "entries": info["entries"], "accuracy": info["accuracy"],
                         "grounding": info["grounding"], "problems": info["problems"]})
        return rows


# =============================================================================
# 11. Chat service
# =============================================================================

BLOCKED_MESSAGE = "Sorry, I can't help with that request. Please ask a question about our courses."
UNAVAILABLE_MESSAGE = ("Sorry, the assistant is not available right now. Your question has been "
                       "passed to our support team.")


class ChatService:
    """Answers learners' questions from the live knowledge-base version."""

    def __init__(self, settings, clock=None, faults=None):
        self.settings = settings
        self.clock = clock if clock is not None else Clock()
        self.faults = faults if faults is not None else {}
        self.data_folder = settings["paths"]["data_folder"]
        self.monitor = Monitor(settings, self.clock)
        self.access = AccessControl(settings, self.clock, self.monitor)
        self.loaded_version = None
        self.search = None

    def ask(self, question, token=None, client="web", fallback=None):
        """Answer one question. Returns a dict with the answer and details about it.

        `fallback` (optional) is a function that tries another source, for
        example the policy documents. It is called when the FAQ cannot answer;
        if it returns a reply, the question is answered and not passed to staff."""
        started = time.perf_counter()
        security = self.settings["security"]
        if token or not security["allow_anonymous_chat"]:
            self.access.check(token, "chat", client)          # raises AccessDenied

        reply = {"answer": "", "confidence": 0.0, "escalated": False, "blocked": False, "ticket": None,
                 "version": None, "source": None, "degraded": False, "reason": None}
        question = clean_text(question or "")
        if not question:
            reply["answer"] = "Please type a question."
            reply["reason"] = "empty"
        elif len(question) > security["max_question_length"]:
            reply["answer"] = f"Please keep your question under {security['max_question_length']} characters."
            reply["reason"] = "too_long"
        elif find_prompt_injection(question):
            reply["answer"] = BLOCKED_MESSAGE
            reply["blocked"] = True
            reply["reason"] = "prompt_injection"
        else:
            self.answer_from_knowledge_base(question, reply)

        reply["answer"] = mask_personal_data(reply["answer"])

        if reply["escalated"] and fallback is not None and reply["reason"] != "asked_for_a_person":
            # The FAQ could not answer: try the other source before passing it to staff.
            other_answer = fallback(question)
            if other_answer is not None:
                reply["answer"] = other_answer
                reply["escalated"] = False
                reply["source"] = "policy documents"

        if reply["escalated"]:
            reply["ticket"] = self.save_escalation(mask_personal_data(question), reply["reason"])

        reply["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        self.monitor.record("chat", {
            "latency_ms": reply["latency_ms"], "confidence": reply["confidence"],
            "escalated": reply["escalated"], "blocked": reply["blocked"],
            "error": reply["reason"] == "kb_unavailable", "version": reply["version"], "reason": reply["reason"],
        })
        return reply

    def answer_from_knowledge_base(self, question, reply):
        safe_question = mask_personal_data(question)
        search_text = re.sub(r"\[[A-Z]+\]", " ", safe_question)     # labels like [EMAIL] don't help searching
        try:
            self.load_live_version()
        except Exception:
            if self.search is None:
                # Nothing loaded yet, so we cannot answer at all: hand the question to staff.
                reply["answer"] = UNAVAILABLE_MESSAGE
                reply["escalated"] = True
                reply["reason"] = "kb_unavailable"
                return
            reply["degraded"] = True    # keep answering from the version loaded earlier

        result = answer_question(self.search, search_text, self.settings["search"]["min_confidence"])
        reply["answer"] = result["answer"]
        reply["confidence"] = result["confidence"]
        reply["escalated"] = result["escalated"]
        reply["reason"] = result["reason"]
        reply["source"] = result["source"]
        reply["version"] = self.loaded_version

    def load_live_version(self):
        """Load the live version (again only when it has changed)."""
        maybe_fail(self.faults, "load_version")
        try:
            state = read_json(self.data_folder / "state.json", {})
        except ValueError:
            state = read_json(self.data_folder / "state.backup.json", {})    # state.json is damaged
        version = state.get("active_version")
        if not version:
            raise PipelineError("there is no live knowledge base yet; run the update command first")
        if version != self.loaded_version:
            entries = load_version_entries(self.data_folder, version)
            self.search = FAQSearch(entries)
            self.loaded_version = version

    def suggestions(self, question):
        """FAQ questions for "Did you mean...?" (an empty list when nothing is close)."""
        rules = self.settings["search"]
        if self.search is None:
            return []
        return self.search.suggestions(mask_personal_data(question), rules["suggest_confidence"], rules["suggest_count"])

    def save_escalation(self, safe_question, reason):
        ticket = "esc-" + secrets.token_hex(4)
        append_to_log(self.data_folder / "logs" / "escalations.jsonl",
                      {"time": to_text(self.clock.now()), "ticket": ticket, "question": safe_question,
                       "reason": reason, "version": self.loaded_version})
        return ticket


# =============================================================================
# 12. Command line:  python src/main.py <command>
# =============================================================================
# Pass your token with --token or set the KB_TOKEN environment variable.
# --now 2026-11-24T01:30 runs a command as if it were that time, and
# --faults build_index=2 pretends an outage, so schedules, maintenance windows,
# retries and rollbacks can be rehearsed without waiting.

EXIT_OK, EXIT_ERROR, EXIT_DENIED, EXIT_REJECTED, EXIT_FAILED = 0, 1, 2, 3, 4

# The permission each command needs.
COMMAND_PERMISSIONS = {
    "add-user": "manage_users",
    "update": "update",
    "scheduler": "update",
    "activate": "update",
    "rollback": "rollback",
    "status": "view",
    "versions": "view",
    "metrics": "view",
    "alerts": "view",
}


def show(data):
    try:
        print(json.dumps(data, indent=2, ensure_ascii=False, default=str))
    except UnicodeEncodeError:
        # This console cannot show some letters (Hindi, Odia, Bengali, emoji):
        # print them as \u codes instead of crashing.
        print(json.dumps(data, indent=2, ensure_ascii=True, default=str))


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python src/main.py",
        description="Operate the chatbot's knowledge base. Start the chatbot itself with: streamlit run src/main.py")
    parser.add_argument("--config", help="settings file (default: config/pipeline.toml)")
    parser.add_argument("--token", help="your access token (default: the KB_TOKEN environment variable)")
    parser.add_argument("--now", help="pretend it is this time, e.g. 2026-11-24T01:30")
    parser.add_argument("--faults", help="pretend outages, e.g. build_index=2,health_check=always")
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("create-admin", help="create the first admin token (only when there are no users)")
    command.add_argument("--name", default="admin")
    command = commands.add_parser("add-user", help="create a token for a new user (admin)")
    command.add_argument("--name", required=True)
    command.add_argument("--role", required=True, choices=list(ROLE_PERMISSIONS))
    commands.add_parser("update", help="run an update now (operator)")
    command = commands.add_parser("scheduler", help="keep running: daily update, retries, activation, health checks (operator)")
    command.add_argument("--steps", type=int, help="stop after this many steps (default: run forever)")
    commands.add_parser("activate", help="put the approved update live, inside the maintenance window (operator)")
    command = commands.add_parser("rollback", help="go back to the previous version, or to --to (admin)")
    command.add_argument("--to", help="version to go back to, e.g. v002")
    command.add_argument("--reason", default="manual rollback")
    commands.add_parser("status", help="live version, waiting update, retries, quarantine (viewer)")
    commands.add_parser("versions", help="all versions with their quality results (viewer)")
    command = commands.add_parser("metrics", help="latency, failures, confidence and escalations (viewer)")
    command.add_argument("--minutes", type=float, default=60)
    command = commands.add_parser("alerts", help="recent alerts (viewer)")
    command.add_argument("--limit", type=int, default=20)
    command = commands.add_parser("ask", help="ask the chatbot a question")
    command.add_argument("question")
    return parser


def run_scheduler(pipeline, steps=None, simulated=False):
    """Call tick() again and again. With --now the time is simulated, so each
    step moves the clock forward instead of waiting."""
    seconds = pipeline.settings["schedule"]["check_every_seconds"]
    step = 0
    while steps is None or step < steps:
        for action in pipeline.tick():
            action["time"] = to_text(pipeline.clock.now())
            show(action)
        step += 1
        if simulated:
            pipeline.clock.advance(seconds=seconds)
        else:
            time.sleep(seconds)


def cli(arguments=None):
    """Run one command and return the exit code."""
    args = build_parser().parse_args(arguments)
    token = args.token or os.environ.get("KB_TOKEN")
    try:
        settings = load_settings(args.config)
        clock = Clock()
        if args.now:
            clock = Clock(datetime.fromisoformat(args.now).replace(tzinfo=None))
        faults = parse_faults(args.faults)

        if args.command == "ask":
            reply = ChatService(settings, clock, faults).ask(args.question, token=token, client="cli")
            show(reply)
            return EXIT_OK

        pipeline = KnowledgeBasePipeline(settings, clock, faults)
        access = AccessControl(settings, clock, pipeline.monitor)
        if args.command == "create-admin":
            new_token = access.create_first_admin(args.name)
            print(f"Admin token for '{args.name}' (shown only once - keep it safe):\n{new_token}")
            return EXIT_OK

        user = access.check(token, COMMAND_PERMISSIONS[args.command], "cli")
        if args.command == "add-user":
            new_token = access.add_user(args.name, args.role)
            print(f"Token for '{args.name}' ({args.role}) - shown only once:\n{new_token}")
        elif args.command == "update":
            report = pipeline.run_update("manual", user)
            show(report)
            if report["status"] == "rejected":
                return EXIT_REJECTED
            if report["status"] == "failed":
                return EXIT_FAILED
            if report["status"] == "busy":
                return EXIT_ERROR
        elif args.command == "scheduler":
            run_scheduler(pipeline, args.steps, simulated=bool(args.now))
        elif args.command == "activate":
            show(pipeline.activate_pending(user))
        elif args.command == "rollback":
            show(pipeline.rollback(args.to, user, args.reason))
        elif args.command == "status":
            show(pipeline.status())
        elif args.command == "versions":
            show(pipeline.versions())
        elif args.command == "metrics":
            show(pipeline.monitor.summary(args.minutes))
        elif args.command == "alerts":
            show(pipeline.monitor.recent_alerts(args.limit))
        return EXIT_OK
    except AccessDenied as error:
        print(f"Access denied: {error}", file=sys.stderr)
        return EXIT_DENIED
    except (SettingsError, PipelineError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        return EXIT_OK


# =============================================================================
# 13. Web app:  streamlit run src/main.py
# =============================================================================
# Answers come from the live version. Nothing on these pages can build or
# activate a version, so a bad update can never be pushed live from the browser.

def run_web_app():
    import streamlit as st

    import tickets                     # task 2: support tickets (src/tickets.py)

    st.set_page_config(page_title="Customer Service Chatbot", page_icon="🤖")
    page = st.sidebar.radio("Page", ["Chat", "Tickets", "Monitoring"])
    if page == "Chat":
        show_chat_page(st)
    elif page == "Tickets":
        tickets.show_tickets_page(st)
    else:
        show_monitoring_page(st)


def show_chat_page(st):
    """The chat keeps the whole conversation. When the FAQ cannot help, the
    conversation becomes a support ticket (see src/tickets.py). Customers can
    also send a screenshot, invoice or PDF (see src/evidence.py). Questions the
    FAQ cannot answer are looked up in the policy documents (src/policies.py).
    The mood of every message adjusts the tone and can escalate the
    conversation (src/sentiment.py). Hindi, Odia and Bengali messages are
    answered in the customer's language (src/languages.py)."""
    import evidence
    import languages
    import policies
    import sentiment
    import tickets

    @st.cache_resource
    def get_chat_service():
        return ChatService(load_settings())

    @st.cache_resource
    def get_file_desk():                      # kept, so background checks can finish later
        return evidence.EvidenceDesk(load_settings())

    @st.cache_resource
    def get_knowledge():
        return policies.KnowledgeAssistant(load_settings())

    service = get_chat_service()
    desk = tickets.TicketDesk(load_settings())
    file_desk = get_file_desk()
    knowledge = get_knowledge()
    mood = sentiment.SentimentDesk(load_settings())
    language_desk = languages.LanguageDesk(load_settings())
    if "conversation" not in st.session_state:
        st.session_state["conversation"] = tickets.new_conversation()
    conversation = st.session_state["conversation"]

    st.title(" CUSTOMER SERVICE CHATBOT 🤖")
    question = st.chat_input("Type your question")
    # Streamlit needs the button drawn on every run, so it is created before the checks.
    not_solved = st.sidebar.button("My problem is not solved: create a support ticket")
    upload = st.sidebar.file_uploader("Send a screenshot, invoice or PDF",
                                      type=file_desk.rules["files"]["allowed_types"])
    st.sidebar.button("Check for updates on my files")
    if "sent_files" not in st.session_state:
        st.session_state["sent_files"] = []
    sent_files = st.session_state["sent_files"]

    # A click on a button is remembered here; Streamlit then draws the page again.
    def click(text):
        st.session_state["clicked"] = text

    clicked = st.session_state.pop("clicked", None)

    # Two small helper functions that languages.chat_turn calls when it needs them.
    def english_turn(text):
        """The normal English reply: FAQ, policy documents, tickets and mood."""
        return tickets.customer_turn(conversation, text, service, desk, knowledge, mood)

    def answer_english(text):
        """The English answer from the FAQ or the documents (for Hindi, Odia and Bengali chats)."""
        return languages.answer_from_faq_and_documents(text, service, knowledge)

    try:
        if question:
            languages.chat_turn(conversation, question, language_desk, english_turn, answer_english)
        elif clicked:                                        # a quick button or a suggestion (English)
            english_turn(clicked)
        elif not_solved:
            tickets.ask_for_ticket(conversation, desk)
        elif upload is not None and upload.file_id not in sent_files:   # each file is checked once
            sent_files.append(upload.file_id)
            with st.spinner("Checking your file..."):
                evidence.customer_file(conversation, upload.name, upload.getvalue(), file_desk)
        evidence.collect_notifications(conversation, file_desk)
        for escalation in mood.check(conversation["id"]):        # unhappy and unresolved for 15 minutes
            conversation["messages"].append({"role": "bot", "text": escalation["customer_message"],
                                             "time": escalation["time"]})
    except AccessDenied as error:
        st.error(f"Access denied: {error}")

    for number, message in enumerate(conversation["messages"]):
        with st.chat_message("user" if message["role"] == "customer" else "assistant"):
            st.write(message["text"])
            if message.get("can_rate"):
                show_thumbs(st, conversation, number, service.monitor)

    count = len(conversation["messages"])                    # makes the button keys unique
    for question in conversation.get("suggestions", []):
        st.button(question, key=f"suggestion-{count}-{question}", on_click=click, args=[question])
    if conversation.get("suggestions"):
        st.button(tickets.NONE_OF_THESE, key=f"none-{count}", on_click=click, args=[tickets.NONE_OF_THESE])

    if count == 0 or conversation.get("show_topics"):        # at the start, and after "hi" or "help"
        st.caption("Popular topics:")
        columns = st.columns(3)
        for position, (label, text) in enumerate(desk.rules.get("quick_buttons", {}).items()):
            columns[position % 3].button(label, key=f"quick-{count}-{position}", on_click=click, args=[text],
                                         use_container_width=True)

    if conversation["tickets"]:
        st.caption("Your tickets: " + ", ".join(conversation["tickets"]))


def show_thumbs(st, conversation, number, monitor):
    """Thumbs up/down under answer `number`. Every vote is saved in the events log."""
    message = conversation["messages"][number]
    key = f"vote-{conversation['id']}-{number}"
    if key not in st.session_state and message.get("vote") is not None:
        st.session_state[key] = message["vote"]              # keep the vote after visiting another page

    def save_vote():
        message["vote"] = st.session_state[key]              # 1 = thumbs up, 0 = thumbs down, None = taken back
        question = ""
        for earlier in conversation["messages"][:number]:
            if earlier["role"] == "customer":
                question = earlier["text"]                   # the last customer message before the answer
        monitor.record("feedback", {
            "message_id": f"{conversation['id']}-{number}",
            "helpful": None if message["vote"] is None else message["vote"] == 1,
            "question": question, "answer": mask_personal_data(message["text"])[:200],
        })

    st.feedback("thumbs", key=key, on_change=save_vote)


def show_monitoring_page(st):
    st.title("Knowledge-base monitoring")
    token = st.text_input("Access token", type="password",
                          help="Create one with: python src/main.py add-user --name dash --role viewer")
    choices = {"last 15 minutes": 15, "last 60 minutes": 60, "last 240 minutes": 240, "last 1440 minutes": 1440}
    chosen = st.selectbox("Time window", list(choices), index=1)
    minutes = choices[chosen]
    if not token:
        return
    settings = load_settings()
    pipeline = KnowledgeBasePipeline(settings)
    access = AccessControl(settings, pipeline.clock, pipeline.monitor)
    try:
        access.check(token, "view", "web-monitoring")
    except AccessDenied as error:
        st.error(f"Access denied: {error}")
        return

    status = pipeline.status()
    summary = pipeline.monitor.summary(minutes)
    chat = summary["chat"]
    columns = st.columns(4)
    columns[0].metric("Live version", status["live_version"] or "none")
    columns[1].metric("Requests", chat["requests"])
    columns[2].metric("p95 latency (ms)", chat["p95_latency_ms"] or 0)
    columns[3].metric("Avg confidence", f"{(chat['avg_confidence'] or 0):.0%}")
    columns = st.columns(4)
    columns[0].metric("Error rate", f"{chat['error_rate']:.1%}")
    columns[1].metric("Escalation rate", f"{chat['escalation_rate']:.1%}")
    columns[2].metric("Blocked (injection)", chat["blocked"])
    columns[3].metric("Denied access", summary["denied_access"])

    feedback = summary["feedback"]
    columns = st.columns(4)
    columns[0].metric("Customer votes", feedback["votes"])
    columns[1].metric("Helpful answers", "no votes" if feedback["votes"] == 0 else f"{feedback['helpful_rate']:.0%}")
    if feedback["not_helpful"]:
        st.subheader("Answers marked as not helpful")
        st.dataframe(feedback["not_helpful"])

    st.subheader("Pipeline")
    st.write(status)
    st.write({"updates": summary["updates"], "rollbacks": summary["rollbacks"],
              "health checks": summary["health_checks"]})
    st.subheader("Versions")
    st.dataframe(pipeline.versions())
    st.subheader("Recent alerts")
    st.dataframe(pipeline.monitor.recent_alerts(15) or [{"message": "no alerts"}])


def running_in_streamlit():
    if "streamlit" not in sys.modules:
        return False
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    return get_script_run_ctx(suppress_warning=True) is not None


if __name__ == "__main__":
    if running_in_streamlit():
        # Streamlit re-runs this file on every click. Importing it once as a
        # normal module keeps the cached chat service, and the errors it
        # raises, the same from one re-run to the next.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import main as app
        app.run_web_app()
    else:
        raise SystemExit(cli())
