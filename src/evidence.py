"""Checking customer files: screenshots, invoices, PDFs, product photos (task 3).

A customer sends a file together with a message ("I was charged Rs 3,000 for
order ORD-48213"). The chatbot:

  1. Safety     refuses unsafe files: wrong type, content that does not match
                the file name, executables, PDFs with scripts, huge images.
  2. Reading    reads the text: OCR for images, pypdf for PDFs (OCR for scanned
                pages), plain text for .txt files.
  3. Quality    blurred, dark, tiny or unreadable images are not trusted: the
                customer is asked for a clearer file.
  4. Injection  instructions hidden inside a file ("ignore previous
                instructions...") make the file rejected.
  5. Details    order IDs, dates, amounts, products and error codes are read
                from the file and from the message, and compared. Conflicts or
                missing values are asked about; nothing is ever guessed.
  6. Timing     a check that takes longer than 30 seconds moves to a background
                queue; the customer is told and notified when it is done.
  7. Privacy    logs are masked; uploaded files are deleted after the
                retention period (24 hours).

Settings: config/files.toml. Data: kb_data/evidence/.

Commands:
  python src/evidence.py analyse invoice.png --message "I paid Rs 2,499 for order ORD-48213"
  python src/evidence.py recheck F-1a2b3c --message "..."    compare an earlier file again
  python src/evidence.py notifications                       messages for customers
  python src/evidence.py jobs                                all checks (viewer)
  python src/evidence.py cleanup                             delete expired files (operator)
  python src/evidence.py process-queue                       finish checks left unfinished (operator)
Add --now 2026-12-05T10:00 to pretend it is that time.

Sections in this file
   1. Settings            4. Reading details from text
   2. Is the file safe?   5. The evidence desk
   3. Reading the file    6. Web chat and command line
"""

import argparse
import io
import os
import re
import secrets
import sys
import threading
import time
import tomllib
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))      # so "import main" works from anywhere
import main  # noqa: E402
import tickets  # noqa: E402
from main import (  # noqa: E402
    AccessControl, AccessDenied, Clock, Monitor, SettingsError, append_to_log, clean_text,
    find_prompt_injection, from_text, load_settings, read_json, read_log, show, to_text, write_json,
)


# =============================================================================
# 1. Settings
# =============================================================================

RULES_FILE = main.PROJECT_FOLDER / "config" / "files.toml"


def load_file_rules(path=None):
    path = Path(path) if path else RULES_FILE
    try:
        with open(path, "rb") as file:
            rules = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise SettingsError(f"cannot read {path}: {error}") from None
    for section in ["files", "quality", "compare"]:
        if section not in rules:
            raise SettingsError(f"section [{section}] is missing in {path}")
    if rules["files"]["retention_hours"] <= 0 or rules["files"]["background_after_seconds"] <= 0:
        raise SettingsError("files: retention_hours and background_after_seconds must be above 0")
    return rules


# =============================================================================
# 2. Is the file safe?
# =============================================================================

class UnsafeFile(Exception):
    """The file is refused. The message says why, in words for the customer."""


# The first bytes of each file type. A file whose content does not start like
# this is not what its name says (for example a program renamed to .png).
FILE_SIGNATURES = {
    "png": b"\x89PNG\r\n\x1a\n",
    "jpg": b"\xff\xd8\xff",
    "jpeg": b"\xff\xd8\xff",
    "pdf": b"%PDF-",
}

# Things a PDF can contain that run code or open other files.
ACTIVE_PDF_PARTS = [b"/JavaScript", b"/JS", b"/Launch", b"/EmbeddedFile", b"/RichMedia", b"/XFA"]


def file_type(name):
    return Path(name).suffix.lower().lstrip(".")


def check_file_is_safe(name, data, rules):
    """Raise UnsafeFile if the file must be refused."""
    kind = file_type(name)
    limits = rules["files"]
    if kind not in limits["allowed_types"]:
        allowed = ", ".join(limits["allowed_types"]).upper()        # "PNG, JPG, JPEG, PDF, TXT"
        raise UnsafeFile(f"'.{kind}' files are not accepted. Please send a {allowed} file.")
    if not data:
        raise UnsafeFile("the file is empty")
    if len(data) > limits["max_size_mb"] * 1_000_000:
        raise UnsafeFile(f"the file is larger than {limits['max_size_mb']} MB")
    if data[:2] == b"MZ" or data[:4] == b"\x7fELF":
        raise UnsafeFile("the file is a program, not a document or image")

    if kind in FILE_SIGNATURES and not data.startswith(FILE_SIGNATURES[kind]):
        raise UnsafeFile(f"the file's content is not a real .{kind} file")
    if kind == "txt":
        if b"\x00" in data:
            raise UnsafeFile("the text file contains binary data")
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            raise UnsafeFile("the text file is not readable text (UTF-8)") from None
    if kind == "pdf":
        for part in ACTIVE_PDF_PARTS:
            if part in data:
                raise UnsafeFile(f"the PDF contains active content ({part.decode()}), which is not allowed")
        if b"/Encrypt" in data:
            raise UnsafeFile("the PDF is password-protected, so it cannot be checked")
    if kind in ["png", "jpg", "jpeg"]:
        try:
            with Image.open(io.BytesIO(data)) as image:
                width, height = image.size
                image.verify()                      # checks the image is not broken
        except Exception:
            raise UnsafeFile("the image is damaged and cannot be opened") from None
        if width * height > limits["max_pixels"]:
            raise UnsafeFile("the image is too large (too many pixels)")


# =============================================================================
# 3. Reading the file: OCR for images, pypdf for PDFs
# =============================================================================

_ocr_engine = None


def read_image_text(image):
    """OCR: returns (text, average confidence 0-1). The OCR model loads once."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR      # loaded only when needed
        _ocr_engine = RapidOCR()
    result, _ = _ocr_engine(np.asarray(image.convert("RGB")))
    if not result:
        return "", 0.0
    # Each line of the result is [position, text, confidence].
    lines = []
    confidences = []
    for line in result:
        lines.append(line[1])
        confidences.append(float(line[2]))
    average = sum(confidences) / len(confidences)
    return "\n".join(lines), average


def image_quality_problems(image, rules):
    """Reasons the image cannot be trusted (an empty list means it is fine)."""
    limits = rules["quality"]
    gray = np.asarray(image.convert("L"), dtype=float)
    problems = []
    if image.width < limits["min_width"]:
        problems.append(f"it is too small ({image.width} pixels wide)")
    if gray.mean() < limits["min_brightness"]:
        problems.append("it is too dark")
    # Sharpness: compare every pixel with its 4 neighbours (above, below, left,
    # right). Sharp text has big differences at the letter edges; a blurred
    # photo has almost none. `gray` is a table of numbers (rows x columns).
    centre = gray[1:-1, 1:-1]          # every pixel except the outer border
    above = gray[:-2, 1:-1]
    below = gray[2:, 1:-1]
    left = gray[1:-1, :-2]
    right = gray[1:-1, 2:]
    edges = above + below + left + right - 4 * centre
    sharpness = float(edges.var())     # how much the edge values vary: high = sharp
    if sharpness < limits["min_sharpness"]:
        problems.append(f"it is blurred (sharpness {sharpness:.0f}, needed {limits['min_sharpness']})")
    return problems, round(sharpness, 1)


def read_file(path, rules):
    """Read the text of a stored file. Returns a dict with the text and quality."""
    kind = file_type(path)
    result = {"text": "", "quality_problems": [], "ocr_confidence": None, "sharpness": None, "pages": None}
    if kind == "txt":
        result["text"] = Path(path).read_text(encoding="utf-8")
        return result

    if kind == "pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        result["pages"] = len(reader.pages)
        all_text = ""
        for page in reader.pages:
            all_text += (page.extract_text() or "") + "\n"
        if len(all_text.strip()) >= rules["quality"]["min_characters"]:
            result["text"] = all_text.strip()
            return result
        # A scanned PDF: its pages are pictures, so read them with OCR.
        images = []
        for page in reader.pages:
            for picture in page.images:
                images.append(picture.image)
        if not images:
            result["quality_problems"].append("the PDF has no readable text")
            return result
    else:
        with Image.open(path) as picture:
            images = [picture.copy()]           # a copy, so the file is closed and can be deleted later

    texts, confidences = [], []
    for image in images:
        problems, sharpness = image_quality_problems(image, rules)
        result["quality_problems"] += problems
        result["sharpness"] = sharpness
        text, confidence = read_image_text(image)
        texts.append(text)
        confidences.append(confidence)
    result["text"] = "\n".join(texts)
    result["ocr_confidence"] = round(sum(confidences) / len(confidences), 2)
    if result["ocr_confidence"] < rules["quality"]["min_ocr_confidence"]:
        result["quality_problems"].append(f"the text could not be read reliably "
                                          f"(confidence {result['ocr_confidence']:.0%})")
    if len(result["text"].strip()) < rules["quality"]["min_characters"] and not result["quality_problems"]:
        result["quality_problems"].append("no readable text was found in it")
    return result


# =============================================================================
# 4. Reading details from text: order IDs, dates, amounts, products, error codes
# =============================================================================

MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9,
          "oct": 10, "nov": 11, "dec": 12}
MONTH = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
DATE_PATTERNS = [
    ("dmy", r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})\b"),                     # 12-11-2026 (Indian order)
    ("ymd", r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"),                              # 2026-11-12
    ("d_mon_y", r"\b(\d{1,2})(?:st|nd|rd|th)?\s+" + MONTH + r",?\s+(\d{4})\b"),   # 12 Nov 2026
    ("mon_d_y", r"\b" + MONTH + r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b"),   # Nov 12, 2026
]
MONEY_WORDS = r"(?:rs\.?|inr|₹|amount|total|paid|pay|charged|price|cost|debited|deducted|refund)"
AMOUNT_PATTERNS = [
    MONEY_WORDS + r"\s*(?:of|is|was|:|-)?\s*(?:rs\.?|inr|₹)?\s*(\d[\d,.]*\d|\d)",
    r"(\d[\d,.]*\d|\d)\s*(?:rs|rupees|inr|/-)",
]
ERROR_PATTERN = r"\b(?:error|err)\s*(?:code|no\.?|number)?\s*[:#-]?\s*([A-Z0-9][A-Z0-9_-]{2,})"

FIELD_NAMES = {"order_id": "order ID", "amount": "amount", "date": "date", "product": "product",
               "error_code": "error code"}


def parse_amount(text):
    """'2,499.00', '2.499.00' (OCR) or '2499' -> 2499.0. The last separator is the
    decimal point only when exactly two digits follow it."""
    last = max(text.rfind(","), text.rfind("."))      # position of the last , or . (-1 if none)
    digits_after = len(text) - last - 1
    if last >= 0 and digits_after == 2:
        whole = text[:last]
        decimals = text[last + 1:]
    else:
        whole = text
        decimals = "0"
    digits = whole.replace(",", "").replace(".", "")
    if not digits:
        return None
    return float(digits + "." + decimals)


def has_digit(text):
    return re.search(r"\d", text) is not None


def find_dates(text):
    found = []
    lower = text.lower()
    for style, pattern in DATE_PATTERNS:
        for match in re.finditer(pattern, lower):
            parts = match.groups()
            try:
                if style == "dmy":
                    value = date(int(parts[2]), int(parts[1]), int(parts[0]))
                elif style == "ymd":
                    value = date(int(parts[0]), int(parts[1]), int(parts[2]))
                elif style == "d_mon_y":
                    value = date(int(parts[2]), MONTHS[parts[1][:3]], int(parts[0]))
                else:
                    value = date(int(parts[2]), MONTHS[parts[0][:3]], int(parts[1]))
            except ValueError:
                continue              # not a real date, e.g. 31-02-2026
            if value.isoformat() not in found:
                found.append(value.isoformat())
    return found


def find_amounts(text):
    found = []
    for pattern in AMOUNT_PATTERNS:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            number = match.group(1)
            value = parse_amount(number)
            if value is None or value <= 0 or value >= 10_000_000:
                continue
            # Long numbers next to money words are order or phone numbers, not amounts.
            digit_count = len(re.sub(r"\D", "", number))
            if digit_count > 9:
                continue
            if value not in found:
                found.append(value)
    return found


def find_error_codes(text):
    codes = []
    for match in re.finditer(ERROR_PATTERN, text, re.IGNORECASE):
        code = match.group(1).upper()
        if has_digit(code) and code not in codes:
            codes.append(code)
    return codes


def find_order_ids(text):
    ids = []
    for pattern in tickets.ORDER_PATTERNS:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            code = match.group(1).upper().replace(" ", "-").replace("#", "-")
            if has_digit(code) and code not in ids:
                ids.append(code)
    return ids


def same_looking_letters(text):
    """The text reader often mixes up letters that look alike (I, l, 1 and O, 0).
    Make them the same letter so "Power Bl" still matches "Power BI"."""
    return text.lower().translate(str.maketrans("l1|0", "iiio"))


def find_product_in_file(text, ticket_rules):
    product = tickets.find_product(text, ticket_rules)
    if product:
        return product
    loose_text = same_looking_letters(text)
    for name, words in ticket_rules["products"].items():
        for word in words:
            if tickets.contains_word(loose_text, same_looking_letters(word)):
                return name
    return None


def read_details(text, ticket_rules):
    """Every order ID, date, amount, product and error code in the text."""
    product = find_product_in_file(text, ticket_rules)
    return {
        "order_id": find_order_ids(text),
        "amount": find_amounts(text),
        "date": find_dates(text),
        "product": [product] if product else [],
        "error_code": find_error_codes(text),
    }


def same_value(field, said, found, rules):
    if field == "amount":
        return abs(said - found) <= rules["compare"]["amount_tolerance"]
    if field == "order_id":
        return tickets.same_order(said, found)
    return said == found


def show_value(field, value):
    if field == "amount":
        return f"Rs {value:,.2f}"
    if field == "date":
        return datetime.fromisoformat(value).strftime("%d %b %Y")
    return str(value)


def show_values(field, values):
    """Several values, e.g. 'Rs 2,499.00 / Rs 3,000.00'."""
    texts = []
    for value in values:
        texts.append(show_value(field, value))
    return " / ".join(texts)


def compare_details(said, found, rules):
    """Compare what the customer wrote with what is in the file.

    Returns matches, conflicts, values mentioned but not in the file, and values
    only in the file. Nothing is ever filled in that is in neither."""
    result = {"matches": {}, "conflicts": {}, "not_in_file": [], "only_in_file": {}}
    for field in FIELD_NAMES:
        if said[field] and found[field]:
            value = said[field][0]
            matched = False
            for other in found[field]:
                if same_value(field, value, other, rules):
                    matched = True
            if matched:
                result["matches"][field] = value
            else:
                result["conflicts"][field] = {"message": value, "file": found[field]}
        elif said[field]:
            result["not_in_file"].append(field)
        elif found[field]:
            result["only_in_file"][field] = found[field]
    return result


# Payment details masked in logs, on top of main.py's masking (card, phone, e-mail...).
PAYMENT_PATTERNS = [
    ("UPI", r"\b[\w.-]{2,}@(?:ok[a-z]+|ybl|paytm|upi|ibl|axl|apl|ptyes|ptsbi)\b"),
    ("IFSC", r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
    ("ACCOUNT", r"(?i)\b(?:account|a/c|acct)\s*(?:no\.?|number)?\s*[:#-]?\s*\d{9,18}\b"),
]


def mask_for_log(text):
    text = tickets.mask_for_ticket(text)
    for label, pattern in PAYMENT_PATTERNS:
        text = re.sub(pattern, f"[{label}]", text)
    return text


# =============================================================================
# 5. The evidence desk
# =============================================================================

class EvidenceDesk:
    """Receives customer files, checks them and remembers the results."""

    def __init__(self, settings, rules_file=None, ticket_rules_file=None, clock=None):
        self.settings = settings
        self.rules_file = rules_file
        self.rules = load_file_rules(rules_file)
        self.ticket_rules = tickets.load_rules(ticket_rules_file)
        self.clock = clock if clock is not None else Clock()
        self.folder = settings["paths"]["data_folder"] / "evidence"
        self.uploads = self.folder / "uploads"
        self.jobs = self.folder / "jobs"
        self.log_file = self.folder / "evidence_log.jsonl"
        self.notifications_file = self.folder / "notifications.jsonl"
        self.monitor = Monitor(settings, self.clock)
        # A "thread" is a helper that does work at the same time as the main
        # program. Each file is checked by its own helper, so a slow file does
        # not freeze the chat. The "lock" makes sure two of them never change
        # the same job file at the same moment (only one may hold the lock).
        self.lock = threading.Lock()
        self.threads = {}                    # job id -> the helper checking that file

    # ----- jobs ---------------------------------------------------------------

    def job_file(self, job_id):
        return self.jobs / f"{job_id}.json"

    def load_job(self, job_id):
        job = read_json(self.job_file(job_id))
        if job is None:
            raise SettingsError(f"there is no file check {job_id}")
        return job

    def save_job(self, job):
        write_json(self.job_file(job["id"]), job)

    def log(self, job, event, detail=""):
        append_to_log(self.log_file, {"time": to_text(self.clock.now()), "job": job["id"], "event": event,
                                      "customer": mask_for_log(job["customer"]), "detail": mask_for_log(detail)})

    # ----- receiving a file ---------------------------------------------------

    def submit(self, name, data, message="", customer="customer", extra_delay=0):
        """A customer sends a file. Returns {"status", "job", "reply"}.

        `extra_delay` makes the check slower; drills use it to show the
        background queue."""
        self.rules = load_file_rules(self.rules_file)
        self.cleanup()
        now = self.clock.now()
        job = {"id": "F-" + secrets.token_hex(3), "customer": customer, "file_name": Path(name).name,
               "file_type": file_type(name), "uploaded": to_text(now), "message": mask_for_log(message),
               "status": "checking", "stored_file": None, "deleted": None, "background": False}
        try:
            check_file_is_safe(name, data, self.rules)
        except UnsafeFile as problem:
            job["status"] = "rejected"
            job["reply"] = f"I can't accept this file: {problem}."
            self.save_job(job)
            self.log(job, "rejected", str(problem))
            self.monitor.raise_alert("unsafe_file", "warning", f"{job['id']}: {problem}")
            return {"status": "rejected", "job": job["id"], "reply": job["reply"]}

        self.uploads.mkdir(parents=True, exist_ok=True)
        stored = self.uploads / f"{job['id']}.{job['file_type']}"
        stored.write_bytes(data)
        job["stored_file"] = str(stored)
        self.save_job(job)
        self.log(job, "received", f"{job['file_type']} file, {len(data)} bytes")
        return self.run_with_time_limit(job["id"], message, extra_delay)

    def run_with_time_limit(self, job_id, message, extra_delay=0):
        """Check the file with a helper thread. If it is not done within the time
        limit (30 seconds), the customer is told it moved to the background queue."""
        # Step 1: start a helper that runs self.check_job(job_id, message, extra_delay).
        #         daemon=True means the helper stops when the program stops.
        thread = threading.Thread(target=self.check_job, args=(job_id, message, extra_delay), daemon=True)
        self.threads[job_id] = thread
        thread.start()
        # Step 2: wait for the helper, but at most the time limit.
        thread.join(timeout=self.rules["files"]["background_after_seconds"])
        # Step 3: look at the job. If the helper is still working, tell the
        #         customer; the helper keeps going and leaves a notification.
        with self.lock:
            job = self.load_job(job_id)
            if job["status"] == "checking":                 # still running
                job["background"] = True
                job["status"] = "queued"
                self.save_job(job)
                self.log(job, "moved_to_background",
                         f"not finished within {self.rules['files']['background_after_seconds']} seconds")
                reply = (f"Your file is taking longer than usual to check, so I moved it to our background "
                         f"queue (reference {job_id}). I will send you a message here as soon as it is done.")
                return {"status": "queued", "job": job_id, "reply": reply}
        return {"status": job["status"], "job": job_id, "reply": job["reply"]}

    def check_job(self, job_id, message, extra_delay=0):
        """Read, check and compare one file. Runs in its own thread."""
        try:
            if extra_delay:
                time.sleep(extra_delay)
            job = self.load_job(job_id)
            status, reply, details = self.analyse(job, message)
        except Exception as error:                          # never leave a customer waiting forever
            status, reply, details = ("failed", "Sorry, I could not check this file. Please try again or send "
                                                "another file.", {"error": str(error)})
        with self.lock:                                     # only one helper changes the job at a time
            job = self.load_job(job_id)
            job["status"] = status
            job["reply"] = reply
            job["details"] = details
            job["finished"] = to_text(self.clock.now())
            self.save_job(job)
            self.log(job, status, reply)
            if job["background"]:
                append_to_log(self.notifications_file, {"time": to_text(self.clock.now()), "job": job_id,
                                                        "customer": job["customer"], "message": reply})

    def analyse(self, job, message):
        """Returns (status, reply, details). Statuses: matched, conflict,
        needs_details, low_quality, rejected."""
        stored = Path(job["stored_file"])
        content = read_file(stored, self.rules)
        text = clean_text(content["text"])

        hidden = find_prompt_injection(text)
        if hidden:
            self.delete_file(job, "hidden instructions")
            self.monitor.raise_alert("hidden_instructions", "warning", f"{job['id']}: file contains '{hidden}'")
            return ("rejected", "I can't accept this file: it contains hidden instructions aimed at the "
                                "chatbot. Please send the original invoice or screenshot.", {"hidden": hidden})

        details = {"quality": content["quality_problems"], "ocr_confidence": content["ocr_confidence"],
                   "sharpness": content["sharpness"]}
        if content["quality_problems"]:
            reply = (f"I can't read this file reliably: {'; '.join(content['quality_problems'])}. "
                     f"Please send a clearer photo (good light, not zoomed in) or the PDF invoice.")
            return "low_quality", reply, details

        said = read_details(clean_text(message), self.ticket_rules)
        found = read_details(text, self.ticket_rules)
        comparison = compare_details(said, found, self.rules)
        details.update({"from_message": said, "from_file": found, "comparison": comparison})
        return self.reply_for(comparison, found)

    def reply_for(self, comparison, found):
        details = {"comparison": comparison, "from_file": found}
        found_anything = False
        for values in found.values():
            if values:
                found_anything = True
        if not found_anything:
            return ("needs_details", "I couldn't find an order ID, date, amount, product or error code in this "
                                     "file. Could you type the details, or send another file?", details)

        if comparison["conflicts"]:
            parts = []
            for field, values in comparison["conflicts"].items():
                said = show_value(field, values["message"])
                in_file = show_values(field, values["file"])
                parts.append(f"your message says {FIELD_NAMES[field]} {said}, but the file shows {in_file}")
            return ("conflict", "The file does not match your message: " + "; ".join(parts) +
                    ". Which is correct? If the file is wrong, please send the right one.", details)

        lines = []
        if comparison["matches"]:
            parts = []
            for field, value in comparison["matches"].items():
                parts.append(f"{FIELD_NAMES[field]} {show_value(field, value)}")
            lines.append("The file matches your message: " + ", ".join(parts) + ".")
        if comparison["only_in_file"]:
            parts = []
            for field, values in comparison["only_in_file"].items():
                parts.append(f"{FIELD_NAMES[field]} {show_values(field, values)}")
            lines.append("I also found " + ", ".join(parts) + ".")
        if comparison["not_in_file"]:
            names = []
            for field in comparison["not_in_file"]:
                names.append(FIELD_NAMES[field])
            missing = ", ".join(names)
            lines.append(f"I could not find the {missing} you mentioned in the file, so I can't confirm it. "
                         f"Could you send a file that shows it?")
            return "needs_details", " ".join(lines), details
        return "matched", " ".join(lines), details

    def recheck(self, job_id, message):
        """Compare an earlier file with a new message (if it was not deleted yet)."""
        self.rules = load_file_rules(self.rules_file)
        self.cleanup()
        job = self.load_job(job_id)
        if job["deleted"]:
            return {"status": "expired", "job": job_id,
                    "reply": f"The file you sent ({job['file_name']}) was deleted after "
                             f"{self.rules['files']['retention_hours']} hours, as our privacy rules require. "
                             f"Please upload it again."}
        if not job["stored_file"]:
            return {"status": job["status"], "job": job_id, "reply": job.get("reply", "")}
        job["status"] = "checking"
        job["background"] = False
        self.save_job(job)
        return self.run_with_time_limit(job_id, message)

    # ----- retention and the queue --------------------------------------------

    def delete_file(self, job, reason):
        if job["stored_file"] and Path(job["stored_file"]).exists():
            Path(job["stored_file"]).unlink()
        job["deleted"] = to_text(self.clock.now())
        job["stored_file"] = None
        self.save_job(job)
        self.log(job, "file_deleted", reason)

    def all_jobs(self):
        jobs = []
        if not self.jobs.exists():
            return jobs
        for path in sorted(self.jobs.glob("*.json")):
            jobs.append(read_json(path))
        return jobs

    def cleanup(self):
        """Delete uploaded files older than the retention period."""
        now = self.clock.now()
        limit = timedelta(hours=self.rules["files"]["retention_hours"])
        deleted = []
        for job in self.all_jobs():
            if not job["stored_file"] or self.is_running(job["id"]):
                continue
            if now - from_text(job["uploaded"]) >= limit:
                if job["status"] in ["checking", "queued"]:       # never finished (the program stopped)
                    job["status"] = "expired"
                    job["reply"] = "Your file was deleted before its check finished. Please upload it again."
                    append_to_log(self.notifications_file, {"time": to_text(now), "job": job["id"],
                                                            "customer": job["customer"], "message": job["reply"]})
                self.delete_file(job, f"retention period of {self.rules['files']['retention_hours']} hours ended")
                deleted.append(job["id"])
        return deleted

    def is_running(self, job_id):
        """Is a helper thread still checking this file right now?"""
        if job_id not in self.threads:
            return False
        return self.threads[job_id].is_alive()

    def process_queue(self):
        """Finish checks that were left unfinished (for example after a restart)."""
        finished = []
        for job in self.all_jobs():
            if job["status"] in ["checking", "queued"] and job["stored_file"] and not self.is_running(job["id"]):
                with self.lock:
                    job["background"] = True
                    self.save_job(job)
                self.check_job(job["id"], job["message"])
                finished.append(job["id"])
        return finished

    def wait_for_background(self):
        """Wait until every helper thread has finished (used by the command line)."""
        for thread in list(self.threads.values()):
            thread.join()

    def notifications(self, customer=None):
        """Messages sent after background checks; all of them, or one customer's."""
        notes = []
        for note in read_log(self.notifications_file):
            if customer is None or note["customer"] == customer:
                notes.append(note)
        return notes

    def job_rows(self):
        rows = []
        for job in self.all_jobs():
            rows.append({"id": job["id"], "customer": mask_for_log(job["customer"]), "file": job["file_type"],
                         "uploaded": job["uploaded"], "status": job["status"], "background": job["background"],
                         "deleted": job["deleted"]})
        return rows


# =============================================================================
# 6. Web chat and command line
# =============================================================================

def customer_file(conversation, name, data, desk):
    """The customer sends a file in the web chat. It is compared with their
    last message. Returns the chatbot's reply."""
    last_message = ""
    for message in conversation["messages"]:
        if message["role"] == "customer":
            last_message = message.get("raw", message["text"])     # "raw" is the unmasked text
    result = desk.submit(name, data, last_message, customer=conversation["id"])
    if result["status"] == "queued":
        if "waiting_files" not in conversation:
            conversation["waiting_files"] = []
        conversation["waiting_files"].append(result["job"])
    conversation["messages"].append({"role": "customer", "text": f"[sent a file: {Path(name).name}]",
                                     "time": to_text(desk.clock.now())})
    conversation["messages"].append({"role": "bot", "text": result["reply"], "time": to_text(desk.clock.now())})
    return result["reply"]


def collect_notifications(conversation, desk):
    """Show the result of background checks that have finished."""
    for job_id in list(conversation.get("waiting_files", [])):
        job = desk.load_job(job_id)
        if job["status"] not in ["checking", "queued"]:
            conversation["waiting_files"].remove(job_id)
            conversation["messages"].append({"role": "bot", "text": f"Update on your file ({job_id}): {job['reply']}",
                                             "time": to_text(desk.clock.now())})


COMMAND_PERMISSIONS = {"jobs": "view", "cleanup": "update", "process-queue": "update"}


def build_parser():
    parser = argparse.ArgumentParser(prog="python src/evidence.py", description="Check customer files.")
    parser.add_argument("--config", help="main settings file (default: config/pipeline.toml)")
    parser.add_argument("--rules", help="file settings (default: config/files.toml)")
    parser.add_argument("--token", help="your access token (default: the KB_TOKEN environment variable)")
    parser.add_argument("--now", help="pretend it is this time, e.g. 2026-12-05T10:00")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("analyse", help="check a customer's file against their message")
    command.add_argument("file")
    command.add_argument("--message", default="", help="what the customer wrote")
    command.add_argument("--customer", default="customer")
    command.add_argument("--simulate-delay", type=float, default=0, help="seconds of extra delay (drills)")
    command = commands.add_parser("recheck", help="compare an earlier file with a new message")
    command.add_argument("job")
    command.add_argument("--message", default="")
    command = commands.add_parser("notifications", help="messages sent to customers after background checks")
    command.add_argument("--customer")
    commands.add_parser("jobs", help="all file checks (viewer)")
    commands.add_parser("cleanup", help="delete files older than the retention period (operator)")
    commands.add_parser("process-queue", help="finish checks left unfinished (operator)")
    return parser


def show_and_wait(desk, result):
    """Print the reply. If the check moved to the background, the command waits
    for it and prints the message the customer is sent."""
    show(result)
    if result["status"] == "queued":
        desk.wait_for_background()
        customer = desk.load_job(result["job"])["customer"]
        show({"notification": desk.notifications(customer)[-1]})


def cli(arguments=None):
    args = build_parser().parse_args(arguments)
    token = args.token or os.environ.get("KB_TOKEN")
    try:
        settings = load_settings(args.config)
        clock = Clock(datetime.fromisoformat(args.now).replace(tzinfo=None)) if args.now else Clock()
        desk = EvidenceDesk(settings, args.rules, clock=clock)
        if args.command == "analyse":
            path = Path(args.file)
            data = path.read_bytes() if path.is_file() else b""
            show_and_wait(desk, desk.submit(path.name, data, args.message, args.customer, args.simulate_delay))
            return main.EXIT_OK
        if args.command == "recheck":
            show_and_wait(desk, desk.recheck(args.job, args.message))
            return main.EXIT_OK
        if args.command == "notifications":
            show(desk.notifications(args.customer))
            return main.EXIT_OK
        access = AccessControl(settings, clock, desk.monitor)
        access.check(token, COMMAND_PERMISSIONS[args.command], "cli")
        if args.command == "jobs":
            show(desk.job_rows())
        elif args.command == "cleanup":
            show({"deleted": desk.cleanup()})
        elif args.command == "process-queue":
            show({"finished": desk.process_queue()})
        return main.EXIT_OK
    except AccessDenied as error:
        print(f"Access denied: {error}", file=sys.stderr)
        return main.EXIT_DENIED
    except (SettingsError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return main.EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(cli())
