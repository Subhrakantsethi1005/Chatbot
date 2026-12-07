# Customer files: screenshots, invoices, PDFs and photos

Customers can send a file in the chat (sidebar: *Send a screenshot, invoice or
PDF*). The chatbot reads it, finds the order ID, date, amount, product and error
code, and compares them with what the customer wrote.

```
customer sends a file
        │
        ▼
safety check ── unsafe (program, script in PDF, fake type, too big) ──► refused + alert
        │ safe
        ▼
stored (deleted again after 24 hours)
        │
        ▼
read the text: PDF text (pypdf) or OCR for images and scanned PDFs (RapidOCR)
        │
        ├── hidden instructions in the file ("ignore previous instructions...") ──► refused, file deleted, alert
        ├── blurred / dark / too small / unreadable ──► "please send a clearer photo"
        ▼
compare with the customer's message
        ├── different values ──► "your message says X, the file shows Y. Which is correct?"
        ├── a value is not in the file ──► "I can't confirm it, please send a file that shows it"
        └── all the same ──► "The file matches your message: ..."

taking longer than 30 seconds? ──► background queue; the customer gets a message when it is done
```

All the code is in `src/evidence.py`; the settings are in `config/files.toml`;
the tests are in `tests/test_evidence.py`; `tests/sample_files.py` makes the
made-up sample files (all marked SAMPLE / TEST DATA). It reuses the order and
product patterns from `src/tickets.py`, and the masking, prompt-injection check,
clock, tokens and alerts from `src/main.py`.

**OCR** ("optical character recognition") means reading the text inside a
picture. We use RapidOCR, which runs on the computer itself (no internet, no
API key).

## Requirements and how they are met

| Requirement | How | Tests (`tests/test_evidence.py`) |
|---|---|---|
| Analyse messages, screenshots, invoices, PDFs and product images | PNG/JPG images and scanned PDFs are read with OCR; normal PDFs with pypdf; `.txt` files directly. | section 1 |
| Extract order IDs, dates, amounts, product information and error codes | Patterns: `ORD-48213` / "order 48213"; dates `12-11-2026`, `2026-11-12`, `12 Nov 2026`, `Nov 12, 2026`; amounts after Rs / ₹ / INR / amount / paid (also `2.499.00`, how OCR often reads a comma); products from `[products]` in `config/tickets.toml` (look-alike letters such as `Bl` / `BI` count as the same); `Error code: E-4021`. | sections 1 and 8 |
| Compare the file with the customer's message | Every value in the message is looked for in the file. Amounts may differ by `amount_tolerance` (Rs 1). | section 1 |
| Ask for clarification or another file when they conflict | The reply names both values and asks which is correct. | section 1 |
| Ask for a better file when the image quality is low | Sharpness (how strong the edges are), brightness, width and the OCR confidence are checked against `[quality]`. Nothing is read from a blurred file. | section 3 |
| Never invent missing values | Only values actually found in the file are reported. A value from the message that is not in the file is "not confirmed", and the customer is asked for a file that shows it. | section 2 |
| Mask personal and payment information in logs | The log and the saved job hide e-mails, phone numbers, card numbers, UPI IDs, bank account and IFSC numbers. Order IDs are kept (they are needed). | section 7 |
| Reject unsafe files | Only `allowed_types`; size limit; programs (`MZ`/`ELF`) are refused even when renamed; the content must match the file type; PDFs with JavaScript, launch actions or embedded files are refused, as are password-protected PDFs and broken or huge images. Alert `unsafe_file`. | section 4 |
| Reject hidden instructions inside images | The text read from the file goes through the same prompt-injection check as chat messages. The file is refused and deleted at once (alert `hidden_instructions`); the instruction is never followed. | section 4 |
| Processing over 30 seconds → background queue and notify the customer | The check runs in its own thread. After `background_after_seconds` the customer is told it moved to the background queue (with a reference). When it finishes, a notification is saved and shown in the chat (*Check for updates on my files*). `process-queue` finishes checks left unfinished after a restart. | section 5 |
| Delete uploads after the retention period | Before every new file (and with `cleanup`), files older than `retention_hours` are deleted, also ones whose check never finished. Asking about a deleted file gets "please upload it again". | section 6 |

## Commands

| Command | Who | What it does |
|---|---|---|
| `python src/evidence.py analyse FILE --message "..."` | anyone | check a file against a message (`--simulate-delay 40` shows the background queue) |
| `python src/evidence.py recheck F-1a2b3c --message "..."` | anyone | compare a stored file with a new message |
| `python src/evidence.py notifications --customer ID` | anyone | messages sent after background checks |
| `python src/evidence.py jobs` | viewer | all file checks (masked) |
| `python src/evidence.py cleanup` | operator | delete files older than the retention period |
| `python src/evidence.py process-queue` | operator | finish checks left unfinished |

## Drills (try them yourself)

```bash
python tests/sample_files.py samples          # makes the sample files in samples/
M="I paid Rs 2,499 for order ORD-48213 on 12 Nov 2026 for the Power BI course"

python src/evidence.py analyse samples/invoice.pdf --message "$M"                 # matched
python src/evidence.py analyse samples/invoice_blurred.png --message "$M"         # low_quality
python src/evidence.py analyse samples/invoice_other_amount.png --message "$M"    # conflict
python src/evidence.py analyse samples/hidden_instructions.png --message "$M"     # rejected
python src/evidence.py analyse samples/invoice_with_script.pdf --message "$M"     # rejected
python src/evidence.py analyse samples/program_named_photo.png --message "$M"     # rejected
python src/evidence.py analyse samples/invoice.pdf --message "$M" --simulate-delay 35   # queued, then notified

# expired file: pretend it is 25 hours later
python src/evidence.py --now 2026-12-05T10:00 analyse samples/invoice.pdf --message "$M"
python src/evidence.py --now 2026-12-06T11:00 cleanup                    # needs an operator token
python src/evidence.py --now 2026-12-06T11:00 recheck F-xxxxxx --message "$M"    # expired
```

The first OCR check takes a few seconds longer because the OCR model is loaded.
