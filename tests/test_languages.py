"""Tests for src/languages.py (task 6: Hindi, Odia and Bengali, with sessions).
One section per requirement. Run with:  python -m pytest"""

import shutil
from datetime import datetime

import pytest

import languages
import main
import tickets
from languages import LanguageDesk, detect_language, find_details, find_intents, load_language_rules
from main import AccessControl
from test_main import Project, PROJECT_FOLDER

START = datetime(2026, 12, 5, 10, 0)


def english_answer(question):
    """Stands in for the FAQ and the documents."""
    return f"[answer to: {question}]"


class Chats:
    """A throw-away project with the real language settings and a simulated clock."""

    def __init__(self, folder):
        self.project = Project(folder)
        self.rules_file = folder / "config" / "languages.toml"
        shutil.copy(PROJECT_FOLDER / "config" / "languages.toml", self.rules_file)
        self.clock = self.project.clock
        self.clock.set(START)
        self.desk = LanguageDesk(self.project.settings, self.rules_file, clock=self.clock)

    def say(self, customer, text, minutes_later=1, answer=english_answer):
        self.clock.advance(minutes=minutes_later)
        return self.desk.reply(customer, text, answer)

    def change_rules(self, old, new):
        text = self.rules_file.read_text(encoding="utf-8")
        assert old in text
        self.rules_file.write_text(text.replace(old, new), encoding="utf-8")


@pytest.fixture
def chats(tmp_path):
    return Chats(tmp_path)


@pytest.fixture
def rules():
    return load_language_rules()


# =============================================================================
# 1. Hindi, Odia and Bengali (and English), in their scripts and in English letters
# =============================================================================

@pytest.mark.parametrize("text, language", [
    ("When will I get my certificate?", "en"),
    ("मेरा सर्टिफिकेट कब मिलेगा?", "hi"),
    ("ମୋ ସାର୍ଟିଫିକେଟ କେବେ ମିଳିବ?", "or"),
    ("আমার রিফান্ড কবে পাবো?", "bn"),
    ("mera refund kab milega?", "hi"),                  # Hindi in English letters (Hinglish)
    ("mora certificate kebe milibani", "or"),           # Odia in English letters
    ("amar taka ferot chai", "bn"),                      # Bengali in English letters
])
def test_language_is_recognised(rules, text, language):
    found, confidence, _ = detect_language(text, rules)
    assert found == language and confidence >= 0.6


def test_mixed_message_gets_the_main_language(rules):
    language, confidence, mixed = detect_language("my payment failed aur video bhi nahi chal raha", rules)
    assert language == "hi" and mixed
    language, _, mixed = detect_language("please send my certificate jaldi", rules)
    assert language == "en" and mixed


def test_reply_is_in_the_customer_language(chats):
    assert chats.say("a", "नमस्ते")["reply"] == "नमस्ते! मैं आपकी क्या मदद कर सकता हूँ?"
    assert chats.say("b", "ନମସ୍କାର")["reply"] == "ନମସ୍କାର! ମୁଁ ଆପଣଙ୍କୁ କିପରି ସାହାଯ୍ୟ କରିପାରିବି?"
    assert chats.say("c", "নমস্কার")["reply"] == "নমস্কার! আমি আপনাকে কীভাবে সাহায্য করতে পারি?"
    assert chats.say("d", "Hello")["reply"] == "Hello! How can I help you?"


def test_switching_language_within_a_conversation(chats):
    assert chats.say("ravi", "mera refund kab milega?")["language"] == "hi"
    switched = chats.say("ravi", "আমার সার্টিফিকেট কবে পাবো?")
    assert switched["language"] == "bn" and switched["reply"].startswith("এই যে উত্তর")
    assert chats.say("ravi", "ORD-48213")["language"] == "bn"        # no words: stays in Bengali


def test_policy_answers_stay_in_english(chats):
    reply = chats.say("ravi", "मेरा रिफंड कब मिलेगा?")["reply"]
    assert reply.startswith("यह रहा जवाब (हमारी नीतियाँ अंग्रेज़ी में हैं")
    assert "[answer to: How many days do I have to ask for a refund?]" in reply


# =============================================================================
# 2. Names, order IDs, dates and product codes are kept exactly
# =============================================================================

def test_details_are_kept_exactly_as_written():
    details = find_details("Mera naam Subhrakant hai, order ORD-48213, date 12-11-2026, course PBI-101")
    assert details == {"order_ids": ["ORD-48213"], "name": "Subhrakant", "dates": ["12-11-2026"],
                       "product_codes": ["PBI-101"]}
    assert find_details("আমার নাম সুব্রত")["name"] == "সুব্রত"
    assert find_details("my name is ravi")["name"] == "ravi"                   # not changed to "Ravi"
    assert find_details("I am fed up")["name"] is None


def test_details_appear_unchanged_in_replies(chats):
    assert "Subhrakant" in chats.say("s", "Namaste, mera naam Subhrakant hai")["reply"]
    reply = chats.say("s", "mera order ORD-48213 ka status kya hai")["reply"]
    assert "ORD-48213" in reply and reply.startswith("मैंने आपका ऑर्डर ORD-48213")
    memory = chats.desk.load("s")["session"]["memory"]
    assert memory["name"] == "Subhrakant" and memory["order_id"] == "ORD-48213"


# =============================================================================
# 3. Context of at least 10 messages; separate sessions
# =============================================================================

def test_order_from_the_first_message_is_used_ten_messages_later(chats):
    chats.say("ravi", "mera order ORD-48213 hai")
    for _ in range(9):
        chats.say("ravi", "certificate kab milega?")
    assert "ORD-48213" in chats.say("ravi", "uska status batao")["reply"]


def test_session_keeps_the_last_12_messages(chats):
    for number in range(8):
        chats.say("ravi", f"certificate kab milega? {number}")
    messages = chats.desk.load("ravi")["session"]["messages"]
    assert len(messages) == 12                                        # 6 customer + 6 bot messages
    assert messages[0]["text"].endswith("2")                          # the oldest ones were dropped


def test_simultaneous_sessions_are_kept_apart(chats):
    chats.say("ravi", "mera order ORD-48213 hai")
    chats.say("mina", "ମୋ ଅର୍ଡର ORD-90001")
    ravi = chats.say("ravi", "uska status?")
    mina = chats.say("mina", "ସ୍ଥିତି?")
    assert "ORD-48213" in ravi["reply"] and "ORD-90001" not in ravi["reply"]
    assert "ORD-90001" in mina["reply"] and mina["language"] == "or"
    assert ravi["session"] != mina["session"]


# =============================================================================
# 4. Low confidence: ask
# =============================================================================

def test_unsure_language_asks_which_language(chats):
    result = chats.say("x", "kebe milega")                   # Odia "kebe" + Hindi "milega"
    assert result["confidence"] < 0.6
    assert result["reply"].startswith("Sorry, I'm not sure which language")
    assert "हिन्दी" in result["reply"] and "ଓଡ଼ିଆ" in result["reply"] and "বাংলা" in result["reply"]
    assert chats.say("y", "😀")["reply"].startswith("Sorry, I'm not sure which language")


def test_unclear_request_asks_what_it_is_about(chats):
    reply = chats.say("x", "मुझे आपकी मदद चाहिए, कुछ समझ नहीं आ रहा है")["reply"]
    assert reply.startswith("माफ़ कीजिए, मैं समझ नहीं पाया")


def test_ambiguous_follow_up_is_checked_first(chats):
    chats.say("ravi", "mera refund kab milega?")
    reply = chats.say("ravi", "kab tak?")["reply"]
    assert reply == "क्या आप अपने रिफंड के बारे में पूछ रहे हैं?"
    assert "[answer to: How many days" in chats.say("ravi", "haan")["reply"]


# =============================================================================
# 5. Spelling mistakes, transliteration, several requests, corrections
# =============================================================================

@pytest.mark.parametrize("text, intent", [
    ("Mera refnd abhi tak nahi aaya", "refund"),
    ("please send my certficate", "certificate"),
    ("my paymnet failed", "payment"),
    ("paisa wapas chahiye", "refund"),                      # transliterated
    ("amar taka ferot chai", "refund"),
])
def test_spelling_mistakes_and_transliteration(rules, text, intent):
    assert find_intents(text, rules) == [intent]


def test_several_requests_in_one_message(chats):
    result = chats.say("ravi", "certificate aur video dono ka problem hai")
    assert result["intents"] == ["certificate", "video"]
    assert "How do I get my course certificate?" in result["reply"]
    assert "My video does not play" in result["reply"]


def test_corrected_order_id(chats):
    chats.say("ravi", "mera order ORD-48213 hai")
    reply = chats.say("ravi", "galti ho gayi, mera order ORD-55555 hai")["reply"]
    assert reply == "धन्यवाद, मैंने आपका ऑर्डर आईडी सुधारकर ORD-55555 कर दिया है।"
    assert chats.desk.load("ravi")["session"]["memory"]["order_id"] == "ORD-55555"
    english = chats.say("sam", "My order is ORD-11111")
    english = chats.say("sam", "Sorry, my order is ORD-22222 not ORD-11111")
    assert english["reply"] == "Thanks, I have corrected your order ID to ORD-22222."


# =============================================================================
# 6. Sessions: 30 minutes of inactivity, restore within 24 hours (simulated time)
# =============================================================================

def test_session_continues_within_30_minutes(chats):
    first = chats.say("ravi", "mera order ORD-48213 hai")
    later = chats.say("ravi", "uska status?", minutes_later=29)
    assert later["session"] == first["session"] and "ORD-48213" in later["reply"]


def test_return_within_24_hours_restores_the_summary(chats):
    first = chats.say("ravi", "mera refund kab milega? order ORD-48213")
    back = chats.say("ravi", "मेरा सर्टिफिकेट कब मिलेगा?", minutes_later=40)
    assert back["session"] != first["session"]
    assert back["reply"].startswith("फिर से स्वागत है! पिछली बार हमने इस बारे में बात की थी: रिफंड, ORD-48213")
    assert "ORD-48213" in chats.say("ravi", "uska status?")["reply"]          # the details came back


def test_return_after_24_hours_starts_fresh(chats):
    chats.say("mina", "ମୋ ଅର୍ଡର ORD-90001")
    back = chats.say("mina", "ନମସ୍କାର", minutes_later=2 * 24 * 60)
    assert back["reply"] == "ନମସ୍କାର! ମୁଁ ଆପଣଙ୍କୁ କିପରି ସାହାଯ୍ୟ କରିପାରିବି?"
    assert chats.desk.load("mina")["session"]["memory"]["order_id"] is None


def test_idle_sessions_are_ended_by_the_check(chats):
    chats.say("ravi", "mera order ORD-48213 hai")
    chats.clock.advance(minutes=20)
    assert chats.desk.end_idle_sessions() == []
    chats.clock.advance(minutes=15)
    assert chats.desk.end_idle_sessions() == ["ravi"]
    record = chats.desk.load("ravi")
    assert record["session"] is None and record["previous"]["ended"] == "2026-12-05T10:31:00"


# =============================================================================
# 7. Languages, thresholds and timings come from the settings
# =============================================================================

def test_inactivity_time_is_configurable(chats):
    chats.change_rules("inactivity_minutes = 30", "inactivity_minutes = 5")
    first = chats.say("ravi", "mera order ORD-48213 hai")
    assert chats.say("ravi", "uska status?", minutes_later=6)["session"] != first["session"]


def test_a_language_can_be_switched_off(chats):
    chats.change_rules('enabled = ["en", "hi", "or", "bn"]', 'enabled = ["en", "hi", "bn"]')
    reply = chats.say("mina", "ନମସ୍କାର")["reply"]
    assert reply.startswith("Sorry, I'm not sure which language") and "ଓଡ଼ିଆ" not in reply


def test_context_must_be_at_least_10_messages(chats):
    chats.change_rules("context_messages = 12", "context_messages = 4")
    with pytest.raises(main.SettingsError):
        load_language_rules(chats.rules_file)


# =============================================================================
# 8. Unseen multilingual conversations (not used while writing the code)
# =============================================================================

UNSEEN = [
    ("Mujhe apna paisa wapas chahiye, course pasand nahi aaya", "hi", ["refund"]),
    ("वीडियो बार-बार रुक रहा है", "hi", ["video"]),
    ("আমার পেমেন্ট হয়নি কিন্তু টাকা কেটে গেছে", "bn", ["payment"]),
    ("ইন্টার্নশিপ কবে শুরু হবে?", "bn", ["internship"]),
    ("ମୋର ଭିଡିଓ ଚାଲୁନାହିଁ", "or", ["video"]),
    ("ଇଣ୍ଟର୍ନସିପ ପାଇଁ କଣ କରିବି?", "or", ["internship"]),
    ("Is there any internship after the course?", "en", ["internship"]),
    ("amar certificate ekhon o pai ni", "bn", ["certificate"]),
]


@pytest.mark.parametrize("text, language, intents", UNSEEN)
def test_unseen_messages(rules, text, language, intents):
    assert detect_language(text, rules)[0] == language
    assert find_intents(text, rules) == intents


# =============================================================================
# 9. Web chat and command line
# =============================================================================

def test_web_chat_english_keeps_the_normal_flow_and_hindi_is_answered_here(chats):
    conversation = tickets.new_conversation(chats.clock)
    english_calls = []

    def english_turn(text):
        english_calls.append(text)
        return "normal English reply"

    reply = languages.chat_turn(conversation, "When will I get my certificate?", chats.desk, english_turn,
                                english_answer)
    assert reply == "normal English reply" and english_calls == ["When will I get my certificate?"]
    reply = languages.chat_turn(conversation, "मेरा सर्टिफिकेट कब मिलेगा?", chats.desk, english_turn,
                                english_answer)
    assert reply.startswith("यह रहा जवाब") and len(english_calls) == 1
    assert conversation["messages"][-1]["text"] == reply


def test_end_idle_needs_a_token(chats):
    base = ["--config", str(chats.project.config), "--rules", str(chats.rules_file)]
    assert languages.cli(base + ["end-idle"]) == main.EXIT_DENIED
    monitor = main.Monitor(chats.project.settings, chats.clock)
    token = AccessControl(chats.project.settings, chats.clock, monitor).create_first_admin("admin")
    assert languages.cli(["--token", token] + base + ["end-idle"]) == main.EXIT_OK
