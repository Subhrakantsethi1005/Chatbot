"""Tests for src/sentiment.py (task 5: customer mood and escalations).
One section per requirement. Run with:  python -m pytest"""

import shutil
from datetime import datetime

import pytest

import main
import sentiment
import tickets
from main import AccessControl
from sentiment import SentimentDesk, adjust_tone, load_sentiment_rules, read_mood
from test_main import Project, PROJECT_FOLDER

THURSDAY_11 = datetime(2026, 12, 3, 11, 0)          # working hours
SATURDAY_NIGHT = datetime(2026, 12, 5, 20, 30)      # after hours; Sunday is closed too
CHRISTMAS_11 = datetime(2026, 12, 25, 11, 0)        # a holiday in config/tickets.toml


class Moods:
    """A throw-away project with the real mood settings and a simulated clock."""

    def __init__(self, folder):
        self.project = Project(folder)
        self.rules_file = folder / "config" / "sentiment.toml"
        shutil.copy(PROJECT_FOLDER / "config" / "sentiment.toml", self.rules_file)
        self.clock = self.project.clock
        self.clock.set(THURSDAY_11)
        self.desk = SentimentDesk(self.project.settings, self.rules_file, clock=self.clock)

    def say(self, conversation, *texts, minutes_between=1):
        """Customer messages, one minute apart. Returns the mood of the last one
        and every escalation they caused."""
        escalations = []
        for number, text in enumerate(texts):
            if number:
                self.clock.advance(minutes=minutes_between)
            mood = self.desk.record(conversation, text)
            escalations += mood["escalations"]
        return mood, escalations

    def change_rules(self, old, new):
        text = self.rules_file.read_text(encoding="utf-8")
        assert old in text
        self.rules_file.write_text(text.replace(old, new), encoding="utf-8")


@pytest.fixture
def moods(tmp_path):
    return Moods(tmp_path)


@pytest.fixture
def rules():
    return load_sentiment_rules()


def label(text, rules, history=()):
    points = [sentiment.score_message(earlier, rules)[0] for earlier in history]
    return read_mood(text, points, rules)["label"]


# =============================================================================
# 1. The six moods, in several languages
# =============================================================================

@pytest.mark.parametrize("text, expected", [
    ("Thanks a lot, the video works now!", "positive"),
    ("When does the next batch start?", "neutral"),
    ("The video is not working.", "negative"),
    ("I can't log in", "negative"),
    ("This is the third time I am asking, fed up!!", "frustrated"),
    ("THIS IS NOT ACCEPTABLE", "frustrated"),
    ("I need my certificate urgently, my interview is tomorrow", "urgent"),
    ("Great, my payment failed again", "sarcastic"),
    ("Wow, thanks for nothing.", "sarcastic"),
    ("not good at all", "negative"),
])
def test_english_moods(rules, text, expected):
    assert label(text, rules) == expected


@pytest.mark.parametrize("text, expected", [
    ("Bahut badhiya course hai, shukriya", "positive"),                   # Hinglish
    ("video chal nahi raha, bahut pareshan hoon", "frustrated"),         # Hinglish
    ("accha nahi hai", "negative"),                                       # Hinglish, "not good"
    ("मुझे जल्दी सर्टिफिकेट चाहिए", "urgent"),                              # Hindi
    ("कोर्स बहुत बढ़िया है, धन्यवाद", "positive"),                           # Hindi
    ("ধন্যবাদ, এখন ঠিক আছে", "positive"),                                   # Bengali
    ("ভিডিও চলছে না, খুব বিরক্ত লাগছে", "frustrated"),                        # Bengali
    ("ଧନ୍ୟବାଦ, ଏବେ ଠିକ ଅଛି", "positive"),                                   # Odia
    ("ମୋ ସାର୍ଟିଫିକେଟ ତୁରନ୍ତ ଦରକାର", "urgent"),                                  # Odia
    ("Payment failed hai, bahut kharab service", "negative"),           # mixed English + Hinglish
])
def test_moods_in_other_languages(rules, text, expected):
    assert label(text, rules) == expected


# =============================================================================
# 2. Confidence scores
# =============================================================================

def test_confidence_scores(rules):
    clear = read_mood("This is the third time I am asking, fed up!!", [], rules)
    mixed = read_mood("Thanks for the reply. The video still does not play.", [], rules)
    assert 0 < mixed["confidence"] < clear["confidence"] <= 0.95
    assert set(clear["scores"]) == set(sentiment.MOODS)
    assert abs(sum(clear["scores"].values()) - 1) < 0.05


# =============================================================================
# 3. The conversation history counts too
# =============================================================================

def test_short_reply_after_angry_messages_is_still_frustrated(rules):
    history = ["This is the third time, fed up!!", "still not working, ridiculous"]
    assert label("ok", rules) == "neutral"
    assert label("ok", rules, history) == "frustrated"


def test_clear_new_mood_wins_over_history(rules):
    assert label("Thanks a lot, it works now, great help!", rules, ["The video is not working"]) == "positive"


# =============================================================================
# 4. The tone changes, the policy does not
# =============================================================================

def test_tone_is_adjusted_but_the_answer_is_unchanged(rules):
    answer = "Refunds can be requested within 14 days of purchase."
    for text in ["This is the third time I am asking, fed up!!", "Wow, thanks for nothing.",
                 "I need it urgently", "Thanks a lot!"]:
        reply = adjust_tone(answer, read_mood(text, [], rules), rules)
        assert reply.endswith(answer) and reply != answer
    assert adjust_tone(answer, read_mood("When does it start?", [], rules), rules) == answer


def test_unsure_mood_does_not_change_the_tone(rules):
    unsure = {"label": "negative", "confidence": 0.4}
    assert adjust_tone("Answer.", unsure, rules) == "Answer."


# =============================================================================
# 5. High-risk issues are escalated at once, even when the customer is calm
# =============================================================================

@pytest.mark.parametrize("text, risk", [
    ("Hello, I noticed I was charged twice for order ORD-48213. Could you please check?", "duplicate_payment"),
    ("Hi, someone logged into my account yesterday. Can you look into it?", "account_compromise"),
    ("I will take legal action if this is not fixed.", "legal_threat"),
    ("Mera account hack ho gaya", "account_compromise"),
])
def test_calm_high_risk_message_is_escalated(moods, text, risk):
    mood, escalations = moods.say("chat-1", text)
    assert risk in mood["high_risk"]
    assert len(escalations) == 1
    assert escalations[0]["reason"] == f"high-risk issue: {risk.replace('_', ' ')}"
    assert escalations[0]["urgent"] and escalations[0]["queue"] == "priority"


# =============================================================================
# 6. Repeated negative messages are escalated (once)
# =============================================================================

def test_repeated_negative_messages_are_escalated_once(moods):
    _, escalations = moods.say("chat-1", "The video is not working", "Still not working, ridiculous",
                               "Great, it failed again", "Still bad")
    assert [e["reason"] for e in escalations] == ["the customer has been unhappy in several messages"]
    assert escalations[0]["condition"] == "3 of the last 3 messages were negative (limit 3 of 5)"


def test_two_negative_messages_are_not_enough(moods):
    _, escalations = moods.say("chat-1", "The video is not working", "When does the batch start?",
                               "Still not working")
    assert escalations == []


# =============================================================================
# 7. After hours: urgent -> on-call queue, normal -> next working day
# =============================================================================

def test_urgent_after_hours_goes_to_on_call(moods):
    moods.clock.set(SATURDAY_NIGHT)
    _, escalations = moods.say("chat-1", "Someone logged into my account, please help immediately")
    assert escalations[0]["queue"] == "on_call"
    assert escalations[0]["due"] == "2026-12-05T20:30:00"
    assert "on-call team" in escalations[0]["customer_message"]


def test_normal_after_hours_waits_for_the_next_working_day(moods):
    moods.clock.set(SATURDAY_NIGHT)
    _, escalations = moods.say("chat-1", "The video is not working", "Still not working, ridiculous",
                               "Great, it failed again")
    assert escalations[0]["queue"] == "next_working_day"
    assert escalations[0]["due"] == "2026-12-07T10:00:00"                 # Sunday is closed: Monday 10:00
    assert "Mon 07 Dec, 10:00" in escalations[0]["customer_message"]


def test_holiday_counts_as_after_hours(moods):
    moods.clock.set(CHRISTMAS_11)
    _, escalations = moods.say("chat-1", "The video is not working", "Still not working, ridiculous",
                               "Great, it failed again")
    assert escalations[0]["queue"] == "next_working_day"
    assert escalations[0]["due"] == "2026-12-26T10:00:00"


def test_normal_escalation_in_working_hours(moods):
    _, escalations = moods.say("chat-1", "The video is not working", "Still not working, ridiculous",
                               "Great, it failed again")
    assert escalations[0]["queue"] == "support"


# =============================================================================
# 8. Negative and unresolved for 15 minutes (simulated time)
# =============================================================================

def test_unresolved_negative_conversation_is_escalated_after_15_minutes(moods):
    moods.say("chat-1", "My certificate is wrong and nobody replies")
    moods.clock.advance(minutes=10)
    assert moods.desk.check() == []
    moods.clock.advance(minutes=6)
    escalations = moods.desk.check()
    assert len(escalations) == 1
    assert escalations[0]["condition"].endswith("unresolved for 16 minutes (limit 15)")
    moods.clock.advance(minutes=30)
    assert moods.desk.check() == []                                       # only once


def test_resolved_conversation_is_not_escalated(moods):
    moods.say("chat-1", "The quiz page shows an error", "Thanks, it works now!")
    moods.clock.advance(minutes=60)
    assert moods.desk.check() == []


def test_resolve_command(moods):
    moods.say("chat-1", "The quiz page shows an error")
    moods.desk.resolve("chat-1")
    moods.clock.advance(minutes=60)
    assert moods.desk.check() == []


def test_new_problem_after_resolving_can_be_escalated_again(moods):
    moods.say("chat-1", "The quiz page shows an error")
    moods.clock.advance(minutes=20)
    assert len(moods.desk.check()) == 1
    moods.say("chat-1", "Thanks, it works now!")
    moods.clock.advance(minutes=60)
    moods.say("chat-1", "Now the video is not working")
    moods.clock.advance(minutes=20)
    assert len(moods.desk.check()) == 1


def test_time_limit_is_read_from_settings(moods):
    moods.change_rules("unresolved_minutes = 15", "unresolved_minutes = 5")
    moods.say("chat-1", "The quiz page shows an error")
    moods.clock.advance(minutes=6)
    assert len(moods.desk.check()) == 1


def test_conversations_are_kept_apart(moods):
    moods.say("chat-1", "The quiz page shows an error")
    moods.say("chat-2", "When does the batch start?")
    moods.clock.advance(minutes=20)
    assert [e["conversation"] for e in moods.desk.check()] == ["chat-1"]
    assert moods.desk.check("chat-2") == []


# =============================================================================
# 9. Each escalation records the reason, the condition and a summary
# =============================================================================

def test_escalation_record(moods):
    moods.say("chat-1", "I am Ravi, ravi.k@example.com, 9876543210. My video is not working",
              "I was charged twice for ORD-48213!!")
    record = moods.desk.escalation_records()[-1]
    for field in ["reason", "condition", "summary", "queue", "due", "time", "conversation"]:
        assert record[field]
    assert "high-risk: duplicate_payment" in record["summary"]
    assert "ORD-48213" in record["summary"]
    assert "ravi.k@example.com" not in str(record) and "9876543210" not in str(record)
    assert "conversation_escalated" in [a["kind"] for a in moods.desk.monitor.recent_alerts(10)]


# =============================================================================
# 10. In the web chat
# =============================================================================

class FAQThatNeverKnows:
    def ask(self, question, client="web", fallback=None):
        return {"answer": "", "escalated": True, "blocked": False, "reason": "low_confidence"}


class FAQThatAlwaysKnows:
    def ask(self, question, client="web", fallback=None):
        return {"answer": "Refunds can be requested within 14 days.", "escalated": False, "blocked": False,
                "reason": None}


def test_chat_reply_gets_the_right_tone(moods):
    ticket_desk = tickets.TicketDesk(moods.project.settings, clock=moods.clock)
    conversation = tickets.new_conversation(moods.clock)
    reply = tickets.customer_turn(conversation, "How many times do I have to ask about refunds, fed up!!",
                                  FAQThatAlwaysKnows(), ticket_desk, mood=moods.desk)
    assert reply.startswith("I'm really sorry this has been so frustrating")
    assert reply.endswith("Refunds can be requested within 14 days.")


def test_chat_tells_the_customer_about_an_escalation(moods):
    ticket_desk = tickets.TicketDesk(moods.project.settings, clock=moods.clock)
    conversation = tickets.new_conversation(moods.clock)
    reply = tickets.customer_turn(conversation, "I was charged twice for order ORD-48213",
                                  FAQThatNeverKnows(), ticket_desk, mood=moods.desk)
    assert "senior agent" in reply


# =============================================================================
# 11. Command line
# =============================================================================

def test_staff_commands_need_a_token(moods, capsys):
    base = ["--config", str(moods.project.config), "--rules", str(moods.rules_file), "--now", "2026-12-03T11:00"]
    assert sentiment.cli(base + ["message", "chat-1", "The video is not working"]) == main.EXIT_OK
    assert sentiment.cli(base + ["check"]) == main.EXIT_DENIED
    token = AccessControl(moods.project.settings, moods.clock, moods.desk.monitor).create_first_admin("admin")
    later = ["--config", str(moods.project.config), "--rules", str(moods.rules_file), "--now", "2026-12-03T11:20"]
    capsys.readouterr()
    assert sentiment.cli(["--token", token] + later + ["check"]) == main.EXIT_OK
    assert "unresolved for 20 minutes" in capsys.readouterr().out
