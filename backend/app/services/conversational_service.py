"""Conversational Behavior and Greeting Fast Path Service.

Provides deterministic, zero-compute classification and response generation for
common student conversational pleasantries (greetings, conversational inquiries,
acknowledgements, and farewells) without unnecessarily executing the RAG pipeline
(no embeddings, no ChromaDB queries, no Gemini calls, and no fabricated citations).
"""

from enum import Enum
import re
from typing import Optional


class ConversationalIntent(str, Enum):
    """Supported conversational pleasantry categories."""

    GREETING = "greeting"
    HOW_ARE_YOU = "how_are_you"
    ACKNOWLEDGEMENT = "acknowledgement"
    FAREWELL = "farewell"


# ---------------------------------------------------------------------------
# Elementary Token Patterns
# ---------------------------------------------------------------------------
_PUNCT = r"[\s!?. ,;:\-~'’\"()]*"

_GREETING_WORDS = (
    r"(?:hi|hello|hey|heyy|heya|howdy|greetings|good\s+(?:morning|afternoon|evening|day))"
)

_INQUIRY_WORDS = (
    r"(?:how\s+are\s+you(?:\s+doing)?(?:\s+today)?|"
    r"how\s+is\s+it\s+going|how['’]?s\s+it\s+going|"
    r"what['’]?s\s+up|whats\s+up|who\s+are\s+you)"
)

_ACK_WORDS = (
    r"(?:thank\s+you(?:\s+so\s+much|\s+very\s+much)?|"
    r"thanks(?:\s+a\s+lot|\s+so\s+much)?|thx|ty|"
    r"appreciate\s+it|much\s+appreciated|"
    r"(?:ok|okay|great|cool|got\s+it)\s+thanks)"
)

_FAREWELL_WORDS = (
    r"(?:bye(?:\s+bye)?|goodbye|good\s+bye|"
    r"see\s+you(?:\s+later)?|see\s+ya|"
    r"talk\s+to\s+you\s+later|have\s+a\s+(?:good|great|nice)\s+(?:day|evening|weekend)|"
    r"take\s+care|cya)"
)

# ---------------------------------------------------------------------------
# Anchored Single & Compound Intent Matchers
# ---------------------------------------------------------------------------
# Strict start-to-end anchoring guarantees that any message containing
# substantive academic questions or document instructions fails to match.

# 1. Pure Inquiries & Compound Greeting + Inquiry ("how are you", "hi how are you doing?")
RE_INQUIRY = re.compile(
    rf"^{_PUNCT}(?:{_GREETING_WORDS}{_PUNCT})?{_INQUIRY_WORDS}{_PUNCT}$",
    re.IGNORECASE,
)

# 2. Pure Farewells & Compound Ack + Farewell ("bye", "thanks bye", "thank you, goodbye", "goodbye, see you later")
RE_FAREWELL = re.compile(
    rf"^{_PUNCT}(?:{_ACK_WORDS}{_PUNCT})?{_FAREWELL_WORDS}(?:{_PUNCT}{_FAREWELL_WORDS})*{_PUNCT}$",
    re.IGNORECASE,
)

# 3. Pure Acknowledgements ("thanks", "thank you so much")
RE_ACK = re.compile(
    rf"^{_PUNCT}{_ACK_WORDS}{_PUNCT}$",
    re.IGNORECASE,
)

# 4. Pure Greetings & Multi-Greetings ("hi", "hello!", "good morning", "hello, good morning")
RE_GREETING = re.compile(
    rf"^{_PUNCT}{_GREETING_WORDS}(?:{_PUNCT}{_GREETING_WORDS})*{_PUNCT}$",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Deterministic Response Templates
# ---------------------------------------------------------------------------
CONVERSATIONAL_RESPONSES = {
    ConversationalIntent.GREETING: (
        "Hello! I am VidyaAI, your academic study assistant. "
        "How can I help you with your studies or course materials today?"
    ),
    ConversationalIntent.HOW_ARE_YOU: (
        "I'm doing well, thank you! I'm ready to assist you with your course materials, "
        "answer questions, or explain complex concepts. What would you like to work on?"
    ),
    ConversationalIntent.ACKNOWLEDGEMENT: (
        "You're very welcome! If you have more questions or need further clarification "
        "on your coursework, feel free to ask."
    ),
    ConversationalIntent.FAREWELL: (
        "Goodbye! Best of luck with your studies, and feel free to return whenever you need assistance."
    ),
}


def classify_conversational_message(text: str) -> Optional[ConversationalIntent]:
    """Classifies a user message if and only if it is a pure conversational expression.

    Returns None if the message contains any academic query, instructions,
    document-related requests, or unapproved tokens.

    Args:
        text: User query text.

    Returns:
        ConversationalIntent enum if purely conversational, else None.
    """
    if not text or not isinstance(text, str):
        return None

    cleaned = text.strip()
    if not cleaned:
        return None

    # Priority evaluation order:
    # 1. Inquiry ("how are you doing", "hi, how are you?")
    if RE_INQUIRY.match(cleaned):
        return ConversationalIntent.HOW_ARE_YOU

    # 2. Farewell ("goodbye", "thanks, bye!")
    if RE_FAREWELL.match(cleaned):
        return ConversationalIntent.FAREWELL

    # 3. Acknowledgement ("thank you so much", "thanks a lot")
    if RE_ACK.match(cleaned):
        return ConversationalIntent.ACKNOWLEDGEMENT

    # 4. Pure greeting ("hi", "hello!", "good morning")
    if RE_GREETING.match(cleaned):
        return ConversationalIntent.GREETING

    return None


def is_conversational_message(text: str) -> bool:
    """Convenience helper checking whether a message is purely conversational."""
    return classify_conversational_message(text) is not None


def get_conversational_response(intent: ConversationalIntent) -> str:
    """Returns the deterministic response for a classified conversational intent.

    Args:
        intent: Classified ConversationalIntent.

    Returns:
        Helpful, polite academic assistant response string.
    """
    return CONVERSATIONAL_RESPONSES.get(
        intent,
        CONVERSATIONAL_RESPONSES[ConversationalIntent.GREETING],
    )

