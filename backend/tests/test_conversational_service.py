"""Unit tests for Conversational Behavior and Greeting Fast Path Service."""

import pytest
from app.services.conversational_service import (
    ConversationalIntent,
    classify_conversational_message,
    get_conversational_response,
    is_conversational_message,
)


class TestConversationalClassification:
    """Test suite for deterministic classification of student conversational pleasantries."""

    @pytest.mark.parametrize(
        "query,expected_intent",
        [
            # Pure Greetings
            ("hi", ConversationalIntent.GREETING),
            ("Hi", ConversationalIntent.GREETING),
            ("HI!", ConversationalIntent.GREETING),
            ("hello", ConversationalIntent.GREETING),
            ("Hello", ConversationalIntent.GREETING),
            ("hey", ConversationalIntent.GREETING),
            ("heyy", ConversationalIntent.GREETING),
            ("howdy", ConversationalIntent.GREETING),
            ("greetings", ConversationalIntent.GREETING),
            ("good morning", ConversationalIntent.GREETING),
            ("Good Morning!", ConversationalIntent.GREETING),
            ("good afternoon", ConversationalIntent.GREETING),
            ("Good Evening.", ConversationalIntent.GREETING),
            ("hello, good morning", ConversationalIntent.GREETING),
            ("hey! hello!", ConversationalIntent.GREETING),
            ("   hi   ", ConversationalIntent.GREETING),
            ("hello???", ConversationalIntent.GREETING),

            # Conversational Inquiries
            ("how are you", ConversationalIntent.HOW_ARE_YOU),
            ("how are you?", ConversationalIntent.HOW_ARE_YOU),
            ("how are you doing", ConversationalIntent.HOW_ARE_YOU),
            ("how are you doing?", ConversationalIntent.HOW_ARE_YOU),
            ("Hi, how are you doing?", ConversationalIntent.HOW_ARE_YOU),
            ("Hello! How are you?", ConversationalIntent.HOW_ARE_YOU),
            ("hey, how is it going?", ConversationalIntent.HOW_ARE_YOU),
            ("how's it going", ConversationalIntent.HOW_ARE_YOU),
            ("hows it going?", ConversationalIntent.HOW_ARE_YOU),
            ("what's up", ConversationalIntent.HOW_ARE_YOU),
            ("whats up?", ConversationalIntent.HOW_ARE_YOU),
            ("who are you?", ConversationalIntent.HOW_ARE_YOU),
            ("Good morning, how are you today?", ConversationalIntent.HOW_ARE_YOU),

            # Acknowledgements
            ("thanks", ConversationalIntent.ACKNOWLEDGEMENT),
            ("Thanks!", ConversationalIntent.ACKNOWLEDGEMENT),
            ("thank you", ConversationalIntent.ACKNOWLEDGEMENT),
            ("Thank you so much!", ConversationalIntent.ACKNOWLEDGEMENT),
            ("thanks a lot", ConversationalIntent.ACKNOWLEDGEMENT),
            ("thank you very much", ConversationalIntent.ACKNOWLEDGEMENT),
            ("thx", ConversationalIntent.ACKNOWLEDGEMENT),
            ("ty!", ConversationalIntent.ACKNOWLEDGEMENT),
            ("appreciate it", ConversationalIntent.ACKNOWLEDGEMENT),
            ("much appreciated", ConversationalIntent.ACKNOWLEDGEMENT),
            ("ok thanks", ConversationalIntent.ACKNOWLEDGEMENT),
            ("okay thanks!", ConversationalIntent.ACKNOWLEDGEMENT),
            ("great thanks", ConversationalIntent.ACKNOWLEDGEMENT),
            ("got it thanks", ConversationalIntent.ACKNOWLEDGEMENT),

            # Farewells
            ("bye", ConversationalIntent.FAREWELL),
            ("Bye!", ConversationalIntent.FAREWELL),
            ("goodbye", ConversationalIntent.FAREWELL),
            ("good bye", ConversationalIntent.FAREWELL),
            ("see you", ConversationalIntent.FAREWELL),
            ("see ya", ConversationalIntent.FAREWELL),
            ("see you later!", ConversationalIntent.FAREWELL),
            ("talk to you later", ConversationalIntent.FAREWELL),
            ("have a good day", ConversationalIntent.FAREWELL),
            ("have a great day!", ConversationalIntent.FAREWELL),
            ("take care", ConversationalIntent.FAREWELL),
            ("thanks, bye!", ConversationalIntent.FAREWELL),
            ("thank you, goodbye", ConversationalIntent.FAREWELL),
            ("thanks a lot, see you later!", ConversationalIntent.FAREWELL),
        ],
    )
    def test_positive_conversational_classification(self, query: str, expected_intent: ConversationalIntent):
        """Verifies that pure greetings and approved compounds match expected intent."""
        intent = classify_conversational_message(query)
        assert intent == expected_intent
        assert is_conversational_message(query) is True

    @pytest.mark.parametrize(
        "query",
        [
            # Explicit Academic Protection Examples from Stage 3.2C Requirements
            "Hi, explain vectors from my PDF.",
            "Hello, explain machine learning.",
            "Hey, what is DBMS?",
            "Good morning, explain this algorithm.",
            "Thanks, now explain recursion.",
            "Hi, summarize chapter 2.",
            "What is dynamic programming? Thanks.",
            "Can you help me with calculus?",

            # Additional Negative / Substantive Edge Cases
            "hello, can you define overfitting?",
            "Good morning! What are neural networks?",
            "Hi, who wrote this document?",
            "thanks for the answer, what about backprop?",
            "bye, but first what is binary search?",
            "tell me about sorting algorithms",
            "explain Dijkstra algorithm",
            "what is the capital of France",
            "summarize this page",
            "hi there student",
            "hello world",
            "thanks for nothing",
            "yes",
            "no",
            "12345",
            "",
            "   ",
        ],
    )
    def test_academic_queries_strictly_protected(self, query: str):
        """Verifies that any message with academic content or unapproved tokens is rejected."""
        intent = classify_conversational_message(query)
        assert intent is None
        assert is_conversational_message(query) is False

    def test_empty_and_non_string_inputs(self):
        """Verifies that None, empty, and non-string inputs safely return None."""
        assert classify_conversational_message("") is None
        assert classify_conversational_message("   ") is None
        assert classify_conversational_message(None) is None  # type: ignore
        assert classify_conversational_message(12345) is None  # type: ignore

    def test_deterministic_responses(self):
        """Verifies that each intent maps to an academic, polite response without document claims."""
        greeting_resp = get_conversational_response(ConversationalIntent.GREETING)
        assert "VidyaAI" in greeting_resp
        assert "studies" in greeting_resp.lower()

        inquiry_resp = get_conversational_response(ConversationalIntent.HOW_ARE_YOU)
        assert "doing well" in inquiry_resp.lower()
        assert "assist you" in inquiry_resp.lower()

        ack_resp = get_conversational_response(ConversationalIntent.ACKNOWLEDGEMENT)
        assert "welcome" in ack_resp.lower()

        farewell_resp = get_conversational_response(ConversationalIntent.FAREWELL)
        assert "goodbye" in farewell_resp.lower() or "luck" in farewell_resp.lower()

