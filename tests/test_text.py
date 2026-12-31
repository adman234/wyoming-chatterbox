import time

import pytest

from wyoming_chatterbox.text import MAX_CHARS, SentenceSplitter, split_text, strip_markdown_emoji


def stream(text, size, strip):
    splitter = SentenceSplitter(strip)
    out = []
    for i in range(0, len(text), size):
        out += splitter.feed(text[i : i + size])
    return out + splitter.flush()


@pytest.mark.parametrize(
    "raw, spoken",
    [
        ("**The light** is *on*.", "The light is on."),
        ("Great job! 🎉👨‍👩‍👧 Bye", "Great job! Bye"),
        ("Nice one 👍🏽.", "Nice one."),
        ("Press 1️⃣ now 🇺🇸", "Press 1 now"),
        ("See [the docs](https://example.com/a_b) first", "See the docs first"),
        ("# Shopping", "Shopping"),
        ("- [x] milk", "milk"),
        ("Run `ls -la` now", "Run ls -la now"),
        ("| Room | Temp |\n|---|---|\n| Den | 70 |", "Room, Temp Den, 70"),
        ("[laugh] That is 5 * 3 and my_file_name", "[laugh] That is 5 * 3 and my_file_name"),
        ("Hello **there", "Hello there"),
        ("😂", ""),
    ],
)
def test_strip(raw, spoken):
    assert strip_markdown_emoji(raw) == spoken


def test_emoji_and_markdown_kept_when_off():
    text = "That is **really** funny, mate! 😂🍕 See you around tomorrow then."
    assert split_text(text, strip=False) == [
        "That is **really** funny, mate! 😂🍕",
        "See you around tomorrow then.",
    ]


@pytest.mark.parametrize("strip", [True, False])
@pytest.mark.parametrize("size", [1, 2, 3, 7, 50])
def test_streaming_matches_whole_text(size, strip):
    text = (
        "Dr. Smith paid 3.50 for the bread, mate! 😂😂 The oven is at 180°C now. "
        "Here is the list:\n\n1. A large bag of flour\n2. **Two dozen** eggs from the shop\n\n"
        "That should be everything you need for today."
    )
    assert stream(text, size, strip) == split_text(text, strip)


def test_streaming_speaks_before_the_end():
    splitter = SentenceSplitter()
    assert splitter.feed("The kitchen light is on. ") == []
    assert splitter.feed("T") == ["The kitchen light is on."]


def test_abbreviations_and_numbers_stay_together():
    assert split_text("I spoke to the nurse and Dr. Smith about 3.5 things.") == [
        "I spoke to the nurse and Dr. Smith about 3.5 things."
    ]


def test_list_items_get_a_pause():
    assert split_text("- A large bag of flour\n- Two dozen eggs, please") == [
        "A large bag of flour.",
        "Two dozen eggs, please",
    ]


def test_degrees_in_both_modes():
    for strip in (True, False):
        assert split_text("It is 72°F outside, or 22 °C.", strip) == [
            "It is 72 degrees Fahrenheit outside, or 22 degrees Celsius."
        ]


@pytest.mark.parametrize("text", ["word " * 300, "x" * 1000, "one, two, three " * 60])
def test_long_text_is_split_without_loss(text):
    pieces = split_text(text)
    assert max(map(len, pieces)) <= MAX_CHARS + 20
    assert "".join("".join(pieces).split()) == "".join(text.split())


@pytest.mark.parametrize("line", ["─" * 5000, "🎉" * 5000, "= " * 2500, "─ " * 2500])
def test_a_long_run_of_symbols_is_quick(line):
    start = time.monotonic()
    split_text(f"Here is the list. {line}")
    split_text(f"Wow!{line}x")
    assert time.monotonic() - start < 5


def test_short_and_empty():
    assert split_text("Yes.") == ["Yes."]
    assert split_text("Sure! The light in the kitchen is on. Bye!") == [
        "Sure! The light in the kitchen is on. Bye!"
    ]
    assert split_text("") == split_text("🎉") == []
