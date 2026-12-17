"""The rules that rewrite a transcript, and the file that ships them."""

import pytest

from subtitler import corrections as corr
from subtitler.transcribe import Segment


def cue(text, start=0.0, end=1.0):
    return Segment(start, end, text)


def apply(text, rules_json):
    rules = corr.parse(rules_json)
    fixed, stats = corr.apply([cue(text)], rules)
    return fixed[0].text if fixed else "", stats


def test_the_rules_the_image_ships_are_readable():
    """The default file is a document a visitor edits in a textarea: it has to parse, and
    a rule with a typo is an image that says nothing about the typo."""
    rules = corr.default_rules()
    assert rules, "the default file has no rules at all"
    assert all(r.find for r in rules)


def test_the_em_dash_a_recogniser_leaves_becomes_a_comma():
    text, _ = apply("Non pas un échec total — mais presque.", corr.default_text())
    assert text == "Non pas un échec total, mais presque."


def test_an_em_dash_with_no_room_around_it_keeps_the_room_a_comma_needs():
    """`word—word` is the recogniser writing fast, not the writer: the comma that replaces
    the dash still has to read as one, which means a space after it. The rule that took the
    dash out of the way on its own left the two words glued to the comma."""
    text, _ = apply("Le modèle LaBan—Macron a répondu.", corr.default_text())
    assert text == "Le modèle LaBan, Macron a répondu."


def test_an_em_dash_at_the_end_or_start_of_a_cue_leaves_no_space_behind():
    text, _ = apply("une fin—", corr.default_text())
    assert text == "une fin,"


def test_the_hesitation_is_gone_and_the_spacing_survives_it():
    """The word goes, and the spaces it was sitting between do not multiply."""
    text, _ = apply("uh, it is what uh, it is", corr.default_text())
    assert text == "it is what it is"


def test_a_hesitation_at_the_start_or_end_leaves_no_space_behind():
    text, _ = apply("uh, the speaker", corr.default_text())
    assert text == "the speaker"
    text, _ = apply("the speaker uh.", corr.default_text())
    assert text == "the speaker"


def test_the_word_boundary_keeps_the_words_that_happen_to_contain_it():
    """The default is a hesitation, not a search for two letters."""
    for word in ("murmur", "huh?", "Bahamas", "Latch"):
        text, _ = apply(word, corr.default_text())
        assert text == word


def test_a_hesitation_at_the_start_of_a_cue_is_capital_too():
    text, _ = apply("Uh, well.", corr.default_text())
    assert text == "well."


def test_a_rule_can_be_literal_and_need_no_escaping():
    """"LuoHeng" is what the recogniser heard of a colleague called Laurent: no pattern
    in it, and no backslash to argue about."""
    rules = corr.parse('[{"find": "LuoHeng", "replace": "Laurent"}]')
    fixed, _ = corr.apply([cue("LuoHeng said")], rules)
    assert fixed[0].text == "Laurent said"


def test_a_literal_rule_takes_its_own_special_characters_literally():
    """No group references, no backreferences: the replacement is the text, and a "$1"
    in it is a "$1"."""
    rules = corr.parse('[{"find": "$1", "replace": "a dollar"}]')
    fixed, _ = corr.apply([cue("costs $1 more")], rules)
    assert fixed[0].text == "costs a dollar more"


def test_a_regex_rule_may_use_groups():
    """The browser's `$1` and the pipeline's `\1`: both are written by someone editing a
    textarea, and neither should be a silent no-op."""
    text, _ = apply("chapter 12",
                    '[{"find": "chapter (\\\\d+)", "replace": "cap. $1", "regex": true}]')
    assert text == "cap. 12"
    text, _ = apply("chapter 12",
                    '[{"find": "chapter (\\\\d+)", "replace": "cap. \\\\1", "regex": true}]')
    assert text == "cap. 12"


def test_a_rule_emptied_a_cue_and_the_cue_is_not_written():
    """A cue that was only a hesitation has nothing left to show: an empty line in the
    middle of a subtitle track is not a subtitle."""
    rules = corr.parse('[{"find": "uh", "replace": ""}]')
    fixed, stats = corr.apply([cue("uh"), cue("still here")], rules)
    assert [s.text for s in fixed] == ["still here"]
    assert stats["dropped"] == 1


def test_the_rules_are_answered_for_in_the_stats():
    rules = corr.parse(corr.default_text())
    _, stats = corr.apply([cue("uh, one"), cue("two"), cue("uh,")], rules)
    assert stats == {"changed": 2, "dropped": 1}


def test_no_rules_is_the_same_transcript():
    fixed, stats = corr.apply([cue("as it was")], [])
    assert [s.text for s in fixed] == ["as it was"]
    assert stats == {"changed": 0, "dropped": 0}


@pytest.mark.parametrize("bad, phrase", [
    ("{not json", "not JSON"),
    ('"a string"', "list"),
    ('[{"find": "a", "replace": "b", "redex": true}]', "redex"),
    ('[{"find": "", "replace": "b"}]', "not allowed to be empty"),
    ('[{"find": "(", "replace": "b", "regex": true}]', "not a valid regex"),
    ('[{"find": 3}]', "find is the text to look for"),
])
def test_a_rule_the_server_refuses_says_which_and_why(bad, phrase):
    with pytest.raises(ValueError) as exc:
        corr.parse(bad)
    assert phrase in str(exc.value)


def test_an_unknown_key_is_named_rather_than_ignored():
    """A rule written "pattern" instead of "find" would otherwise do nothing at all, in
    silence, for the whole movie."""
    with pytest.raises(ValueError) as exc:
        corr.parse('[{"pattern": "uh", "with": ""}]')
    assert "find, replace, regex, note" in str(exc.value)


def test_a_list_of_rules_is_not_a_place_for_a_novel():
    with pytest.raises(ValueError) as exc:
        corr.parse("[" + ",".join('{"find": "x", "replace": "y"}' for _ in range(101)) + "]")
    assert "more than 100" in str(exc.value)
