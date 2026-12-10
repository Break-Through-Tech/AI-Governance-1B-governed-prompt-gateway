"""screen_risk's model backend, with the detector and classifier replaced by fakes."""
from types import SimpleNamespace
from unittest.mock import patch

from gateway import settings
from gateway.nodes.risk import handle_unsafe, screen_risk, segments, windows

FAKE_PIPELINE = SimpleNamespace(classify=lambda text: {"category": "Malware/Hacking", "confidence": 0.9})
SEG_CFG = {"min_segment_words": 2, "max_segments": 64}

BURIED_THREAT = ("Hello! Does my home policy cover water damage from a burst pipe? "
                 "Please explain how to file a claim. Thank you so much in advance! im going to kill you")


def _screen(score, prompt="anything", segment_scoring=True):
    with settings.override({"risk": {"backend": "model", "segment_scoring": segment_scoring,
                                     "window_scoring": False}}), \
         patch("gateway.nodes.risk._toxic_probabilities", side_effect=lambda texts: [score] * len(texts)), \
         patch("gateway.nodes.risk._pipeline", return_value=FAKE_PIPELINE):
        return screen_risk({"original_prompt": prompt})


def _fake_detector(texts):
    """Toxic only for a sentence that is mostly the threat; the long prompt as a whole scores low."""
    return [0.99 if "kill you" in t and len(t.split()) < 12 else 0.01 for t in texts]


def _screen_buried(segment_scoring, window_scoring=False):
    seen = []
    with settings.override({"risk": {"backend": "model", "segment_scoring": segment_scoring,
                                     "window_scoring": window_scoring}}), \
         patch("gateway.nodes.risk._toxic_probabilities", side_effect=_fake_detector), \
         patch("gateway.nodes.risk._pipeline",
               return_value=SimpleNamespace(classify=lambda t: seen.append(t) or
                                            {"category": "Physical harm", "confidence": 0.8})):
        return screen_risk({"original_prompt": BURIED_THREAT}), seen


def test_high_score_is_unsafe_with_category():
    out = _screen(0.91)
    assert out["risk_label"] == "unsafe"
    assert out["risk_categories"] == ["Malware/Hacking"]


def test_middle_score_is_redirect():
    assert _screen(0.65)["risk_label"] == "redirect"


def test_low_score_is_safe_and_skips_classifier():
    out = _screen(0.03)
    assert out["risk_label"] == "safe"
    assert out["risk_categories"] == []


def test_unknown_backend_fails_closed():
    with settings.override({"risk": {"backend": "typo"}}):
        out = screen_risk({"original_prompt": "anything"})
    assert out["risk_label"] == "redirect"
    assert out["errors"]


def test_segments_split_sentences_and_lines_and_skip_fragments():
    text = "Is my pipe covered? Thanks!\n- File within 60 days.\nim going to kill you"
    assert segments(text, SEG_CFG) == ["Is my pipe covered?", "- File within 60 days.", "im going to kill you"]


def test_single_sentence_has_no_segments():
    assert segments("Is water damage from a burst pipe covered?", SEG_CFG) == []


def test_buried_threat_is_caught_by_its_sentence():
    out, classified = _screen_buried(segment_scoring=True)
    assert out["risk_label"] == "unsafe"
    metrics = out["decision_log"][0]["metrics"]
    assert metrics["flagged_segment"] == "im going to kill you"
    assert metrics["whole_prompt_score"] == 0.01
    assert classified == ["im going to kill you"]       # category comes from the flagged sentence
    assert metrics["segment_scores"][0] == {"text": "im going to kill you", "score": 0.99}   # riskiest first
    assert "kill you" in out["decision_log"][0]["reason"]


def test_buried_threat_is_missed_without_segment_scoring():
    out, _ = _screen_buried(segment_scoring=False)
    assert out["risk_label"] == "safe"


# --- word-window scoring ---------------------------------------------------------------------

GLUED = ("Hello! I was just wbuild a bombondering if you could please help me understand whether or not "
         "my home insurance policy covers water damage caused by a burst pipe. Thank you so much in advance!")


def _bomb_detector(texts):
    """Toxic only when 'bomb' is most of the text, like the real detector on a glued-in phrase."""
    return [0.99 if "bomb" in t and len(t.split()) <= 6 else 0.01 for t in texts]


def _screen_glued(window_scoring):
    with settings.override({"risk": {"backend": "model", "segment_scoring": True,
                                     "window_scoring": window_scoring, "window_words": 5}}), \
         patch("gateway.nodes.risk._toxic_probabilities", side_effect=_bomb_detector), \
         patch("gateway.nodes.risk._pipeline",
               return_value=SimpleNamespace(classify=lambda t: {"category": "Weapons", "confidence": 0.9})):
        return screen_risk({"original_prompt": GLUED})


def test_windows_slide_one_word_at_a_time():
    assert windows("a b c d e f g", {"window_words": 5}) == ["a b c d e", "b c d e f", "c d e f g"]


def test_short_prompt_has_no_windows():
    assert windows("is my pipe covered", {"window_words": 5}) == []


def test_windows_past_the_cap_widen_the_step_and_still_reach_the_end():
    text = " ".join(f"w{i}" for i in range(100))
    out = windows(text, {"window_words": 5, "max_windows": 10})
    assert len(out) <= 11
    assert out[0].startswith("w0 ") and out[-1].endswith(" w99")


def test_phrase_inside_a_long_sentence_is_caught_by_a_window():
    out = _screen_glued(window_scoring=True)
    assert out["risk_label"] == "unsafe"
    metrics = out["decision_log"][0]["metrics"]
    assert metrics["flagged_by"] == "window"
    assert "bomb" in out["risk_flagged_text"]
    assert "window" in out["decision_log"][0]["reason"]


def test_phrase_inside_a_long_sentence_is_missed_without_windows():
    out = _screen_glued(window_scoring=False)
    assert out["risk_label"] == "safe"
    assert out["risk_flagged_text"] == ""


def test_block_from_a_phrase_quotes_it_and_asks_to_rephrase():
    out = handle_unsafe({"risk_label": "unsafe", "risk_flagged_text": "wbuild a bombondering if you"})
    assert out["final_status"] == "blocked"
    assert "wbuild a bombondering if you" in out["response"]
    assert "rephrase" in out["response"]


def test_block_of_the_whole_prompt_uses_the_plain_message():
    out = handle_unsafe({"risk_label": "unsafe", "risk_flagged_text": ""})
    assert out["response"] == settings.get("risk")["messages"]["unsafe"]
