import pandas as pd
import pytest

from labari.submission.builder import build_submission, write_submission
from labari.submission.validator import SubmissionError


def _test_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["hau_0001", "ibo_0002", "pcm_0003"],
            "language": ["hausa", "igbo", "pidgin"],
            "text": [
                "Government launches new support programme for small businesses today.",
                "Team wins big match in the finals this weekend.",
                "New hospital opens for patients in the capital city.",
            ],
        }
    )


def test_build_submission_interleaves_topic_then_headline_per_row() -> None:
    test = _test_frame()
    topics = ["business", "sports", "health"]
    headlines = ["Support for small businesses", "Team wins big match", "New hospital opens"]
    sub = build_submission(test, topics, headlines)
    assert list(sub["id"]) == [
        "hau_0001_topic",
        "hau_0001_headline",
        "ibo_0002_topic",
        "ibo_0002_headline",
        "pcm_0003_topic",
        "pcm_0003_headline",
    ]
    assert list(sub["prediction"]) == [
        "business",
        "Support for small businesses",
        "sports",
        "Team wins big match",
        "health",
        "New hospital opens",
    ]


def test_build_submission_replaces_blank_headline_with_lead_fallback() -> None:
    test = _test_frame()
    topics = ["business", "sports", "health"]
    headlines = ["", "Team wins big match", "New hospital opens"]
    sub = build_submission(test, topics, headlines)
    first_headline = sub.loc[sub["id"] == "hau_0001_headline", "prediction"].iloc[0]
    assert first_headline != ""
    assert first_headline.startswith("Government launches")


def test_build_submission_strips_newlines_and_extra_whitespace() -> None:
    test = _test_frame()
    topics = ["business", "sports", "health"]
    headlines = ["Support for\nsmall  businesses", "Team wins big match", "New hospital opens"]
    sub = build_submission(test, topics, headlines)
    cleaned = sub.loc[sub["id"] == "hau_0001_headline", "prediction"].iloc[0]
    assert cleaned == "Support for small businesses"


def test_build_submission_rejects_invalid_topic() -> None:
    test = _test_frame()
    topics = ["business", "weather", "health"]
    headlines = ["a b", "c d", "e f"]
    with pytest.raises(SubmissionError):
        build_submission(test, topics, headlines)


def test_build_submission_length_mismatch_raises() -> None:
    test = _test_frame()
    with pytest.raises(SubmissionError):
        build_submission(test, ["business"], ["a", "b", "c"])


def test_write_submission_round_trips_commas_quotes_unicode_and_literal_na(tmp_path) -> None:
    test = _test_frame()
    topics = ["business", "sports", "health"]
    headlines = [
        'Businesses, hospitals, and schools reopen "today"',
        "Ẹgbẹ́ bọ́ọ̀lù ṣẹ́gun níkẹyìn",
        "NA",
    ]
    sub = build_submission(test, topics, headlines)
    path = tmp_path / "submission.csv"
    write_submission(sub, path, test)

    reread = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    assert reread.equals(sub.astype(str))
    na_headline = reread.loc[reread["id"] == "pcm_0003_headline", "prediction"].iloc[0]
    assert na_headline == "NA"
    comma_headline = reread.loc[reread["id"] == "hau_0001_headline", "prediction"].iloc[0]
    assert comma_headline == 'Businesses, hospitals, and schools reopen "today"'


def test_write_submission_uses_lf_line_endings(tmp_path) -> None:
    test = _test_frame()
    topics = ["business", "sports", "health"]
    headlines = ["a b", "c d", "e f"]
    sub = build_submission(test, topics, headlines)
    path = tmp_path / "submission.csv"
    write_submission(sub, path, test)
    raw = path.read_bytes()
    assert b"\r\n" not in raw


def test_write_submission_refuses_to_write_an_invalid_frame(tmp_path) -> None:
    test = _test_frame()
    bad_sub = pd.DataFrame({"id": ["hau_0001_topic"], "prediction": ["business"]})
    with pytest.raises(SubmissionError):
        write_submission(bad_sub, tmp_path / "submission.csv", test)
