import pandas as pd

from labari.submission.validator import validate_file, validate_submission


def _test_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["hau_0001", "ibo_0002"],
            "language": ["hausa", "igbo"],
            "text": ["a b c", "d e f"],
        }
    )


def _valid_submission() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["hau_0001_topic", "hau_0001_headline", "ibo_0002_topic", "ibo_0002_headline"],
            "prediction": ["business", "headline one", "sports", "headline two"],
        }
    )


def test_valid_submission_has_no_problems() -> None:
    assert validate_submission(_valid_submission(), _test_frame()) == []


def test_wrong_columns_detected() -> None:
    sub = _valid_submission().rename(columns={"prediction": "value"})
    problems = validate_submission(sub, _test_frame())
    assert any("columns" in p for p in problems)


def test_wrong_row_count_detected() -> None:
    sub = _valid_submission().iloc[:-1]
    problems = validate_submission(sub, _test_frame())
    assert any("rows" in p for p in problems)


def test_duplicate_id_detected() -> None:
    sub = _valid_submission()
    sub.loc[len(sub)] = ["hau_0001_topic", "business"]
    problems = validate_submission(sub, _test_frame())
    assert any("duplicate" in p for p in problems)


def test_missing_id_detected() -> None:
    sub = _valid_submission().iloc[:-1].reset_index(drop=True)
    problems = validate_submission(sub, _test_frame())
    assert any("missing id" in p for p in problems)


def test_unexpected_id_detected() -> None:
    sub = _valid_submission()
    sub.loc[0, "id"] = "unknown_id_topic"
    problems = validate_submission(sub, _test_frame())
    assert any("unexpected id" in p for p in problems)
    assert any("missing id" in p for p in problems)


def test_missing_value_detected() -> None:
    sub = _valid_submission()
    sub.loc[0, "prediction"] = None
    problems = validate_submission(sub, _test_frame())
    assert any("missing value" in p for p in problems)


def test_invalid_topic_detected() -> None:
    sub = _valid_submission()
    sub.loc[sub["id"] == "hau_0001_topic", "prediction"] = "weather"
    problems = validate_submission(sub, _test_frame())
    assert any("invalid topic" in p for p in problems)


def test_blank_headline_detected() -> None:
    sub = _valid_submission()
    sub.loc[sub["id"] == "hau_0001_headline", "prediction"] = "   "
    problems = validate_submission(sub, _test_frame())
    assert any("blank headline" in p for p in problems)


def test_validate_file_reads_like_a_grader(tmp_path) -> None:
    test_path = tmp_path / "test.csv"
    _test_frame().to_csv(test_path, index=False)
    sub_path = tmp_path / "submission.csv"
    _valid_submission().to_csv(sub_path, index=False)
    assert validate_file(sub_path, test_path) == []


def test_validate_file_reads_the_real_kaggle_test_csv_column_names(tmp_path) -> None:
    # The real test.csv uses `lang`, not `language`; validate_file must handle it directly.
    test_path = tmp_path / "test.csv"
    test_path.write_text("id,lang,text\nhau_0001,hau,some text\nibo_0002,ibo,other text\n")
    sub = pd.DataFrame(
        {
            "id": ["hau_0001_topic", "hau_0001_headline", "ibo_0002_topic", "ibo_0002_headline"],
            "prediction": ["business", "headline one", "sports", "headline two"],
        }
    )
    sub_path = tmp_path / "submission.csv"
    sub.to_csv(sub_path, index=False)
    assert validate_file(sub_path, test_path) == []
