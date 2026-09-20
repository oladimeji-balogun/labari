from labari import constants


def test_labels_are_seven_lowercase_sorted_and_unique() -> None:
    assert len(constants.LABELS) == 7
    assert len(set(constants.LABELS)) == 7
    assert list(constants.LABELS) == sorted(constants.LABELS)
    assert all(label == label.lower() for label in constants.LABELS)


def test_train_dev_and_test_columns() -> None:
    assert constants.TRAIN_DEV_COLUMNS == ("id", "language", "text", "headline", "label")
    assert constants.TEST_COLUMNS == ("id", "language", "text")


def test_id_suffixes() -> None:
    assert constants.TOPIC_ID_SUFFIX == "_topic"
    assert constants.HEADLINE_ID_SUFFIX == "_headline"


def test_score_weights_sum_to_one() -> None:
    assert constants.MACRO_F1_WEIGHT + constants.GEN_SCORE_WEIGHT == 1.0
    assert constants.ROUGE_WEIGHT + constants.BERTSCORE_WEIGHT == 1.0
