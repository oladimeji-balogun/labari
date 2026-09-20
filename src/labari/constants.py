"""Labels, column names, id suffixes, and score weights shared across the pipeline."""

LABELS: tuple[str, ...] = (
    "business",
    "entertainment",
    "health",
    "politics",
    "religion",
    "sports",
    "technology",
)

TASK_TOPIC = "topic"
TASK_HEADLINE = "headline"
TASKS: tuple[str, ...] = (TASK_TOPIC, TASK_HEADLINE)

ID_COLUMN = "id"
LANGUAGE_COLUMN = "language"
TEXT_COLUMN = "text"
HEADLINE_COLUMN = "headline"
LABEL_COLUMN = "label"

TRAIN_DEV_COLUMNS: tuple[str, ...] = (
    ID_COLUMN,
    LANGUAGE_COLUMN,
    TEXT_COLUMN,
    HEADLINE_COLUMN,
    LABEL_COLUMN,
)
TEST_COLUMNS: tuple[str, ...] = (ID_COLUMN, LANGUAGE_COLUMN, TEXT_COLUMN)

SUBMISSION_ID_COLUMN = "id"
SUBMISSION_PREDICTION_COLUMN = "prediction"
SUBMISSION_COLUMNS: tuple[str, ...] = (SUBMISSION_ID_COLUMN, SUBMISSION_PREDICTION_COLUMN)

TOPIC_ID_SUFFIX = "_topic"
HEADLINE_ID_SUFFIX = "_headline"

# Final = MACRO_F1_WEIGHT * MacroF1 + GEN_SCORE_WEIGHT * GenScore
# GenScore = ROUGE_WEIGHT * ROUGE_L_F1 + BERTSCORE_WEIGHT * BERTScore_F1
MACRO_F1_WEIGHT = 0.5
GEN_SCORE_WEIGHT = 0.5
ROUGE_WEIGHT = 0.5
BERTSCORE_WEIGHT = 0.5
