"""Параметры эксперимента и гиперпараметры DLinear."""

HORIZON = 14
VALIDATION_DAYS = 28
TEST_DAYS = 35
ROLLING_STEP = 7

BASELINE_LOOKBACK_WEEKS = 12

MIN_NONZERO_DAYS = 15
MIN_TOTAL_QUANTITY = 30

RANDOM_SEED = 42

MODEL_CONFIG = {
    "context_length": 56,
    "prediction_length": HORIZON,
    "moving_average_kernel": 7,
    "seasonal_limit": 0.9,
    "train_stride": 7,
    "batch_size": 512,
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "huber_beta": 1.0,
    "max_epochs": 30,
    "patience": 6,
}
