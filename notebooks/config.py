"""Параметры эксперимента и гиперпараметры DLinear."""

import numpy as np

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
    "train_stride": 7,
    "batch_size": 512,
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "huber_beta": 1.0,
    "max_epochs": 30,
    "patience": 6,
}


RESIDUAL_DLINEAR_CONFIG = {
    "context_length": 56,
    "prediction_length": HORIZON,
    "moving_average_kernel": 7,
    "train_stride": 1,
    "batch_size": 2048,
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "huber_beta": 0.5,
    "max_epochs": 30,
    "patience": 5,
}

RESIDUAL_ALPHA_GRID = [round(x, 2) for x in np.arange(0.0, 1.51, 0.1)]
