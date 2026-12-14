import copy
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

SERVICE_CODES = ["POST", "DOT", "M", "BANK CHARGES", "D", "S", "AMAZONFEE", "CRUK", "B", "C2", "PADS"]


# 1. Подготовка данных

def clean_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Очистка транзакций от отмен и некорректных строк."""
    df = df_raw.copy()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    df = df[
        (~df["InvoiceNo"].str.startswith("C"))
        & (df["Quantity"] > 0)
        & (df["UnitPrice"] > 0)
        & (~df["StockCode"].isin(SERVICE_CODES))
    ].copy()
    df["Date"] = df["InvoiceDate"].dt.normalize()
    df["Description"] = df["Description"].fillna("No description")
    return df


def build_daily_panel(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Агрегация Quantity по дням и товарам; дни без продаж заполняются нулями."""
    daily = df_clean.pivot_table(
        index="Date", columns="StockCode", values="Quantity", aggfunc="sum"
    )
    dates = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    panel = daily.reindex(dates).fillna(0.0).astype(float)
    panel.index.name = "Date"
    panel.columns.name = "StockCode"
    return panel


# 2. Временное разбиение и группы товаров

def temporal_split_panel(
    panel: pd.DataFrame, val_days: int = 28, test_days: int = 35
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Разделение панели по времени на обучающую, валидационную и тестовую выборки."""
    panel = panel.sort_index()
    train_end = len(panel) - val_days - test_days
    val_end = len(panel) - test_days
    if train_end <= 0:
        raise ValueError("Недостаточно наблюдений для временного разбиения.")
    return (
        panel.iloc[:train_end].copy(),
        panel.iloc[train_end:val_end].copy(),
        panel.iloc[val_end:].copy(),
    )


def filter_and_group_items(
    train_df: pd.DataFrame, min_nonzero_days: int = 15, min_total_qty: int = 30
) -> tuple[list[str], pd.DataFrame]:
    """Отбор товаров и определение групп регулярности по обучающей выборке."""
    stats = pd.DataFrame(index=train_df.columns)
    stats["Nonzero_days"] = (train_df > 0).sum()
    stats["Total_qty"] = train_df.sum()
    stats["Zero_share"] = (train_df == 0).mean()
    stats["Mean_qty"] = train_df.mean()
    stats["CV"] = train_df.std() / train_df.mean().replace(0, np.nan)

    stats = stats[
        (stats["Nonzero_days"] >= min_nonzero_days)
        & (stats["Total_qty"] >= min_total_qty)
    ].copy()
    stats["Group"] = pd.cut(
        stats["Zero_share"],
        bins=[-np.inf, 0.5, 0.8, np.inf],
        labels=["Regular", "Intermittent", "Sparse"],
        right=False,
    ).astype(str)
    stats.index.name = "StockCode"
    return stats.index.tolist(), stats


def summarize_groups(item_stats: pd.DataFrame) -> pd.DataFrame:
    """Краткая сводка характеристик товаров по группам."""
    result = item_stats.groupby("Group", observed=True).agg(
        Товаров=("Total_qty", "count"),
        Доля_нулей=("Zero_share", "mean"),
        Средний_спрос=("Mean_qty", "mean"),
        Средний_CV=("CV", "mean"),
    )
    result.index.name = "Группа спроса"
    return result


def plot_panel_distributions(train_df: pd.DataFrame, item_stats: pd.DataFrame) -> None:
    """Распределение спроса и активности товаров."""
    values = train_df.to_numpy().ravel()
    values = values[values > 0]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(np.log1p(values), bins=40)
    axes[0].set_title("Положительный Quantity (log1p)")
    axes[1].hist(item_stats["Nonzero_days"], bins=25)
    axes[1].set_title("Число дней с продажами")
    axes[2].hist(item_stats["Zero_share"] * 100, bins=20)
    axes[2].set_title("Доля нулевых дней, %")
    for ax in axes:
        ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()


def plot_sample_series(train_df: pd.DataFrame, item_stats: pd.DataFrame) -> None:
    """Примеры рядов из трёх групп регулярности."""
    groups = [g for g in ("Regular", "Intermittent", "Sparse") if (item_stats["Group"] == g).any()]
    fig, axes = plt.subplots(len(groups), 1, figsize=(13, 3 * len(groups)), sharex=True)
    axes = np.atleast_1d(axes)

    for ax, group in zip(axes, groups):
        code = item_stats[item_stats["Group"] == group].sort_values("Total_qty", ascending=False).index[0]
        ax.plot(train_df.index, train_df[code], color="steelblue")
        ax.set_title(f"{group} | StockCode: {code} | Доля нулей: {item_stats.loc[code, 'Zero_share']:.1%}")
        ax.set_ylabel("Quantity")
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Дата")
    plt.tight_layout()
    plt.show()


# 3. Rolling-origin и Seasonal-Naive

def get_rolling_origins(
    index: pd.DatetimeIndex,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    horizon: int = 14,
    step: int = 7,
) -> list[int]:
    """Позиции начала прогноза с полным горизонтом внутри выбранного периода."""
    start = index.get_loc(start_date)
    end = index.get_loc(end_date)
    origins = list(range(start, end - horizon + 2, step))
    if not origins:
        raise ValueError("В выбранном периоде нет точек с полным горизонтом прогноза.")
    return origins


def forecast_seasonal_naive_rolling(
    panel: pd.DataFrame,
    origins: list[int],
    horizon: int = 14,
    lookback_weeks: int = 12,
) -> pd.DataFrame:
    """P10/P50/P90 по последним значениям того же дня недели."""
    values = panel.to_numpy(dtype=float)
    records = []
    lookback = lookback_weeks * 7

    for origin in origins:
        history_start = max(0, origin - lookback)
        history = values[history_start:origin]
        for h in range(horizon):
            target_pos = origin + h
            offset = (target_pos - history_start) % 7
            same_weekday = history[offset::7]
            q10, q50, q90 = np.quantile(same_weekday, [0.1, 0.5, 0.9], axis=0)

            for i, code in enumerate(panel.columns):
                records.append({
                    "origin_date": panel.index[origin - 1],
                    "date": panel.index[target_pos],
                    "horizon_step": h + 1,
                    "StockCode": code,
                    "y_true": values[target_pos, i],
                    "P10": q10[i],
                    "P50": q50[i],
                    "P90": q90[i],
                })

    return pd.DataFrame(records)


# 4. Глобальная DLinear-подобная модель

class GlobalDLinear(nn.Module):
    """Глобальная линейная модель с трендовой и сезонной компонентами."""

    def __init__(
        self,
        context_length: int,
        prediction_length: int,
        moving_average_kernel: int = 7,
    ):
        super().__init__()
        if moving_average_kernel % 2 == 0:
            raise ValueError("Размер окна скользящего среднего должен быть нечётным.")
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.moving_average_kernel = moving_average_kernel
        self.trend_linear = nn.Linear(context_length, prediction_length)
        self.seasonal_linear = nn.Linear(context_length, prediction_length)
        nn.init.zeros_(self.seasonal_linear.bias)

    def moving_average(self, x: torch.Tensor) -> torch.Tensor:
        pad = self.moving_average_kernel // 2
        x_padded = F.pad(x.unsqueeze(1), (pad, pad), mode="replicate")
        return F.avg_pool1d(
            x_padded, kernel_size=self.moving_average_kernel, stride=1
        ).squeeze(1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trend_history = self.moving_average(x)
        seasonal_history = x - trend_history

        trend_forecast = F.softplus(self.trend_linear(trend_history))
        seasonal_raw = self.seasonal_linear(seasonal_history)
        seasonal_adjustment = torch.maximum(seasonal_raw, -trend_forecast)
        return trend_forecast, seasonal_adjustment


def get_aligned_training_origins(
    end_pos: int,
    context_length: int,
    prediction_length: int,
    stride: int,
    origin_anchor: int,
) -> list[int]:
    """Точки начала обучающих окон с той же фазой недели, что и validation/test."""
    if stride < 1:
        raise ValueError("Шаг между обучающими окнами должен быть положительным.")

    first_origin = context_length + ((origin_anchor - context_length) % stride)
    last_origin = end_pos - prediction_length
    origins = list(range(first_origin, last_origin + 1, stride))

    if not origins:
        raise ValueError("Недостаточно данных для формирования обучающих окон.")

    return origins


def _make_dlinear_windows(
    panel: pd.DataFrame,
    end_pos: int,
    scales: np.ndarray,
    context_length: int,
    prediction_length: int,
    stride: int,
    origin_anchor: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Окна для всех товаров. Календарная фаза прогноза совпадает с validation/test."""
    values = panel.iloc[:end_pos].to_numpy(dtype=np.float32)
    scales = np.asarray(scales, dtype=np.float32)

    if end_pos < context_length + prediction_length:
        raise ValueError("Недостаточно данных для формирования обучающих окон.")

    origins = get_aligned_training_origins(
        end_pos=end_pos,
        context_length=context_length,
        prediction_length=prediction_length,
        stride=stride,
        origin_anchor=origin_anchor,
    )

    x_parts, y_parts = [], []
    for origin in origins:
        x_parts.append(values[origin - context_length:origin].T / scales[:, None])
        y_parts.append(values[origin:origin + prediction_length].T / scales[:, None])

    x = np.concatenate(x_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    return torch.from_numpy(x), torch.from_numpy(y)


def _dlinear_validation_mae(
    model: GlobalDLinear,
    panel: pd.DataFrame,
    origins: list[int],
    scales: np.ndarray,
    context_length: int,
    prediction_length: int,
    device: torch.device,
) -> float:
    """MAE по rolling-origin валидации без промежуточного создания DataFrame."""
    model.eval()
    scale_array = np.asarray(scales, dtype=np.float32)
    total_error = 0.0
    total_values = 0

    with torch.no_grad():
        for origin in origins:
            history = panel.iloc[origin - context_length:origin].to_numpy(dtype=np.float32).T
            x = torch.from_numpy(history / scale_array[:, None]).to(device)
            trend, seasonal = model(x)
            prediction = (trend + seasonal).cpu().numpy() * scale_array[:, None]
            actual = panel.iloc[origin:origin + prediction_length].to_numpy(dtype=np.float32).T
            total_error += np.abs(actual - prediction).sum()
            total_values += actual.size

    return float(total_error / max(total_values, 1))


def fit_dlinear_model(
    panel: pd.DataFrame,
    end_pos: int,
    params: dict,
    epochs: int,
    random_seed: int = 42,
    val_origins: list[int] | None = None,
    origin_anchor: int | None = None,
) -> tuple[GlobalDLinear, pd.Series, pd.DataFrame, int]:
    """Обучение общей модели; при наличии val_origins выбирается лучший epoch."""
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)

    if origin_anchor is None:
        if val_origins:
            origin_anchor = val_origins[0]
        else:
            raise ValueError("Для обучения нужно явно передать origin_anchor.")

    train_part = panel.iloc[:end_pos]
    scales = train_part.abs().mean(axis=0).replace(0, 1.0)
    scale_array = scales.to_numpy(dtype=np.float32)

    x, y = _make_dlinear_windows(
        panel=panel,
        end_pos=end_pos,
        scales=scale_array,
        context_length=params["context_length"],
        prediction_length=params["prediction_length"],
        stride=params["train_stride"],
        origin_anchor=origin_anchor,
    )

    generator = torch.Generator()
    generator.manual_seed(random_seed)
    loader = DataLoader(
        TensorDataset(x, y),
        batch_size=params["batch_size"],
        shuffle=True,
        generator=generator,
        drop_last=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GlobalDLinear(
        context_length=params["context_length"],
        prediction_length=params["prediction_length"],
        moving_average_kernel=params["moving_average_kernel"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params["learning_rate"],
        weight_decay=params["weight_decay"],
    )
    loss_function = nn.SmoothL1Loss(beta=params["huber_beta"])

    best_score = np.inf
    best_epoch = epochs
    best_state = None
    patience_count = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        batch_losses = []

        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            trend, seasonal = model(x_batch)
            prediction = trend + seasonal
            loss = loss_function(prediction, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))

        train_loss = float(np.mean(batch_losses))
        row = {"Epoch": epoch, "Train Loss": train_loss}

        if val_origins:
            val_mae = _dlinear_validation_mae(
                model=model,
                panel=panel,
                origins=val_origins,
                scales=scale_array,
                context_length=params["context_length"],
                prediction_length=params["prediction_length"],
                device=device,
            )
            row["Validation MAE"] = val_mae

            if val_mae < best_score - 1e-6:
                best_score = val_mae
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                patience_count = 0
            else:
                patience_count += 1
        history.append(row)

        if val_origins and patience_count >= params["patience"]:
            break

    if val_origins and best_state is not None:
        model.load_state_dict(best_state)

    return model, scales, pd.DataFrame(history), best_epoch


def forecast_dlinear_rolling(
    model: GlobalDLinear,
    panel: pd.DataFrame,
    origins: list[int],
    scales: pd.Series,
    params: dict,
) -> pd.DataFrame:
    """Прогноз с отдельным сохранением трендового и сезонного вкладов."""
    model.eval()
    scale_array = scales.reindex(panel.columns).to_numpy(dtype=np.float32)
    context_length = params["context_length"]
    prediction_length = params["prediction_length"]
    device = next(model.parameters()).device
    records = []

    with torch.no_grad():
        for origin in origins:
            if origin < context_length or origin + prediction_length > len(panel):
                raise ValueError("Для точки отсчёта нет полной истории или горизонта.")

            history = panel.iloc[origin - context_length:origin].to_numpy(dtype=np.float32).T
            x = torch.from_numpy(history / scale_array[:, None]).to(device)
            trend, seasonal = model(x)

            trend_values = trend.cpu().numpy() * scale_array[:, None]
            seasonal_values = seasonal.cpu().numpy() * scale_array[:, None]
            forecast_values = trend_values + seasonal_values
            actual_values = panel.iloc[origin:origin + prediction_length].to_numpy(dtype=np.float32).T

            for i, code in enumerate(panel.columns):
                for h in range(prediction_length):
                    records.append({
                        "origin_date": panel.index[origin - 1],
                        "date": panel.index[origin + h],
                        "horizon_step": h + 1,
                        "StockCode": code,
                        "y_true": actual_values[i, h],
                        "trend_contribution": trend_values[i, h],
                        "seasonal_contribution": seasonal_values[i, h],
                        "forecast": forecast_values[i, h],
                    })

    return pd.DataFrame(records)


# 5. Оценка точечных прогнозов

def build_point_error_tables(
    predictions: dict[str, pd.DataFrame],
    item_stats: pd.DataFrame,
    mase_scale: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Метрики по товарам, группам и моделям. MASE использует недельный naive scale."""
    parts = []
    for model_name, pred_df in predictions.items():
        part = pred_df.copy()
        part["Model"] = model_name
        if "forecast" in part.columns:
            part["y_pred"] = part["forecast"]
        else:
            part["y_pred"] = part["P50"]
        part["AbsError"] = np.abs(part["y_true"] - part["y_pred"])
        part["MASE_scale"] = part["StockCode"].map(mase_scale)
        part["ScaledAbsError"] = part["AbsError"] / part["MASE_scale"]
        part["Group"] = part["StockCode"].map(item_stats["Group"])
        parts.append(part)

    combined = pd.concat(parts, ignore_index=True)
    per_item = combined.groupby(["Model", "StockCode", "Group"], observed=True).agg(
        MAE=("AbsError", "mean"),
        MASE=("ScaledAbsError", "mean"),
    ).reset_index()

    by_group = per_item.groupby(["Group", "Model"], observed=True).agg(
        Товаров=("StockCode", "nunique"),
        Средняя_MAE=("MAE", "mean"),
        Средний_MASE=("MASE", "mean"),
        Медианный_MASE=("MASE", "median"),
    ).reset_index()

    overall = per_item.groupby("Model").agg(
        Товаров=("StockCode", "nunique"),
        Средняя_MAE=("MAE", "mean"),
        Средний_MASE=("MASE", "mean"),
        Медианный_MASE=("MASE", "median"),
        MASE_P90=("MASE", lambda x: x.quantile(0.9)),
    ).reset_index()

    return combined, per_item, by_group, overall


def summarize_item_error_spread(per_item: pd.DataFrame) -> pd.DataFrame:
    """Разброс MAE и MASE между товарами."""
    rows = []
    for model_name, part in per_item.groupby("Model"):
        rows.append({
            "Модель": model_name,
            "MAE P10": part["MAE"].quantile(0.1),
            "MAE медиана": part["MAE"].median(),
            "MAE P90": part["MAE"].quantile(0.9),
            "MASE P10": part["MASE"].quantile(0.1),
            "MASE медиана": part["MASE"].median(),
            "MASE P90": part["MASE"].quantile(0.9),
        })
    return pd.DataFrame(rows)


def calculate_horizon_errors(combined: pd.DataFrame) -> pd.DataFrame:
    """Средняя абсолютная ошибка отдельно для каждого шага прогноза."""
    return combined.groupby(["Model", "horizon_step"])["AbsError"].mean().reset_index()


def calculate_mase_scale(panel_before_test: pd.DataFrame, season_length: int = 7) -> pd.Series:
    """Средняя абсолютная ошибка недельного naive-прогноза на доступной истории."""
    scale = panel_before_test.diff(season_length).abs().iloc[season_length:].mean(axis=0)
    return scale.replace(0, np.nan)


# 6. Анализ компонент и примеров

def summarize_components(
    predictions: pd.DataFrame, item_stats: pd.DataFrame
) -> pd.DataFrame:
    """Средний масштаб трендового вклада и сезонной поправки по группам."""
    part = predictions.copy()
    part["Group"] = part["StockCode"].map(item_stats["Group"])
    part["AbsTrend"] = part["trend_contribution"].abs()
    part["AbsSeasonal"] = part["seasonal_contribution"].abs()
    part["SeasonalToTrend"] = part["AbsSeasonal"] / part["AbsTrend"].replace(0, np.nan)
    part["SeasonalPositive"] = (part["seasonal_contribution"] > 0).astype(float)

    return part.groupby("Group", observed=True).agg(
        Средний_модуль_тренда=("AbsTrend", "mean"),
        Средний_модуль_сезонной_поправки=("AbsSeasonal", "mean"),
        Медианное_отношение_сезонной_поправки=("SeasonalToTrend", "median"),
        Доля_положительной_поправки=("SeasonalPositive", "mean"),
    )


def select_interpretation_items(item_stats: pd.DataFrame) -> dict[str, str]:
    """Товары с типичным CV внутри группы и один наиболее вариативный товар."""
    selected = {}
    for group in ("Regular", "Intermittent", "Sparse"):
        part = item_stats[item_stats["Group"] == group]
        if part.empty:
            continue
        median_cv = part["CV"].median()
        code = (part["CV"] - median_cv).abs().idxmin()
        selected[group] = code

    most_variable = item_stats["CV"].idxmax()
    if most_variable not in selected.values():
        selected["Самый вариативный"] = most_variable
    return selected


def analyze_interpretation_cases(
    panel: pd.DataFrame,
    predictions: pd.DataFrame,
    item_stats: pd.DataFrame,
    example_items: dict[str, str],
    history_days: int = 28,
) -> pd.DataFrame:
    """Краткие характеристики фактического спроса на выбранных участках."""
    records = []
    for label, code in example_items.items():
        item_group = item_stats.loc[code, "Group"]
        item_preds = predictions[predictions["StockCode"] == code]

        for origin_date, forecast in item_preds.groupby("origin_date", sort=True):
            history = panel.loc[:origin_date, code].tail(history_days)
            future_mean = forecast["y_true"].mean()
            history_mean = history.mean()
            history_p90 = history.quantile(0.9)
            future_max = forecast["y_true"].max()
            records.append({
                "Тип ряда": label,
                "Группа": item_group,
                "StockCode": code,
                "Точка отсчёта": origin_date,
                "Нулевых дней в будущем": int((forecast["y_true"] == 0).sum()),
                "Средний спрос в истории": history_mean,
                "Средний спрос в будущем": future_mean,
                "Максимум в будущем": future_max,
                "Максимум / P90 истории": future_max / history_p90 if history_p90 > 0 else np.nan,
                "Отношение средних": future_mean / history_mean if history_mean > 0 else np.nan,
                "MAE прогноза": np.abs(forecast["y_true"] - forecast["forecast"]).mean(),
            })

    return pd.DataFrame(records)


def plot_component_forecasts(
    panel: pd.DataFrame,
    predictions: pd.DataFrame,
    example_items: dict[str, str],
    origin_dates: list[pd.Timestamp],
    history_days: int = 56,
) -> None:
    """История, факт, прогноз и оба вклада на нескольких товарах и участках."""
    n_rows = len(example_items)
    n_cols = len(origin_dates)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(7 * n_cols, 3.8 * n_rows),
        squeeze=False,
    )

    for row, (label, code) in enumerate(example_items.items()):
        for col, origin_date in enumerate(origin_dates):
            ax = axes[row, col]
            part = predictions[
                (predictions["StockCode"] == code)
                & (predictions["origin_date"] == origin_date)
            ].sort_values("date")

            history = panel.loc[:origin_date, code].tail(history_days)
            if part.empty:
                ax.set_visible(False)
                continue

            ax.plot(history.index, history.values, color="gray", label="История")
            ax.plot(part["date"], part["y_true"], color="black", marker="o", label="Факт")
            ax.plot(part["date"], part["forecast"], color="steelblue", linestyle="--", label="DLinear")
            ax.plot(part["date"], part["trend_contribution"], color="seagreen", linestyle="-.", label="Тренд")
            ax.plot(part["date"], part["seasonal_contribution"], color="darkorange", linestyle=":", label="Сезонная поправка")
            ax.axvline(origin_date, color="black", linestyle=":", alpha=0.5)
            ax.set_title(f"{label} | {code} | {origin_date.date()}")
            ax.set_ylabel("Quantity")
            ax.grid(alpha=0.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=9)
    fig.supxlabel("Дата")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


def plot_horizon_errors(horizon_errors: pd.DataFrame) -> None:
    """Ошибка моделей по шагам горизонта."""
    fig, ax = plt.subplots(figsize=(10, 4))
    for model_name, part in horizon_errors.groupby("Model"):
        ax.plot(part["horizon_step"], part["AbsError"], marker="o", label=model_name)
    ax.set_xlabel("Шаг прогноза")
    ax.set_ylabel("MAE")
    ax.set_title("Изменение ошибки по горизонту")
    ax.set_xticks(sorted(horizon_errors["horizon_step"].unique()))
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_item_error_spread(per_item: pd.DataFrame) -> None:
    """Распределение MASE по товарам."""
    models = list(per_item["Model"].unique())
    values = [
        per_item.loc[per_item["Model"] == model, "MASE"].dropna().to_numpy()
        for model in models
    ]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot(values, labels=models, showfliers=False)
    ax.set_ylabel("MASE")
    ax.set_title("Разброс ошибки между товарами")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()


# 7. Residual DLinear

class ResidualDLinear(nn.Module):
    """DLinear для прогноза ошибки сезонной наивной модели."""

    def __init__(
        self,
        context_length: int,
        prediction_length: int,
        moving_average_kernel: int = 7,
    ):
        super().__init__()
        if moving_average_kernel % 2 == 0:
            raise ValueError("Размер окна скользящего среднего должен быть нечётным.")

        self.context_length = context_length
        self.prediction_length = prediction_length
        self.moving_average_kernel = moving_average_kernel
        self.trend_linear = nn.Linear(context_length, prediction_length)
        self.seasonal_linear = nn.Linear(context_length, prediction_length)

    def moving_average(self, x: torch.Tensor) -> torch.Tensor:
        pad = self.moving_average_kernel // 2
        x_padded = F.pad(x.unsqueeze(1), (pad, pad), mode="replicate")
        return F.avg_pool1d(
            x_padded, kernel_size=self.moving_average_kernel, stride=1
        ).squeeze(1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trend_history = self.moving_average(x)
        seasonal_history = x - trend_history
        trend_correction = self.trend_linear(trend_history)
        seasonal_correction = self.seasonal_linear(seasonal_history)
        return trend_correction, seasonal_correction


def build_causal_residual_panel(
    panel: pd.DataFrame,
    lookback_weeks: int = 12,
) -> pd.DataFrame:
    """Остатки относительно недельной медианы, рассчитанной только по прошлым дням."""
    values = panel.to_numpy(dtype=np.float32)
    residuals = np.zeros_like(values)
    lookback_days = lookback_weeks * 7

    for t in range(1, len(panel)):
        history_start = max(0, t - lookback_days)
        history = values[history_start:t]
        offset = (t - history_start) % 7
        same_weekday = history[offset::7]

        if len(same_weekday):
            baseline = np.median(same_weekday, axis=0)
            residuals[t] = values[t] - baseline

    return pd.DataFrame(
        residuals,
        index=panel.index,
        columns=panel.columns,
    )


def get_residual_training_origins(
    end_pos: int,
    context_length: int,
    prediction_length: int,
    lookback_weeks: int = 12,
    stride: int = 1,
) -> list[int]:
    """Окна, где каждый элемент residual-истории имеет полный lookback baseline."""
    if stride < 1:
        raise ValueError("Шаг между окнами должен быть положительным.")

    first_origin = context_length + lookback_weeks * 7
    last_origin = end_pos - prediction_length
    origins = list(range(first_origin, last_origin + 1, stride))

    if not origins:
        raise ValueError("Недостаточно данных для формирования residual-окон.")

    return origins


def _seasonal_naive_forecast_array(
    values: np.ndarray,
    origin: int,
    horizon: int,
    lookback_weeks: int = 12,
) -> np.ndarray:
    """P50 сезонного наивного прогноза в формате horizon x items."""
    lookback_days = lookback_weeks * 7
    history_start = max(0, origin - lookback_days)
    history = values[history_start:origin]

    if len(history) == 0:
        raise ValueError("Для сезонного baseline нет доступной истории.")

    forecasts = []
    for h in range(horizon):
        target_pos = origin + h
        offset = (target_pos - history_start) % 7
        same_weekday = history[offset::7]

        if len(same_weekday) == 0:
            raise ValueError("Недостаточно наблюдений для расчёта сезонного baseline.")

        forecasts.append(np.quantile(same_weekday, 0.5, axis=0))

    return np.asarray(forecasts, dtype=np.float32)


def _make_residual_dlinear_windows(
    panel: pd.DataFrame,
    residual_panel: pd.DataFrame,
    end_pos: int,
    scales: np.ndarray,
    context_length: int,
    prediction_length: int,
    lookback_weeks: int,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Формирует окна истории и остатки относительно baseline для каждого origin."""
    if not panel.index.equals(residual_panel.index):
        raise ValueError("Индексы panel и residual_panel не совпадают.")
    if not panel.columns.equals(residual_panel.columns):
        raise ValueError("Товары panel и residual_panel не совпадают.")

    values = panel.iloc[:end_pos].to_numpy(dtype=np.float32)
    residual_values = residual_panel.iloc[:end_pos].to_numpy(dtype=np.float32)
    scales = np.asarray(scales, dtype=np.float32)

    origins = get_residual_training_origins(
        end_pos=end_pos,
        context_length=context_length,
        prediction_length=prediction_length,
        lookback_weeks=lookback_weeks,
        stride=stride,
    )

    x_parts, y_parts = [], []
    for origin in origins:
        x = residual_values[origin - context_length:origin].T
        x_parts.append(x / scales[:, None])

        baseline = _seasonal_naive_forecast_array(
            values=values,
            origin=origin,
            horizon=prediction_length,
            lookback_weeks=lookback_weeks,
        )
        future = values[origin:origin + prediction_length].T
        target_residual = future - baseline.T
        y_parts.append(target_residual / scales[:, None])

    x_tensor = torch.from_numpy(np.concatenate(x_parts, axis=0))
    y_tensor = torch.from_numpy(np.concatenate(y_parts, axis=0))
    return x_tensor, y_tensor


def _residual_dlinear_validation_mae(
    model: ResidualDLinear,
    panel: pd.DataFrame,
    residual_panel: pd.DataFrame,
    origins: list[int],
    scales: np.ndarray,
    context_length: int,
    prediction_length: int,
    lookback_weeks: int,
    device: torch.device,
    alpha_grid: list[float] | None = None,
) -> float:
    """Лучшая validation MAE по заданной сетке коэффициентов поправки."""
    model.eval()
    values = panel.to_numpy(dtype=np.float32)
    residual_values = residual_panel.to_numpy(dtype=np.float32)
    scale_array = np.asarray(scales, dtype=np.float32)

    baseline_parts = []
    correction_parts = []
    actual_parts = []

    with torch.no_grad():
        for origin in origins:
            history = residual_values[origin - context_length:origin].T
            x = torch.from_numpy(history / scale_array[:, None]).to(device)

            trend, seasonal = model(x)
            correction = (trend + seasonal).cpu().numpy() * scale_array[:, None]

            baseline = _seasonal_naive_forecast_array(
                values=values,
                origin=origin,
                horizon=prediction_length,
                lookback_weeks=lookback_weeks,
            ).T
            actual = values[origin:origin + prediction_length].T

            baseline_parts.append(baseline.ravel())
            correction_parts.append(correction.ravel())
            actual_parts.append(actual.ravel())

    baseline_all = np.concatenate(baseline_parts)
    correction_all = np.concatenate(correction_parts)
    actual_all = np.concatenate(actual_parts)
    candidates = alpha_grid if alpha_grid is not None else [1.0]

    scores = [
        np.abs(
            actual_all - np.maximum(0.0, baseline_all + float(alpha) * correction_all)
        ).mean()
        for alpha in candidates
    ]
    return float(min(scores))


def fit_residual_dlinear(
    panel: pd.DataFrame,
    residual_panel: pd.DataFrame,
    end_pos: int,
    params: dict,
    lookback_weeks: int = 12,
    epochs: int = 30,
    random_seed: int = 42,
    val_origins: list[int] | None = None,
    alpha_grid: list[float] | None = None,
) -> tuple[ResidualDLinear, pd.Series, pd.DataFrame, int]:
    """Обучает DLinear на остатках baseline с нормализацией по масштабу остатков."""
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)

    scale_start = lookback_weeks * 7
    if end_pos <= scale_start:
        raise ValueError("Недостаточно данных для оценки масштаба остатков.")

    residual_train = residual_panel.iloc[scale_start:end_pos]
    scales = residual_train.abs().mean(axis=0).clip(lower=1e-3)
    scale_array = scales.to_numpy(dtype=np.float32)

    x, y = _make_residual_dlinear_windows(
        panel=panel,
        residual_panel=residual_panel,
        end_pos=end_pos,
        scales=scale_array,
        context_length=params["context_length"],
        prediction_length=params["prediction_length"],
        lookback_weeks=lookback_weeks,
        stride=params["train_stride"],
    )

    generator = torch.Generator()
    generator.manual_seed(random_seed)
    loader = DataLoader(
        TensorDataset(x, y),
        batch_size=params["batch_size"],
        shuffle=True,
        generator=generator,
        drop_last=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResidualDLinear(
        context_length=params["context_length"],
        prediction_length=params["prediction_length"],
        moving_average_kernel=params["moving_average_kernel"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params["learning_rate"],
        weight_decay=params["weight_decay"],
    )
    loss_function = nn.SmoothL1Loss(beta=params["huber_beta"])

    best_score = np.inf
    best_epoch = epochs
    best_state = None
    patience_count = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        batch_losses = []

        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            trend, seasonal = model(x_batch)
            residual_prediction = trend + seasonal
            loss = loss_function(residual_prediction, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))

        row = {
            "Epoch": epoch,
            "Train Loss": float(np.mean(batch_losses)),
        }

        if val_origins:
            val_mae = _residual_dlinear_validation_mae(
                model=model,
                panel=panel,
                residual_panel=residual_panel,
                origins=val_origins,
                scales=scale_array,
                context_length=params["context_length"],
                prediction_length=params["prediction_length"],
                lookback_weeks=lookback_weeks,
                device=device,
                alpha_grid=alpha_grid,
            )
            row["Validation MAE"] = val_mae

            if val_mae < best_score - 1e-6:
                best_score = val_mae
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                patience_count = 0
            else:
                patience_count += 1

        history.append(row)

        if val_origins and patience_count >= params["patience"]:
            break

    if val_origins and best_state is not None:
        model.load_state_dict(best_state)

    return model, scales, pd.DataFrame(history), best_epoch


def forecast_residual_dlinear_rolling(
    model: ResidualDLinear,
    panel: pd.DataFrame,
    residual_panel: pd.DataFrame,
    origins: list[int],
    scales: pd.Series,
    params: dict,
    lookback_weeks: int = 12,
) -> pd.DataFrame:
    """Прогноз baseline и residual-компонент на заданных rolling-origin точках."""
    if not panel.index.equals(residual_panel.index):
        raise ValueError("Индексы panel и residual_panel не совпадают.")
    if not panel.columns.equals(residual_panel.columns):
        raise ValueError("Товары panel и residual_panel не совпадают.")

    model.eval()
    values = panel.to_numpy(dtype=np.float32)
    residual_values = residual_panel.to_numpy(dtype=np.float32)
    scale_array = scales.reindex(panel.columns).to_numpy(dtype=np.float32)
    context_length = params["context_length"]
    prediction_length = params["prediction_length"]
    device = next(model.parameters()).device
    records = []

    with torch.no_grad():
        for origin in origins:
            if origin < max(context_length, lookback_weeks * 7):
                raise ValueError("Для прогноза недостаточно истории.")
            if origin + prediction_length > len(panel):
                raise ValueError("Для точки отсчёта нет полного горизонта.")

            history = residual_values[origin - context_length:origin].T
            x = torch.from_numpy(history / scale_array[:, None]).to(device)
            trend, seasonal = model(x)

            trend_values = trend.cpu().numpy() * scale_array[:, None]
            seasonal_values = seasonal.cpu().numpy() * scale_array[:, None]
            residual_prediction = trend_values + seasonal_values

            baseline = _seasonal_naive_forecast_array(
                values=values,
                origin=origin,
                horizon=prediction_length,
                lookback_weeks=lookback_weeks,
            )
            actual = values[origin:origin + prediction_length]

            for h in range(prediction_length):
                for i, code in enumerate(panel.columns):
                    records.append({
                        "origin_date": panel.index[origin - 1],
                        "date": panel.index[origin + h],
                        "horizon_step": h + 1,
                        "StockCode": code,
                        "y_true": actual[h, i],
                        "baseline": baseline[h, i],
                        "residual_trend": trend_values[i, h],
                        "residual_seasonal": seasonal_values[i, h],
                        "residual_prediction": residual_prediction[i, h],
                    })

    return pd.DataFrame(records)


def apply_residual_alpha(
    predictions: pd.DataFrame,
    alpha: float,
) -> pd.DataFrame:
    """Добавляет выбранную долю residual-прогноза к сезонному baseline."""
    result = predictions.copy()
    result["alpha"] = float(alpha)
    result["forecast"] = np.maximum(
        0.0,
        result["baseline"] + alpha * result["residual_prediction"],
    )
    return result


def select_residual_alpha(
    validation_predictions: pd.DataFrame,
    alpha_grid: list[float] | np.ndarray,
) -> pd.DataFrame:
    """Подбор одного общего alpha по MAE на validation."""
    y_true = validation_predictions["y_true"].to_numpy(dtype=float)
    baseline = validation_predictions["baseline"].to_numpy(dtype=float)
    residual = validation_predictions["residual_prediction"].to_numpy(dtype=float)

    rows = []
    for alpha in alpha_grid:
        forecast = np.maximum(0.0, baseline + float(alpha) * residual)
        rows.append({
            "Alpha": float(alpha),
            "MAE": float(np.mean(np.abs(y_true - forecast))),
        })

    return pd.DataFrame(rows).sort_values(
        ["MAE", "Alpha"], ascending=[True, True]
    ).reset_index(drop=True)


def plot_residual_forecast_examples(
    panel: pd.DataFrame,
    predictions: pd.DataFrame,
    example_items: dict[str, str],
    origin_date: pd.Timestamp,
    history_days: int = 56,
) -> None:
    """Сравнение факта, baseline и residual-прогноза на выбранных товарах."""
    fig, axes = plt.subplots(
        len(example_items),
        1,
        figsize=(12, 3.2 * len(example_items)),
        squeeze=False,
    )

    for ax, (label, code) in zip(axes[:, 0], example_items.items()):
        part = predictions[
            (predictions["StockCode"] == code)
            & (predictions["origin_date"] == origin_date)
        ].sort_values("date")
        history = panel.loc[:origin_date, code].tail(history_days)

        ax.plot(history.index, history.values, color="gray", label="История")
        ax.plot(part["date"], part["y_true"], color="black", marker="o", label="Факт")
        ax.plot(part["date"], part["baseline"], linestyle="--", label="Seasonal-Naive")
        ax.plot(part["date"], part["forecast"], linestyle="-.", label="Residual-DLinear")
        ax.axvline(origin_date, color="black", linestyle=":", alpha=0.5)
        ax.set_title(f"{label} | {code} | {origin_date.date()}")
        ax.set_ylabel("Quantity")
        ax.grid(alpha=0.3)
        ax.legend()

    axes[-1, 0].set_xlabel("Дата")
    plt.tight_layout()
    plt.show()
