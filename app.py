from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

st.set_page_config(page_title="Power Load Prediction", layout="wide")


ORDER = ["Light_Load", "Medium_Load", "Maximum_Load"]
SENSORS = ["Usage_kWh", "Lagging_Reactive", "Leading_Reactive", "CO2"]
NUM_COLS = SENSORS + ["Lagging_PF", "Leading_PF", "NSM"]
FEATURES = [
    "Usage_kWh",
    "Lagging_Reactive",
    "Leading_Reactive",
    "CO2",
    "NSM",
    "Hour",
    "DayOfWeek",
    "IsWeekend",
    "IsWinter",
    "Usage_Past_1h",
    "Usage_Past_6h",
    "Usage_Past_24h",
    "Total_Reactive",
]
DATA_PATH = Path(__file__).resolve().parent / "data" / "load_data.csv"


def standardise_name(column):
    name = (
        column.lower()
        .replace(" ", "")
        .replace("_", "")
        .replace(".", "")
        .replace("(", "")
        .replace(")", "")
    )
    if "date" in name:
        return "Date"
    if "loadtype" in name:
        return "Load_Type"
    if "usage" in name:
        return "Usage_kWh"
    if "nsm" in name:
        return "NSM"
    if "co2" in name:
        return "CO2"
    if "lagging" in name and "powerfactor" in name:
        return "Lagging_PF"
    if "leading" in name and "powerfactor" in name:
        return "Leading_PF"
    if "lagging" in name and "reactive" in name:
        return "Lagging_Reactive"
    if "leading" in name and "reactive" in name:
        return "Leading_Reactive"
    return column


def load_and_prepare_data():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    raw = pd.read_csv(DATA_PATH, dtype=str).rename(columns=standardise_name)
    required = {"Date", "Load_Type", *NUM_COLS}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")

    long_decimals = pd.DataFrame(
        {
            column: raw[column].str.split(".").str[1].str.len().fillna(0) > 2
            for column in NUM_COLS
        }
    )
    data = raw.copy()
    data["Date"] = pd.to_datetime(
        data["Date"], format="%d-%m-%Y %H:%M", errors="coerce"
    )
    if data["Date"].isna().any():
        raise ValueError("Dataset contains dates that do not match DD-MM-YYYY HH:MM.")

    for column in NUM_COLS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    for column in SENSORS:
        data.loc[long_decimals[column], column] = np.nan

    is_midnight = (data["Date"].dt.hour == 0) & (data["Date"].dt.minute == 0)
    data["Date"] += pd.to_timedelta(is_midnight.astype(int), unit="D")
    data = data.loc[~data["Date"].duplicated(keep="first")].copy()
    data = data.sort_values("Date", kind="stable").reset_index(drop=True)

    if not data["Date"].diff().dropna().eq(pd.Timedelta(minutes=15)).all():
        raise ValueError("Dataset timestamps must be continuous 15-minute readings.")

    data["NSM"] = (
        data["Date"].dt.hour * 3600 + data["Date"].dt.minute * 60
    )
    data["Load_Type"] = data["Load_Type"].str.strip()
    unexpected_labels = set(data["Load_Type"].dropna()).difference(ORDER)
    if data["Load_Type"].isna().any() or unexpected_labels:
        raise ValueError("Dataset contains missing or unsupported Load_Type labels.")

    data["Interval_Start"] = data["Date"] - pd.Timedelta(minutes=15)
    data["Hour"] = data["Interval_Start"].dt.hour
    data["Month"] = data["Interval_Start"].dt.month
    data["DayOfWeek"] = data["Interval_Start"].dt.dayofweek
    data["IsWeekend"] = (data["DayOfWeek"] >= 5).astype(int)
    data["IsWinter"] = data["Month"].isin([11, 12, 1, 2]).astype(int)
    data["Total_Reactive"] = data["Lagging_Reactive"] + data["Leading_Reactive"]

    for name, hours in [("Usage_Past_1h", 1), ("Usage_Past_6h", 6), ("Usage_Past_24h", 24)]:
        data[name] = (
            data["Usage_kWh"]
            .rolling(hours * 4, min_periods=1)
            .mean()
            .shift(1)
        )

    data["YearMonth"] = data["Interval_Start"].dt.to_period("M")
    return data


def prepare_batch_input(uploaded_data):
    batch = uploaded_data.rename(columns=standardise_name).copy()
    if batch.columns.duplicated().any():
        raise ValueError("CSV has duplicate columns after standardizing its headers.")

    required = {"Date", *SENSORS}
    missing = required.difference(batch.columns)
    if missing:
        raise ValueError(
            f"CSV is missing required columns: {', '.join(sorted(missing))}"
        )
    if batch.empty:
        raise ValueError("CSV contains no readings.")

    raw_dates = batch["Date"]
    dates = pd.to_datetime(
        raw_dates, format="%d-%m-%Y %H:%M", errors="coerce"
    )
    fallback = dates.isna()
    dates.loc[fallback] = pd.to_datetime(raw_dates.loc[fallback], errors="coerce")
    if dates.isna().any():
        raise ValueError(
            "CSV contains invalid dates. Use DD-MM-YYYY HH:MM or YYYY-MM-DD HH:MM."
        )
    batch["Date"] = dates

    for column in SENSORS:
        raw_values = batch[column].astype(str)
        long_decimals = (
            raw_values.str.split(".").str[1].str.len().fillna(0) > 2
        )
        batch[column] = pd.to_numeric(batch[column], errors="coerce")
        batch.loc[long_decimals, column] = np.nan

    is_midnight = (batch["Date"].dt.hour == 0) & (batch["Date"].dt.minute == 0)
    batch["Date"] += pd.to_timedelta(is_midnight.astype(int), unit="D")
    duplicate_dates = batch["Date"].duplicated(keep="first")
    duplicates_removed = int(duplicate_dates.sum())
    batch = batch.loc[~duplicate_dates].copy()
    batch = batch.sort_values("Date", kind="stable").reset_index(drop=True)

    intervals = batch["Date"].diff().dropna()
    if not intervals.eq(pd.Timedelta(minutes=15)).all():
        raise ValueError(
            "Readings must be continuous 15-minute intervals. Include every interval "
            "in the uploaded batch so past-usage features can be calculated correctly."
        )

    batch["NSM"] = batch["Date"].dt.hour * 3600 + batch["Date"].dt.minute * 60
    batch["Interval_Start"] = batch["Date"] - pd.Timedelta(minutes=15)
    batch["Hour"] = batch["Interval_Start"].dt.hour
    batch["Month"] = batch["Interval_Start"].dt.month
    batch["DayOfWeek"] = batch["Interval_Start"].dt.dayofweek
    batch["IsWeekend"] = (batch["DayOfWeek"] >= 5).astype(int)
    batch["IsWinter"] = batch["Month"].isin([11, 12, 1, 2]).astype(int)
    batch["Total_Reactive"] = (
        batch["Lagging_Reactive"] + batch["Leading_Reactive"]
    )
    for name, hours in [
        ("Usage_Past_1h", 1),
        ("Usage_Past_6h", 6),
        ("Usage_Past_24h", 24),
    ]:
        batch[name] = (
            batch["Usage_kWh"].rolling(hours * 4, min_periods=1).mean().shift(1)
        )

    batch.attrs["duplicates_removed"] = duplicates_removed
    return batch


@st.cache_resource
def train_and_evaluate():
    data = load_and_prepare_data()
    last_month = data["YearMonth"].max()
    train = data.loc[data["YearMonth"] < last_month]
    test = data.loc[data["YearMonth"] == last_month]
    if train.empty or test.empty:
        raise ValueError("Could not create a training set and a last-month test set.")

    model = HistGradientBoostingClassifier(class_weight="balanced", random_state=42)
    model.fit(train[FEATURES], train["Load_Type"])
    predictions = model.predict(test[FEATURES])
    precision, recall, f1, _ = precision_recall_fscore_support(
        test["Load_Type"], predictions, labels=ORDER, average="macro", zero_division=0
    )
    metrics = {
        "Accuracy": accuracy_score(test["Load_Type"], predictions),
        "Precision (macro)": precision,
        "Recall (macro)": recall,
        "F1-score (macro)": f1,
    }
    matrix = confusion_matrix(test["Load_Type"], predictions, labels=ORDER)
    class_precision, class_recall, class_f1, support = (
        precision_recall_fscore_support(
            test["Load_Type"],
            predictions,
            labels=ORDER,
            average=None,
            zero_division=0,
        )
    )
    per_class_metrics = pd.DataFrame(
        {
            "Precision": class_precision,
            "Recall": class_recall,
            "F1-score": class_f1,
            "Support": support,
        },
        index=ORDER,
    )
    return model, data, last_month, metrics, matrix, per_class_metrics


st.title("Power System Load Type Prediction")
st.caption(
    "Classify industrial power readings as Light, Medium, or Maximum load. "
    "Model evaluation uses the final month as an unseen test set."
)

try:
    model, data, test_month, metrics, matrix, per_class_metrics = train_and_evaluate()
except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
    st.error(f"Could not prepare the model: {error}")
    st.stop()

metric_columns = st.columns(4)
for column, (label, value) in zip(metric_columns, metrics.items()):
    column.metric(label, f"{value:.2%}")
st.caption(
    f"Model: HistGradientBoostingClassifier · Test month: {test_month} · "
    f"{int((data['YearMonth'] == test_month).sum()):,} test readings"
)

left, right = st.columns([1, 1])
with left:
    st.subheader("Test-set confusion matrix")
    st.dataframe(
        pd.DataFrame(matrix, index=ORDER, columns=ORDER),
        use_container_width=True,
    )
with right:
    st.subheader("Load type distribution")
    distribution = (
        data["Load_Type"]
        .value_counts(normalize=True)
        .reindex(ORDER, fill_value=0)
        .rename("Share")
        .to_frame()
    )
    st.bar_chart(distribution)

st.subheader("Per-class test metrics")
st.caption("Precision, recall, and F1 are calculated separately for each load type.")
st.dataframe(
    per_class_metrics.style.format(
        {"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-score": "{:.3f}"}
    ),
    use_container_width=True,
)

st.divider()
st.subheader("Predict a reading")
st.write(
    "Enter the reading timestamp as recorded in the dataset. The timestamp is the "
    "end of a 15-minute interval; NSM and calendar features are derived automatically."
)

training_rows = data.loc[data["YearMonth"] < test_month]
sample_rows = (
    training_rows.dropna(subset=FEATURES)
    .groupby("Load_Type", sort=False)
    .head(1)
)
sample_options = {}
for index, row in sample_rows.iterrows():
    label = row["Load_Type"]
    sample_options[
        f"{label.replace('_', ' ')} example - {row['Date']:%Y-%m-%d %H:%M}"
    ] = (index, row)

sample_choice = st.selectbox(
    "Prefill with an example from the training dataset",
    ["Manual input", *sample_options],
)
selected_sample = sample_options.get(sample_choice)
if selected_sample:
    sample_index, sample = selected_sample
    if st.session_state.get("_loaded_sample_index") != sample_index:
        st.session_state["reading_date"] = sample["Date"].date()
        st.session_state["reading_time"] = sample["Date"].time()
        st.session_state["usage"] = float(sample["Usage_kWh"])
        st.session_state["lagging"] = float(sample["Lagging_Reactive"])
        st.session_state["leading"] = float(sample["Leading_Reactive"])
        st.session_state["co2"] = float(sample["CO2"])
        st.session_state["include_history"] = True
        st.session_state["past_1h"] = float(sample["Usage_Past_1h"])
        st.session_state["past_6h"] = float(sample["Usage_Past_6h"])
        st.session_state["past_24h"] = float(sample["Usage_Past_24h"])
        st.session_state["_loaded_sample_index"] = sample_index
    st.caption(
        f"Prefilled from a training example. Its known dataset label is "
        f"**{sample['Load_Type'].replace('_', ' ')}**."
    )
else:
    st.session_state["_loaded_sample_index"] = None

st.session_state.setdefault("reading_date", pd.Timestamp.today().date())
st.session_state.setdefault("reading_time", pd.Timestamp.today().time())
st.session_state.setdefault("usage", 0.0)
st.session_state.setdefault("lagging", 0.0)
st.session_state.setdefault("leading", 0.0)
st.session_state.setdefault("co2", 0.0)
st.session_state.setdefault("include_history", False)
st.session_state.setdefault("past_1h", 0.0)
st.session_state.setdefault("past_6h", 0.0)
st.session_state.setdefault("past_24h", 0.0)

with st.form("prediction_form"):
    timestamp_col, usage_col, lagging_col, leading_col, co2_col = st.columns(5)
    reading_date = timestamp_col.date_input("Reading date", key="reading_date")
    reading_time = timestamp_col.time_input("Reading time", key="reading_time")
    usage = usage_col.number_input(
        "Usage (kWh)", min_value=0.0, step=0.1, key="usage"
    )
    lagging = lagging_col.number_input(
        "Lagging reactive (kVarh)", min_value=0.0, step=0.1, key="lagging"
    )
    leading = leading_col.number_input(
        "Leading reactive (kVarh)", min_value=0.0, step=0.1, key="leading"
    )
    co2 = co2_col.number_input("CO2", min_value=0.0, step=0.1, key="co2")
    include_history = st.checkbox(
        "I have prior usage readings and want to include their rolling averages",
        key="include_history",
    )
    past_1h = past_6h = past_24h = np.nan
    if include_history:
        past_columns = st.columns(3)
        past_1h = past_columns[0].number_input(
            "Average usage - previous 1 hour (kWh)",
            min_value=0.0,
            step=0.1,
            key="past_1h",
        )
        past_6h = past_columns[1].number_input(
            "Average usage - previous 6 hours (kWh)",
            min_value=0.0,
            step=0.1,
            key="past_6h",
        )
        past_24h = past_columns[2].number_input(
            "Average usage - previous 24 hours (kWh)",
            min_value=0.0,
            step=0.1,
            key="past_24h",
        )
    submitted = st.form_submit_button("Predict load type", type="primary")

if submitted:
    timestamp = pd.Timestamp.combine(reading_date, reading_time)
    interval_start = timestamp - pd.Timedelta(minutes=15)
    features = pd.DataFrame(
        [
            {
                "Usage_kWh": usage,
                "Lagging_Reactive": lagging,
                "Leading_Reactive": leading,
                "CO2": co2,
                "NSM": timestamp.hour * 3600 + timestamp.minute * 60,
                "Hour": interval_start.hour,
                "DayOfWeek": interval_start.dayofweek,
                "IsWeekend": int(interval_start.dayofweek >= 5),
                "IsWinter": int(interval_start.month in [11, 12, 1, 2]),
                "Usage_Past_1h": past_1h,
                "Usage_Past_6h": past_6h,
                "Usage_Past_24h": past_24h,
                "Total_Reactive": lagging + leading,
            }
        ],
        columns=FEATURES,
    )
    prediction = model.predict(features)[0]
    st.success(f"Predicted load type: **{prediction.replace('_', ' ')}**")
    st.caption(
        "For more reliable predictions, enter prior usage averages when available; "
        "without them the model handles these context values as missing."
    )

st.divider()
st.subheader("Batch predictions from CSV")
st.write(
    "Upload readings with a timestamp, usage, lagging and leading reactive power, "
    "and CO2. The CSV does not need a Load_Type column. For accurate rolling features, "
    "include continuous 15-minute readings in the batch."
)
template = pd.DataFrame(
    columns=[
        "Date_Time",
        "Usage_kWh",
        "Lagging_Current_Reactive.Power_kVarh",
        "Leading_Current_Reactive_Power_kVarh",
        "CO2(tCO2)",
    ]
)
st.download_button(
    "Download CSV template",
    data=template.to_csv(index=False).encode("utf-8"),
    file_name="load_type_batch_template.csv",
    mime="text/csv",
)
uploaded_file = st.file_uploader("Choose a readings CSV", type=["csv"])
if uploaded_file is not None:
    try:
        uploaded_data = pd.read_csv(uploaded_file, dtype=str)
        batch = prepare_batch_input(uploaded_data)
        batch_features = batch[FEATURES]
        batch_predictions = model.predict(batch_features)
        results = batch[
            ["Date", "Usage_kWh", "Lagging_Reactive", "Leading_Reactive", "CO2"]
        ].copy()
        if "Load_Type" in batch.columns:
            results["Actual_Load_Type"] = batch["Load_Type"].str.strip()
        results["Predicted_Load_Type"] = batch_predictions

        prediction_counts = (
            results["Predicted_Load_Type"]
            .value_counts()
            .reindex(ORDER, fill_value=0)
        )
        st.subheader("Predicted class counts")
        count_columns = st.columns(len(ORDER))
        for column, label in zip(count_columns, ORDER):
            column.metric(label.replace("_", " "), int(prediction_counts[label]))

        duplicates_removed = batch.attrs["duplicates_removed"]
        st.success(f"Predicted {len(results):,} readings.")
        st.caption(
            f"Showing the first {min(100, len(results)):,} rows below; class counts "
            "above cover the entire uploaded batch."
        )
        if duplicates_removed:
            st.info(f"Removed {duplicates_removed} duplicate timestamp(s).")
        st.dataframe(results.head(100), use_container_width=True)
        st.download_button(
            "Download predictions",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="load_type_predictions.csv",
            mime="text/csv",
            key="download_batch_predictions",
        )
    except (ValueError, pd.errors.ParserError) as error:
        st.error(f"Could not predict this batch: {error}")
