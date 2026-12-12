
import pandas as pd

EVENT_COLUMNS = [f"E{i}" for i in range(1, 30)]

def prepare_features(df):
    df = df.copy()

    required = EVENT_COLUMNS + ["Latency"]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[required] = df[required].fillna(0)

    event_data = df[EVENT_COLUMNS]

    df["total_events"] = event_data.sum(axis=1)
    df["active_events"] = (event_data > 0).sum(axis=1)
    df["max_event_count"] = event_data.max(axis=1)
    df["mean_event_count"] = event_data.mean(axis=1)
    df["event_std"] = event_data.std(axis=1)

    return df

