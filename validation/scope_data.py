"""External non-banking examples from the official CLINC150 splits."""
import pandas as pd

from contextiq.data import prepare_splits, text_key

SOURCE = "clinc/clinc_oos"
CONFIG = "small"
NON_BANKING = (
    "weather", "restaurant_reviews", "restaurant_reservation", "restaurant_suggestion",
    "nutrition_info", "meal_suggestion", "cook_time", "recipe", "ingredients_list",
    "traffic", "directions", "book_flight", "flight_status", "book_hotel",
    "lost_luggage", "car_rental", "oil_change_how", "tire_pressure",
    "play_music", "next_song", "what_song", "alarm", "timer", "calendar",
    "schedule_meeting", "reminder", "smart_home", "change_volume",
    "shopping_list", "tell_joke", "translate", "spelling", "definition",
    "current_location", "international_visa",
)


def load_scope_negatives(banking_frames):
    from datasets import load_dataset

    dataset = load_dataset(SOURCE, CONFIG)
    label_col = "intent" if "intent" in dataset["train"].features else "label"
    labels = dataset["train"].features[label_col].names
    selected = {labels.index(label) for label in NON_BANKING}
    bank_keys = set(pd.concat([frame.text for frame in banking_frames.values()]).map(text_key))
    frames = {}
    for split in ("train", "validation", "test"):
        frame = dataset[split].to_pandas()
        frame = frame.loc[frame[label_col].isin(selected), ["text", label_col]].rename(columns={label_col: "label"})
        frames[split] = frame.loc[~frame.text.map(text_key).isin(bank_keys)].reset_index(drop=True)
    cleaned, _ = prepare_splits(frames)
    if any(frame.empty for frame in cleaned.values()):
        raise ValueError("Non-banking split is empty.")
    return cleaned


def collect_predictions(frame, models, gate=None, banking=False):
    """Cache leading scores so policy comparisons never rerun neural inference."""
    from contextiq.policy import domain_score
    from contextiq.predict import predict_task, top_candidates, validate_message

    labels = models["cnn"][1]
    rows = []
    for start in range(0, len(frame), 128):
        batch = frame.iloc[start:start + 128]
        valid = []
        for text, target in batch[["text", "label"]].itertuples(index=False, name=None):
            expected = labels[target] if banking else None
            try:
                valid.append((validate_message(text), expected))
            except ValueError:
                rows.append((None, expected, None, 0, None))
        if not valid:
            continue
        scores, known = predict_task(models, [text for text, _ in valid])
        for i, (text, expected) in enumerate(valid):
            leading = top_candidates({arch: values[i] for arch, values in scores.items()}, labels)
            scope = domain_score(text, gate) if gate else None
            rows.append((text, expected, leading, float(known[i]), scope))
    return rows


def review_rows(rows, policy=None):
    from contextiq.predict import review_task
    from contextiq.reliability import decision_summary

    decisions = [review_task("intent", text, scores, coverage, policy, scope)["label"] if text else None
                 for text, _, scores, coverage, scope in rows]
    return decision_summary(decisions, [expected for _, expected, _, _, _ in rows])
