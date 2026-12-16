
import numpy as np
import pandas as pd


def transform_customer_records(raw_records, model_bundle):

    """
    Apply the exact Task 3 preprocessing to new customer records.

    Input:
        Feature-engineered customer records as a DataFrame.

    Output:
        NumPy float32 matrix in the selected model feature order.
    """

    if not isinstance(raw_records, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if raw_records.empty:
        raise ValueError("No customer records supplied.")

    numeric_columns = model_bundle["numerical_columns"]
    categorical_columns = model_bundle["categorical_columns"]

    required_columns = numeric_columns + categorical_columns

    missing = [
        col for col in required_columns
        if col not in raw_records.columns
    ]

    if missing:
        raise KeyError(
            f"Required source features are missing: {missing[:20]}"
        )

    work = raw_records[required_columns].copy()

    # Apply exactly the same categorical missing-value policy.
    for col in categorical_columns:

        work[col] = (
            work[col]
            .astype("string")
            .fillna("missing")
        )

    # Preserve numerical NaN values.
    for col in numeric_columns:

        work[col] = pd.to_numeric(
            work[col],
            errors="raise"
        )

    if numeric_columns:

        numeric_array = work[numeric_columns].to_numpy(
            dtype=np.float32,
            na_value=np.nan
        )

    else:

        numeric_array = np.empty(
            (len(work), 0),
            dtype=np.float32
        )

    encoder = model_bundle["categorical_encoder"]

    if categorical_columns:

        if encoder is None:
            raise ValueError("Saved categorical encoder is missing.")

        categorical_array = encoder.transform(
            work[categorical_columns]
        ).astype(np.float32, copy=False)

    else:

        categorical_array = np.empty(
            (len(work), 0),
            dtype=np.float32
        )

    encoded_array = np.concatenate(
        [numeric_array, categorical_array],
        axis=1
    ).astype(np.float32, copy=False)

    encoded_names = model_bundle["encoded_feature_names"]

    if encoded_array.shape[1] != len(encoded_names):

        raise ValueError("Encoded feature dimension mismatch.")

    encoded_frame = pd.DataFrame(
        encoded_array,
        columns=encoded_names
    )

    selected_columns = model_bundle["feature_columns"]

    missing_model_features = [
        col for col in selected_columns
        if col not in encoded_frame.columns
    ]

    if missing_model_features:
        raise KeyError(
            f"Selected model features missing: {missing_model_features[:10]}"
        )

    selected_frame = encoded_frame.loc[:, selected_columns]

    if np.isinf(
        selected_frame.to_numpy(dtype=np.float32)
    ).any():

        raise ValueError("Infinite feature values detected.")

    return selected_frame.to_numpy(
        dtype=np.float32,
        copy=False
    )


def predict_customer_records(raw_records, model_bundle):

    """
    Generate Good/Bad classification and score-based percentages.

    Bad is assigned when raw risk is >= the saved threshold.
    """

    model_input = transform_customer_records(
        raw_records,
        model_bundle
    )

    model = model_bundle["estimator"]

    probabilities = model.predict_proba(model_input)

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError("Bad class (1) is not available.")

    bad_position = classes.index(1)

    raw_risk = probabilities[:, bad_position]

    threshold = float(model_bundle["threshold"])

    predictions = (raw_risk >= threshold).astype(int)

    results = pd.DataFrame({

        "Raw_Risk_Score": raw_risk,

        "Classification": np.where(
            predictions == 1,
            "Bad Customer",
            "Good Customer"
        ),

        "Good_Profile_Confidence_Percent":
            (1 - raw_risk) * 100,

        "Bad_Profile_Confidence_Percent":
            raw_risk * 100

    })

    if "Customer" in raw_records.columns:

        results.insert(
            0,
            "Customer",
            raw_records["Customer"].to_numpy()
        )

    return results
