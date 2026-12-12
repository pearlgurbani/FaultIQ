
import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests


def analyze_root_causes(df):
    """
    Identify event transitions associated with failed blocks.

    Required columns:
    BlockId, Label, Features
    Label values: Fail and Success
    """

    required = ["BlockId", "Label", "Features"]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.drop_duplicates("BlockId").copy()

    df["Events"] = df["Features"].apply(
        lambda x: __import__("re").findall(r"E\d+", str(x))
    )

    df["Transitions"] = df["Events"].apply(
        lambda events: set(zip(events, events[1:]))
    )

    total_fail = (df["Label"] == "Fail").sum()
    total_success = (df["Label"] == "Success").sum()

    if total_fail == 0 or total_success == 0:
        raise ValueError("Both Fail and Success blocks are required.")

    all_transitions = set()

    for transitions in df["Transitions"]:
        all_transitions.update(transitions)

    results = []

    for source, target in all_transitions:

        present = df["Transitions"].apply(
            lambda transitions: (source, target) in transitions
        )

        fail_present = ((df["Label"] == "Fail") & present).sum()
        fail_absent = total_fail - fail_present

        success_present = ((df["Label"] == "Success") & present).sum()
        success_absent = total_success - success_present

        odds_ratio, p_value = fisher_exact([
            [fail_present, fail_absent],
            [success_present, success_absent]
        ])

        results.append({
            "Transition": f"{source} -> {target}",
            "Fail_Count": int(fail_present),
            "Success_Count": int(success_present),
            "Odds_Ratio": odds_ratio,
            "P_Value": p_value
        })

    result_df = pd.DataFrame(results)

    if not result_df.empty:
        result_df["Adjusted_P_Value"] = multipletests(
            result_df["P_Value"],
            method="fdr_bh"
        )[1]

        result_df = result_df.sort_values(
            "Adjusted_P_Value"
        ).reset_index(drop=True)

    return result_df
