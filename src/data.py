from pathlib import Path

import numpy as np
import pandas as pd


def generate_student_dataset(
    output_path: Path = Path("data/student_performance.csv"),
    n_samples: int = 1200,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a reproducible student performance dataset if not already present."""
    if output_path.exists():
        return pd.read_csv(output_path)

    rng = np.random.default_rng(seed)
    hours_studied = rng.uniform(1.0, 10.0, n_samples).round(1)
    attendance_pct = rng.uniform(55.0, 100.0, n_samples).round(1)
    previous_scores = rng.uniform(42.0, 98.0, n_samples).round(1)
    sleep_hours = rng.uniform(4.5, 9.5, n_samples).round(1)
    extracurricular = rng.choice(["Yes", "No"], size=n_samples, p=[0.48, 0.52])
    tutoring_sessions = rng.integers(0, 7, size=n_samples)

    extra_bonus = np.where(extracurricular == "Yes", 2.0, 0.0)
    noise = rng.normal(0.0, 2.2, n_samples)

    raw_score = (
        18.0
        + 2.6 * hours_studied
        + 0.22 * attendance_pct
        + 0.42 * previous_scores
        + 0.8 * sleep_hours
        + 1.1 * tutoring_sessions
        + extra_bonus
        + noise
    )
    performance_index = np.clip(raw_score, 10.0, 100.0).round(2)

    df = pd.DataFrame(
        {
            "hours_studied": hours_studied,
            "attendance_pct": attendance_pct,
            "previous_scores": previous_scores,
            "sleep_hours": sleep_hours,
            "extracurricular": extracurricular,
            "tutoring_sessions": tutoring_sessions,
            "performance_index": performance_index,
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df
