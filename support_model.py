import csv
from pathlib import Path

DATASET_PATH = Path(__file__).parent / "data" / "support_ticket_training.csv"


def support_dataset_summary():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Support training dataset not found: {DATASET_PATH}")

    counts = {}
    ratings = []
    with DATASET_PATH.open(encoding="utf-8", newline="") as dataset_file:
        for row in csv.DictReader(dataset_file):
            label = row.get("Ticket Type", "").strip()
            if label:
                counts[label] = counts.get(label, 0) + 1
            rating = row.get("Customer Satisfaction Rating", "").strip()
            if rating:
                try:
                    ratings.append(float(rating))
                except ValueError:
                    continue
    return {
        "ticket_count": sum(counts.values()),
        "ticket_types": dict(sorted(counts.items())),
        "rated_tickets": len(ratings),
        "average_satisfaction": round(sum(ratings) / len(ratings), 2) if ratings else None,
    }

