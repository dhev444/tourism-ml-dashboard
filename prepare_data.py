import argparse
import csv
import io
import re
import zipfile
from pathlib import Path


FIELDS = (
    "Ticket Type",
    "Ticket Subject",
    "Ticket Description",
    "Customer Satisfaction Rating",
)
EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
URL = re.compile(r"https?://\S+|www\.\S+", re.I)
POSTAL_CODE = re.compile(r"\b\d{5}(?:-\d{4})?\b")
PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d(). -]{7,}\d)(?!\w)")


def sanitize_text(text, customer_name="", customer_email=""):
    for private_value in (customer_name.strip(), customer_email.strip()):
        if private_value:
            text = re.sub(re.escape(private_value), "[redacted]", text, flags=re.I)
    text = EMAIL.sub("[redacted-email]", text)
    text = URL.sub("[redacted-url]", text)
    text = POSTAL_CODE.sub("[redacted-postal]", text)
    return PHONE.sub("[redacted-number]", text)


def clean_archive(archive_path, output_path):
    archive_path = Path(archive_path)
    output_path = Path(output_path)
    with zipfile.ZipFile(archive_path) as archive:
        candidates = [
            name for name in archive.namelist()
            if Path(name).name.lower() == "customer_support_tickets.csv"
        ]
        if len(candidates) != 1:
            raise ValueError(
                "Expected exactly one customer_support_tickets.csv in the ZIP archive."
            )
        with archive.open(candidates[0]) as source:
            reader = csv.DictReader(
                io.TextIOWrapper(source, encoding="utf-8-sig", newline="")
            )
            missing = set(FIELDS) - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=FIELDS)
                writer.writeheader()
                for row in reader:
                    description = sanitize_text(
                        row.get("Ticket Description", ""),
                        row.get("Customer Name") or "",
                        row.get("Customer Email") or "",
                    )
                    writer.writerow(
                        {
                            "Ticket Type": row.get("Ticket Type", "").strip(),
                            "Ticket Subject": row.get("Ticket Subject", "").strip(),
                            "Ticket Description": description,
                            "Customer Satisfaction Rating": row.get(
                                "Customer Satisfaction Rating", ""
                            ).strip(),
                        }
                    )
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract and sanitize the customer support dataset from a ZIP."
    )
    parser.add_argument("archive", help="Path to the source ZIP archive")
    parser.add_argument(
        "--output",
        default="data/support_ticket_training.csv",
        help="Clean CSV output path (default: data/support_ticket_training.csv)",
    )
    args = parser.parse_args()
    result = clean_archive(args.archive, args.output)
    print(f"Sanitized dataset written to {result}")

