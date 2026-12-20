"""Pass only scheduled sample identifiers and grouping fields to the predictor."""
import csv
import sys

FIELDS = ("sample_id", "population", "arm", "time_hours", "role", "patient")


def redact(source, destination):
    reader = csv.DictReader(source, delimiter="\t")
    writer = csv.DictWriter(destination, fieldnames=FIELDS, delimiter="\t",
                            extrasaction="ignore")
    writer.writeheader()
    for row in reader:
        if not all(row.get(key) for key in FIELDS[:-1]):
            raise ValueError("Missing required design field")
        writer.writerow(row)


if __name__ == "__main__":
    with open(sys.argv[1], newline="") as source:
        redact(source, sys.stdout)
