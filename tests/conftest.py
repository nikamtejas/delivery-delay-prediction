from __future__ import annotations

import csv
import random
from datetime import date, timedelta

import pytest

HEADER = [
    "ID", "Project Code", "PQ #", "PO / SO #", "ASN/DN #", "Country", "Managed By",
    "Fulfill Via", "Vendor INCO Term", "Shipment Mode", "PQ First Sent to Client Date",
    "PO Sent to Vendor Date", "Scheduled Delivery Date", "Delivered to Client Date",
    "Delivery Recorded Date", "Product Group", "Sub Classification", "Vendor",
    "Item Description", "Molecule/Test Type", "Brand", "Dosage", "Dosage Form",
    "Unit of Measure (Per Pack)", "Line Item Quantity", "Line Item Value", "Pack Price",
    "Unit Price", "Manufacturing Site", "First Line Designation", "Weight (Kilograms)",
    "Freight Cost (USD)", "Line Item Insurance (USD)",
]
# vendor -> probability of a late delivery, so there is signal to learn
VENDORS = {"Reliable Ltd": 0.03, "Average GmbH": 0.12, "Slow Pharma": 0.45, "From RDC": 0.2}


def _long(d: date) -> str:
    return f"{d.day}-{d.strftime('%b-%y')}"


def _short(d: date) -> str:
    return f"{d.month}/{d.day}/{d.strftime('%y')}"


def make_rows(n: int = 1400, seed: int = 7) -> list[list[str]]:
    rng = random.Random(seed)
    rows = []
    for i in range(1, n + 1):
        vendor = rng.choice(list(VENDORS))
        mode = rng.choice(["Air", "Truck", "Ocean"])
        sched = date(2009, 1, 1) + timedelta(days=rng.randint(0, 7 * 365 - 1))
        po = sched - timedelta(days=rng.randint(20, 120))
        p_late = VENDORS[vendor] + (0.1 if mode == "Ocean" else 0)
        delivered = sched + timedelta(days=rng.randint(1, 30) if rng.random() < p_late else -rng.randint(0, 5))
        qty = rng.randint(10, 5000)
        rows.append([
            str(i), "100-XX-T01", "FPQ-1", f"SCMS-{i}", f"ASN-{i}", rng.choice(["Nigeria", "Zambia", "Haiti"]),
            "PMO - US", "From RDC" if vendor == "From RDC" else "Direct Drop", "EXW", mode,
            _short(po - timedelta(days=10)), "N/A - From RDC" if vendor == "From RDC" else _short(po),
            _long(sched), _long(delivered), _long(delivered), rng.choice(["ARV", "HRDT"]), "Adult",
            vendor, "Item", "Molecule", "Generic", "", "Tablet", "60", str(qty), f"{qty * 3.5:.2f}",
            "3.50", "0.06", "Site A", "Yes", "Weight Captured Separately", "Freight Included in Commodity Cost", "",
        ])
    return rows


@pytest.fixture(scope="session")
def raw_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "scms.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(HEADER)
        writer.writerows(make_rows())
    return path


@pytest.fixture(scope="session")
def dataset(raw_csv):
    from delay_model.data import load_dataset

    return load_dataset(raw_csv)
