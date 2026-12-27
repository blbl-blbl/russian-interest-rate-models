"""Download dated RUONIA curves and build calendar-day forwards from NFA OIS quotes."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from .cbr import new_session, parse_date

ARCHIVE = "https://roisfix.ru/archive"
MOEX_CURVE = "RUB-FWA-RUONIA"
MATURITIES = {
    "1W": pd.DateOffset(weeks=1), "2W": pd.DateOffset(weeks=2),
    "1M": pd.DateOffset(months=1), "2M": pd.DateOffset(months=2),
    "3M": pd.DateOffset(months=3), "6M": pd.DateOffset(months=6),
    "1Y": pd.DateOffset(years=1), "2Y": pd.DateOffset(years=2),
}


def download_roisfix(session, start, end):
    """Fetch only published fixing dates. Never substitute another date or a zero."""
    response = session.get(ARCHIVE, params={"date_from": start.strftime("%d-%m-%Y"),
                           "date_to": end.strftime("%d-%m-%Y"), "format": "xml"}, timeout=30)
    response.raise_for_status()
    root = ET.fromstring(response.content)
    if root.tag != "archive":
        raise ValueError("Unexpected ROISfix response")
    result = {}
    seen = set()
    for row in root.findall("values"):
        as_of = pd.to_datetime(row.findtext("date"), format="%d-%m-%Y").date()
        if not start <= as_of <= end or as_of in seen:
            raise ValueError(f"Unexpected or duplicate ROISfix date: {as_of}")
        seen.add(as_of)
        quotes = {}
        for value in row.findall("value"):
            tenor = value.get("name")
            if tenor not in MATURITIES:
                continue
            if tenor in quotes:
                raise ValueError(f"Duplicate {tenor} quote on {as_of}")
            quotes[tenor] = (value.text or "").strip().replace(",", ".")
        # NFA includes non-fixing dates (e.g. 2025-05-08) as all-dash rows.
        # Never assign them a rate. A partial placeholder is a data error.
        if quotes and all(q == "--" for q in quotes.values()):
            continue
        if not quotes or "--" in quotes.values():
            raise ValueError(f"Missing ROISfix values for {as_of}")
        result[as_of] = {k: float(v) for k, v in quotes.items()}
    return result


def bootstrap_roisfix(as_of, quotes):
    """Approximate single-curve ACT/365F bootstrap. Each forward covers [start, end)."""
    as_of = pd.Timestamp(as_of)
    previous_date = as_of
    previous_df = 1.0
    records = []
    if set(MATURITIES).difference(quotes, {"2Y"}):
        raise ValueError(f"Incomplete ROISfix curve for {as_of.date()}")
    for tenor, offset in MATURITIES.items():
        if tenor not in quotes:  # Older fixings may end at one year.
            continue
        maturity = as_of + offset
        rate = quotes[tenor] / 100
        if not np.isfinite(rate):
            raise ValueError(f"Invalid {tenor} quote")
        # Single terminal payment up to 1Y; annual fixed payments for the 2Y par swap.
        if tenor == "2Y":
            first_accrual = (previous_date - as_of).days / 365
            last_accrual = (maturity - previous_date).days / 365
            df = (1 - rate * first_accrual * previous_df) / (1 + rate * last_accrual)
        else:
            df = 1 / (1 + rate * (maturity - as_of).days / 365)
        if not np.isfinite(df) or df <= 0:
            raise ValueError(f"Nonpositive discount factor at {tenor}")
        days = (maturity - previous_date).days
        forward = 36500 * np.expm1(np.log(previous_df / df) / days)
        records.append((as_of, tenor, previous_date, maturity, quotes[tenor], df, forward))
        previous_date, previous_df = maturity, df
    return pd.DataFrame(records, columns=["as_of", "tenor", "start", "end", "ois_quote_pct",
                                         "discount_factor", "overnight_forward_pct"])


def daily_forwards(nodes):
    """Expand a single dated ROISfix snapshot, without extrapolating past its last node."""
    start = pd.DatetimeIndex(pd.to_datetime(nodes["start"]))
    end = pd.DatetimeIndex(pd.to_datetime(nodes["end"]))
    as_of = pd.DatetimeIndex(pd.to_datetime(nodes["as_of"])).unique()
    if (len(as_of) != 1 or start[0] != as_of[0] or not end[:-1].equals(start[1:])
            or not (end > start).all()):
        raise ValueError("Expected contiguous forward intervals for one snapshot")
    values = nodes["overnight_forward_pct"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Missing overnight forward rate")
    return pd.Series(np.repeat(values, (end - start).days),
                     index=pd.date_range(start[0], end[-1], inclusive="left"),
                     name="ruonia_forward_pct")


def download_moex(session, as_of, cert):
    """Retrieve the licensed original ISS JSON snapshot. Keep exchange fields intact."""
    url = f"https://iss.moex.com/iss/sdfi/curves/{MOEX_CURVE}.json"
    response = session.get(url, params={"date": as_of.isoformat()},
                           cookies={"MicexPassportCert": cert}, timeout=30, allow_redirects=False)
    response.raise_for_status()
    payload = response.json()
    # An empty table or an ISS error must never be persisted as a valid snapshot.
    populated = [block for block in payload.values() if isinstance(block, dict)
                 and block.get("columns") and block.get("data")]
    dated = False
    for block in populated:
        cols = [c.lower() for c in block["columns"]]
        date_col = next((cols.index(c) for c in ("tradedate", "calculationdate", "calcdate", "date")
                         if c in cols), None)
        if date_col is not None:
            dated |= any(str(row[date_col])[:10] == as_of.isoformat() for row in block["data"])
    if not dated:
        raise ValueError("No dated MOEX curve data. Check date, subscription and response schema.")
    return json.dumps(payload, ensure_ascii=False)


def save_snapshot(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=parse_date, help="First fixing date (default: latest published ROISfix)")
    parser.add_argument("--through", type=parse_date, help="Last date (inclusive, ROISfix only)")
    parser.add_argument("--source", choices=["roisfix", "moex"], default="roisfix")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/ruonia_forwards"))
    args = parser.parse_args(argv)
    if args.date is None and (args.through or args.source == "moex"):
        parser.error("--date is required with --through or --source moex")
    today_moscow = datetime.now(timezone(timedelta(hours=3))).date()
    end = args.through or args.date or today_moscow
    start = args.date or (end - timedelta(days=30))
    if end < start:
        parser.error("--through must be on or after --date")
    with new_session() as session:
        if args.source == "moex":
            cert = os.environ.get("MOEX_PASSPORT_CERT")
            if end != args.date or not cert:
                parser.error("MOEX requires a single date and MOEX_PASSPORT_CERT with an ISS subscription")
            content = download_moex(session, args.date, cert)
            path = args.output_dir / "moex" / f"{args.date}.json"
            save_snapshot(path, content)
            print(path)
            return 0
        cursor = start
        count = 0
        while cursor <= end:
            chunk_end = min(end, cursor + timedelta(days=30))
            history = download_roisfix(session, cursor, chunk_end)
            if args.date is None and history:
                last = max(history)
                history = {last: history[last]}
                print(f"Latest published ROISfix: {last}")
            for as_of, quotes in sorted(history.items()):
                nodes = bootstrap_roisfix(as_of, quotes)
                path = args.output_dir / "roisfix" / f"{as_of}.csv"
                save_snapshot(path, nodes.to_csv(index=False))
                count += 1
            cursor = chunk_end + timedelta(days=1)
    if not count:
        parser.exit(1, f"No ROISfix publications in {start} through {end}\n")
    print(f"Saved {count} dated ROISfix snapshots to {args.output_dir / 'roisfix'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
