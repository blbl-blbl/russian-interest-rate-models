"""Recover a daily implied RUONIA path from ROISfix and OFZ-PK quotes.

All rates are annual percentages. This is a same-day yield replication, not a
forecast or an official exchange curve. See notebooks/15_implied_ruonia.ipynb.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests
from scipy.optimize import brentq

from .bonds import CouponPeriod, FloaterTerms, calculate_floater_cashflows
from .cbr import new_session, parse_date
from .ruonia_forwards import MATURITIES, bootstrap_roisfix, daily_forwards, download_roisfix, save_snapshot

# Only these issues use the schedule and terms assumed below. Do not infer
# coupon terms from a ticker prefix for other floaters.
ISSUES = {
    "29020": ("SU29020RMFS3", "2027-09-22"),
    "29015": ("SU29015RMFS3", "2028-10-18"),
    "29019": ("SU29019RMFS5", "2029-07-18"),
    "29021": ("SU29021RMFS1", "2030-11-27"),
    "29018": ("SU29018RMFS7", "2031-11-26"),
    "29017": ("SU29017RMFS9", "2032-08-25"),
    "29022": ("SU29022RMFS9", "2033-07-20"),
    "29023": ("SU29023RMFS7", "2034-08-23"),
    "29024": ("SU29024RMFS5", "2035-04-18"),
    "29025": ("SU29025RMFS2", "2037-08-12"),
}
ANCHORS = ("29021", "29017", "29023")
DAY = pd.Timedelta(days=1)
TERMS = FloaterTerms(1000, observation_lag_days=7, day_count_basis="act/act-fixing")
SMART = "https://smart-lab.ru/q/bonds/{}/yield/"


def parse_history(html, start, end):
    """Read only the JSON array payload. Never evaluate script source."""
    marker = re.search(r"\bvar\s+aTradeResultsData\s*=\s*", html)
    if not marker:
        raise ValueError("Smart-Lab: no aTradeResultsData")
    data, _ = json.JSONDecoder().raw_decode(html, marker.end())
    result = {}
    for label, price, ytm, volume in zip(
        data["dates"], data["close"], data["yield"], data["values"], strict=True
    ):
        dt = parse_date(label)
        if start <= dt <= end:
            if dt in result:
                raise ValueError(f"Smart-Lab: duplicate {dt}")
            result[dt] = dict(clean_pct=price, ytm_pct=ytm, turnover=volume)
    return result


def parse_fixings(xml):
    """DateUpdate is a conservative availability date, including revisions."""
    rows = {}
    for row in ET.fromstring(xml).findall(".//{*}ro"):
        day = date.fromisoformat(row.findtext("{*}D0", default="")[:10])
        publication = date.fromisoformat(row.findtext("{*}DateUpdate", default="")[:10])
        if day in rows or publication <= day:
            raise ValueError(f"CBR: invalid fixing or publication date {day}")
        rows[day] = dict(date=day.isoformat(), published=publication.isoformat(),
                         rate_pct=float(row.findtext("{*}ruo", default="")))
    if not rows:
        raise ValueError("CBR: no RUONIA fixings")
    return [rows[d] for d in sorted(rows)]


def download_fixings(session, start, end):
    body = f"""<?xml version="1.0" encoding="utf-8"?>
<soap:Envelope xmlns:soap="http://schemas.xmlsoap.org/soap/envelope/">
    <soap:Body><RuoniaXML xmlns="http://web.cbr.ru/">
    <fromDate>{start}T00:00:00</fromDate><ToDate>{end}T00:00:00</ToDate>
    </RuoniaXML></soap:Body></soap:Envelope>"""
    resp = session.post("https://www.cbr.ru/dailyinfowebserv/dailyinfo.asmx", data=body,
                        headers={"Content-Type": "text/xml; charset=utf-8",
                                 "SOAPAction": '"http://web.cbr.ru/RuoniaXML"'},
                        timeout=(30, 60))
    resp.raise_for_status()
    return parse_fixings(resp.content)


def download(start, end, *, latest=False):
    """Fetch each source once per requested interval, not once per valuation."""
    with new_session() as session:
        swaps = download_roisfix(session, start, end)
        if not swaps:
            raise ValueError(f"No ROISfix for {start} .. {end}")
    if latest:
        start = end = max(swaps)
        swaps = {start: swaps[start]}
    with requests.Session() as session:
        # RuoniaXML is a read-only query, safe to retry on transient failures.
        retries = requests.adapters.Retry(total=2, backoff_factor=1, allowed_methods={"POST"},
                                          status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", requests.adapters.HTTPAdapter(max_retries=retries))
        fixings = download_fixings(session, start-timedelta(days=120), end)

    def history(issue):
        with new_session() as session:
            resp = session.get(SMART.format(ISSUES[issue][0]), timeout=(30, 60))
            resp.raise_for_status()
            return parse_history(resp.text, start, end)

    quotes = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = {i: pool.submit(history, i) for i in ISSUES}
        for issue, task in tasks.items():
            try:
                quotes[issue] = task.result()
            except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
                if issue in ANCHORS:
                    raise ValueError(f"Missing anchor {issue}: {exc}") from exc
                print(f"Skipping check {issue}: {exc}")
    for dt in sorted(swaps):
        yield {
            "date": dt.isoformat(), "settlement": (pd.Timestamp(dt)+pd.offsets.BDay()).date().isoformat(),
            "source": "Smart-Lab", "roisfix": swaps[dt],
            "fixings": [f for f in fixings if f["published"] <= dt.isoformat()],
            "quotes": {i: q[dt] for i, q in quotes.items() if dt in q},
        }


def _positive(values):
    try:
        return all(np.isfinite(float(x)) and float(x) > 0 for x in values)
    except (ValueError, TypeError):
        return False


def _basis(snapshot, trade):
    swaps = snapshot["roisfix"]
    if set(swaps) != set(MATURITIES) or not _positive(swaps.values()):
        raise ValueError("Need positive, complete ROISfix through 2Y")
    short = daily_forwards(bootstrap_roisfix(trade, swaps))
    known = [r for r in snapshot["fixings"] if pd.Timestamp(r["published"]) <= trade]
    rates = pd.Series([float(r["rate_pct"]) for r in known],
                      index=pd.DatetimeIndex([r["date"] for r in known])).sort_index()
    if (rates.empty or rates.index.has_duplicates or not _positive(rates)
            or any(pd.Timestamp(r["date"]) >= pd.Timestamp(r["published"]) for r in known)
            or trade - rates.index[-1] > 7*DAY or rates.index.to_series().diff().gt(7*DAY).any()):
        raise ValueError("Missing, stale or invalid RUONIA fixings")
    past = rates.reindex(pd.date_range(rates.index[0], trade-DAY), method="ffill")
    cut = short.index[-1] + DAY
    ends = [pd.Timestamp(ISSUES[i][1])-TERMS.observation_lag_days*DAY for i in ANCHORS]
    if cut > ends[0]:
        raise ValueError("First anchor no longer extends beyond ROISfix 2Y")
    grid = pd.date_range(past.index[0], max(m for _, m in ISSUES.values()))
    design = pd.DataFrame({"base": pd.concat([past, short]).reindex(grid, fill_value=0.)})
    start = cut
    for issue, end in zip(ANCHORS, ends):
        # The final rate is held constant beyond the longest anchor.
        stop = grid[-1] if issue == ANCHORS[-1] else end
        design[issue] = ((grid >= start) & (grid <= stop)).astype(float)
        start = end + DAY
    return design, cut, ends


def _cashflows(issue, settle, basis):
    end = pd.Timestamp(ISSUES[issue][1])
    periods = []
    while end > settle:
        start = end - 91*DAY
        periods.append(CouponPeriod(start, end, end))
        end = start

    def flows(schedule):
        return calculate_floater_cashflows(TERMS, schedule, basis.index, basis.to_numpy())

    ai = round(flows([CouponPeriod(end, settle, settle)]).coupons_rub[0, 0], 2) if end < settle else 0.
    cf = flows(periods[::-1])
    years = (cf.payment_dates-settle).days.to_numpy()/365
    return ai, years, cf.coupons_rub


def reconstruct(snapshot):
    """Return daily rates, long-end segments and bond diagnostics for one date."""
    trade, settle = pd.Timestamp(snapshot["date"]), pd.Timestamp(snapshot["settlement"])
    if not trade < settle <= trade + 14*DAY:
        raise ValueError("Invalid settlement")
    design, cut, ends = _basis(snapshot, trade)
    instruments, system = {}, {}
    for issue, (_, maturity) in ISSUES.items():
        q = snapshot["quotes"].get(issue) or {}
        fields = [q.get(k) for k in ("clean_pct", "ytm_pct", "turnover")]
        if settle >= pd.Timestamp(maturity) or not _positive(fields):
            if issue in ANCHORS:
                raise ValueError(f"{trade.date()}: missing or invalid anchor {issue}")
            continue
        price, ytm, _ = map(float, fields)
        ai, years, coeff = _cashflows(issue, settle, design)
        dirty = 10*price + ai
        instruments[issue] = price, ai, dirty, ytm, years, coeff
        if issue in ANCHORS:
            discounts = (1 + ytm/100)**(-years)
            pv = discounts @ coeff
            system[issue] = (pv[1:], dirty - 1000*discounts[-1] - pv[0])

    matrix, rhs = zip(*(system[i] for i in ANCHORS))
    if np.linalg.cond(matrix) > 1e6:
        raise ValueError("Ill-conditioned anchor system")
    implied = np.linalg.solve(matrix, rhs)
    if not _positive(implied):
        raise ValueError(f"Invalid implied RUONIA rates: {implied}")
    factors = np.r_[1., implied]
    future = design.loc[trade:]
    daily = pd.DataFrame({"date": future.index, "ruonia_forward_pct": future.to_numpy() @ factors,
                          "source": np.select([future.index < cut, future.index <= ends[-1]],
                                              ["ROISfix", "OFZ-PK"], default="extrapolated")})
    segments = pd.DataFrame({"anchor": ANCHORS, "start": [cut]+[dt+DAY for dt in ends[:-1]],
                             "end_inclusive": ends, "ruonia_forward_pct": implied})
    checks = []
    for issue, (price, ai, dirty, ytm, years, coeff) in instruments.items():
        payments = (coeff @ factors).round(2)
        payments[-1] += 1000
        fitted = brentq(lambda y: payments @ ((1+y/100)**(-years)) - dirty, -30, 100)
        gap = 100*(fitted-ytm)
        if issue in ANCHORS and abs(gap) > 0.5:
            raise ValueError(f"Anchor {issue} failed repricing: {gap:.3f} bp")
        checks.append(dict(issue=issue, role="anchor" if issue in ANCHORS else "check",
                           clean_pct=price, accrued_rub=ai, reported_pct=ytm,
                           replicated_pct=fitted, error_bp=gap))
    return daily, segments, pd.DataFrame(checks)


def export(snapshot, output_dir):
    daily, segments, checks = reconstruct(snapshot)
    folder = Path(output_dir) / parse_date(snapshot["date"]).isoformat()
    payload = json.dumps(snapshot, allow_nan=False, indent=2)+"\n"
    for name, frame in (("daily", daily), ("segments", segments), ("repricing", checks)):
        save_snapshot(folder / f"{name}.csv", frame.to_csv(index=False, float_format="%.10f"))
    save_snapshot(folder / "inputs.json", payload)
    controls = checks[checks.role == "check"].error_bp.abs()
    rates = " / ".join(f"{r:.3f}" for r in segments.ruonia_forward_pct)
    metric = f"{controls.mean():.2f} bp" if len(controls) else "unavailable"
    print(f"{folder}: {rates} %, checks={len(controls)}, MAE={metric}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--date", type=parse_date, help="Trade date, or first date of range")
    mode.add_argument("--latest", action="store_true", help="Most recent prior ROISfix date in 14 days")
    mode.add_argument("--input", type=Path, help="Replay a saved inputs.json without network")
    parser.add_argument("--through", type=parse_date, help="Last date inclusive, ROISfix dates only")
    parser.add_argument("--settlement", type=parse_date, help="Override T+1 for one trade date")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/implied_ruonia"))
    args = parser.parse_args(argv)
    if args.through and (not args.date or args.settlement or args.through < args.date):
        parser.error("--through requires an ordered date range without --settlement")
    today = datetime.now(timezone(timedelta(hours=3))).date()
    if args.date and (args.through or args.date) >= today:
        parser.error("Use completed dates before today (Moscow time)")
    try:
        if args.input:
            snapshots = [json.loads(args.input.read_text(encoding="utf-8"))]
        elif args.latest:
            snapshots = download(today-timedelta(days=14), today-timedelta(days=1), latest=True)
        else:
            snapshots = download(args.date, args.through or args.date)
        for snapshot in snapshots:
            if args.settlement:
                snapshot["settlement"] = args.settlement.isoformat()
            export(snapshot, args.output_dir)
    except (ValueError, KeyError, OSError, ET.ParseError) as exc:
        parser.exit(1, f"implied_ruonia: {exc}\n")


if __name__ == "__main__":
    main()
