#!/usr/bin/env python3
"""Refresh the offline HTML compaction report from local rollout logs."""

import argparse
import csv
import os
from collections import defaultdict
from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

from measure_codex_compaction import Report, combined, parse_time, read_rollout, resolve_rollout


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "output" / "codex-compaction"
POLICIES = {
    "450k": "450K baseline",
    "300k": "300K fixed",
    "phase": "300K + phase check",
}


def table(headers, rows):
    header = "".join(f'<th scope="col">{escape(str(value))}</th>' for value in headers)
    body = []
    for first, *rest in rows:
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in rest)
        body.append(f'<tr><th scope="row">{escape(str(first))}</th>{cells}</tr>')
    return f'<div class="table-wrap"><table><thead><tr>{header}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def load_trials(path, rollouts, model, parser):
    if not path.exists():
        return {}
    cases = defaultdict(dict)
    used = set()
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = {"case", "policy", "rollout", "passed", "seconds"}
        if not fields.issubset(reader.fieldnames or ()):
            parser.error(f"{path.name} requires {', '.join(sorted(fields))}")
        for row in reader:
            case, policy = row["case"], row["policy"]
            if (not case or not row["rollout"] or policy not in POLICIES or policy in cases[case]
                    or row["passed"] not in ("0", "1")):
                parser.error(f"{path.name} line {reader.line_num} has an invalid or duplicate trial")
            try:
                seconds = int(row["seconds"])
                if seconds < 0:
                    raise ValueError
            except (TypeError, ValueError):
                parser.error(f"{path.name} line {reader.line_num} requires nonnegative whole seconds")
            rollout = resolve_rollout(row["rollout"], rollouts, parser)
            if rollout in used:
                parser.error(f"{path.name} line {reader.line_num} reuses a rollout")
            used.add(rollout)
            report = Report()
            read_rollout(rollout, report, None, None)
            if report.models != {model} or not report.requests or report.gaps or report.unknown_costs:
                parser.error(f"{path.name} line {reader.line_num} needs complete usage for a {model} root thread")
            cases[case][policy] = (row["passed"] == "1", seconds, report)
    return cases


def trials_section(cases):
    matched = [policies for policies in cases.values() if policies.keys() == POLICIES.keys()]
    if not matched:
        return f"<p>No complete matched trials yet. {len(cases):,} cases recorded.</p>"
    rows = []
    for policy, name in POLICIES.items():
        runs = [case[policy] for case in matched]
        usages = [combined(report) for _, _, report in runs]
        rows.append((name, f"{sum(passed for passed, _, _ in runs)}/{len(runs)}",
                     f"{sum(tokens.cached for tokens in usages):,}", f"{sum(tokens.uncached for tokens in usages):,}",
                     f"{sum(tokens.output for tokens in usages):,}", f"{sum(seconds for _, seconds, _ in runs):,}"))
    return (f"<p>{len(matched):,} complete cases across all three policies. "
            f"{len(cases) - len(matched):,} incomplete cases pending.</p>" +
            table(("Policy", "Passed", "Cached input", "Uncached input", "Output", "Seconds"), rows))


def render(model, zone, refreshed, daily, after_change, cutover, gaps, cases):
    daily_rows = []
    if daily:
        oldest = min(daily)
        day = refreshed.date()
        while day >= oldest:
            report = daily.get(day, Report())
            total = combined(report)
            daily_rows.append((day.isoformat(), f"{report.requests:,}", len(report.compactions),
                               f"{total.cached:,}", f"{total.uncached:,}", f"{total.output:,}",
                               f"{report.overhead.input + report.overhead.output:,}"))
            day -= timedelta(days=1)
    daily_table = table(("Day", "Requests", "Compactions", "Cached input", "Uncached input", "Output",
                         "Compaction tokens"), daily_rows) if daily_rows else "<p>No usage records found.</p>"
    events = sorted((event for report in daily.values() for event in report.compactions),
                    key=lambda event: event.time, reverse=True)
    event_rows = []
    for event in events:
        before, after = event.before, event.after
        event_rows.append((event.time.astimezone(zone).strftime("%b %d, %Y %H:%M"),
                           f"{before.input:,} → {after.input:,}" if before and after else "Unavailable",
                           f"{before.uncached:,} → {after.uncached:,}" if before and after else "Unavailable",
                           f"{event.cost.input + event.cost.output:,}" if event.cost else "Unknown"))
    event_table = table(("Time", "Adjacent request input", "Adjacent request uncached input", "Compaction tokens"),
                        event_rows) if event_rows else "<p>No compactions recorded.</p>"
    incomplete = gaps + sum(report.unknown_costs for report in daily.values())
    coverage = (f"<p>{incomplete:,} records had missing usage or discontinuous counters. "
                "Totals include only recorded usage.</p>") if incomplete else ""
    cutover_text = cutover.astimezone(zone).strftime("%b %d, %Y at %H:%M:%S %Z")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Codex compaction report</title>
<style>
  :root {{ color-scheme: light; background: #f2f4f5; color: #19282b; font: 16px/1.55 system-ui, sans-serif; }}
  body {{ margin: 0 auto; padding: clamp(1rem, 4vw, 3rem); max-width: 68rem; }}
  header {{ border-bottom: 2px solid #345f50; padding-bottom: 1rem; }}
  h1 {{ margin: 0; font-size: clamp(1.9rem, 4vw, 3rem); line-height: 1.1; }}
  h2 {{ margin-bottom: .1rem; font-size: 1.35rem; }}
  p {{ margin: .5rem 0 1rem; max-width: 76ch; }}
  a {{ color: #214d3d; }}
  section {{ margin-top: 1.8rem; }}
  .summary {{ background: #e1ebe5; border-left: .3rem solid #345f50; padding: .6rem 1rem; }}
  .summary > :last-child {{ margin-bottom: .5rem; }}
  .table-wrap {{ overflow: auto; border: 1px solid #c9d3d1; border-radius: .4rem; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; font-variant-numeric: tabular-nums; }}
  th, td {{ padding: .48rem .75rem; border-bottom: 1px solid #dbe2e0; text-align: right; white-space: nowrap; }}
  th:first-child {{ text-align: left; }}
  thead {{ background: #e8eeeb; }}
  tbody tr:last-child > * {{ border-bottom: 0; }}
  footer {{ margin-top: 2rem; color: #415352; font-size: .9rem; }}
</style>
</head>
<body>
<header><h1>Codex compaction report</h1><p>{escape(model)} · Updated {refreshed:%b %d, %Y at %H:%M %Z}</p></header>
<section class="summary" aria-labelledby="since-change">
  <h2 id="since-change">Since the 300K setting was added</h2>
  <p><strong>{after_change.requests:,}</strong> regular requests and <strong>{len(after_change.compactions):,}</strong> compactions since {cutover_text}. Dates alone cannot establish which policy a thread used.</p>
</section>
<section>
  <h2>Matched trials</h2>
  {trials_section(cases)}
  <p>Compare 450K, 300K, and 300K with an early phase-boundary check on the same workload. Judge completion before comparing usage. A phase check should compact only if expected savings on remaining requests cover the compaction call and cache rebuild.</p>
</section>
<section>
  <h2>Daily history</h2>
  <p>Days use {escape(zone.key)}. Today is partial. Input and output totals include recorded compaction calls. Days without recorded usage appear as zero.</p>
  {daily_table}
  {coverage}
</section>
<section>
  <h2>Recorded compactions</h2>
  <p>Adjacent requests show how total and uncached input changed across each compaction. They do not estimate the savings from changing policies.</p>
  {event_table}
</section>
<footer><p>Based on locally available root-thread logs. Separate child threads and billing credits are outside these totals.</p></footer>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")))
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--output", type=Path, default=REPORT_DIR / "index.html")
    parser.add_argument("--trials", type=Path, default=REPORT_DIR / "trials.csv",
                        help="Optional matched results CSV with case,policy,rollout,passed,seconds columns")
    parser.add_argument("--cutover", default="2026-12-02T07:54:01.995372Z")
    args = parser.parse_args()
    try:
        cutover = parse_time(args.cutover)
    except ValueError:
        parser.error("--cutover must be an ISO date or date/time")
    zone = ZoneInfo("America/New_York")
    home = args.home.expanduser()
    rollouts = sorted(path for folder in ("sessions", "archived_sessions")
                      for path in (home / folder).rglob("rollout-*.jsonl"))
    if not rollouts:
        parser.error(f"no local rollout logs under {home}")
    daily = defaultdict(Report)
    quality = Report()
    after_change = Report()

    def report_for_time(timestamp):
        return daily[timestamp.astimezone(zone).date()]

    for rollout in rollouts:
        read_rollout(rollout, quality, None, args.model, report_for_time=report_for_time)
        read_rollout(rollout, after_change, cutover, args.model)
    cases = load_trials(args.trials, rollouts, args.model, parser)
    html = render(args.model, zone, datetime.now(zone), daily, after_change, cutover, quality.gaps, cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(html)
            stream.close()
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)
    print(args.output)


if __name__ == "__main__":
    main()
