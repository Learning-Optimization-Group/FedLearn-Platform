#!/usr/bin/env python3
"""Measure recorded Codex token use and compaction costs from local JSONL logs."""

import argparse
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class Tokens:
    input: int = 0
    cached: int = 0
    output: int = 0

    @property
    def uncached(self):
        return self.input - self.cached

    def add(self, other):
        self.input += other.input
        self.cached += other.cached
        self.output += other.output

    @classmethod
    def from_log(cls, record):
        values = [record.get(key) for key in ("input_tokens", "cached_input_tokens", "output_tokens")]
        if all(type(value) is int and value >= 0 for value in values) and values[1] <= values[0]:
            return cls(*values)
        return None


@dataclass
class Compaction:
    time: datetime
    thread: str
    model: str | None
    cost: Tokens | None
    before: Tokens | None
    after: Tokens | None = None


@dataclass
class Report:
    requests: int = 0
    regular: Tokens = field(default_factory=Tokens)
    overhead: Tokens = field(default_factory=Tokens)
    models: set[str] = field(default_factory=set)
    compactions: list[Compaction] = field(default_factory=list)
    unknown_costs: int = 0
    gaps: int = 0


def parse_time(value):
    time = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if time.tzinfo is None:
        return time.replace(tzinfo=timezone.utc)
    return time.astimezone(timezone.utc)


def read_rollout(path, report, since, model_filter, include_child=False, *, report_for_time=None):
    model = None
    thread = path.stem
    previous_total = None
    previous_usage = None
    pending = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    report.gaps += 1
                continue  # An active rollout can end in a partially written line.
            kind = row.get("type")
            payload = row.get("payload", {})
            if kind == "session_meta":
                if not include_child and (payload.get("parent_thread_id") or
                                          payload.get("thread_source") == "guardian_review"):
                    return
                thread = payload.get("id", thread)
                continue
            if kind == "turn_context":
                if model != payload.get("model"):
                    model = payload.get("model")
                    previous_usage = None
                    pending = None
                continue
            if kind == "compacted":
                time = parse_time(row["timestamp"])
                if (since is None or time >= since) and (model_filter is None or model == model_filter):
                    target = report_for_time(time) if report_for_time else report
                    record = payload.get("latest_token_usage_record") or {}
                    cost = Tokens.from_log(record.get("usage") or {})
                    pending = Compaction(time, thread, model, cost, previous_usage)
                    target.compactions.append(pending)
                    if cost is None:
                        target.unknown_costs += 1
                    else:
                        target.overhead.add(cost)
                else:
                    pending = None
                previous_usage = None
                continue
            if kind != "event_msg" or payload.get("type") != "token_count" or not payload.get("info"):
                continue

            info = payload["info"]
            total = Tokens.from_log(info.get("total_token_usage") or {})
            usage = Tokens.from_log(info.get("last_token_usage") or {})
            time = parse_time(row["timestamp"])
            selected = (since is None or time >= since) and (model_filter is None or model == model_filter)
            if total is None or usage is None:
                if selected:
                    report.gaps += 1
                continue
            if total == previous_total:
                continue  # Rate-limit updates and compaction resets can repeat the same counters.
            # A fork can start with inherited totals. Only count its first recorded request.
            if selected and previous_total is not None and total.input != previous_total.input + usage.input:
                report.gaps += 1
            previous_total = total
            if not (usage.input or usage.output):
                continue
            previous_usage = usage
            if pending is not None:
                pending.after = usage
                pending = None
            if selected:
                target = report_for_time(time) if report_for_time else report
                target.requests += 1
                target.regular.add(usage)
                target.models.add(model or "unknown")


def format_tokens(tokens):
    return (f"{tokens.input:>13,} {tokens.cached:>13,} {tokens.uncached:>13,} "
            f"{tokens.output:>13,} {tokens.input + tokens.output:>13,}")


def combined(report):
    total = Tokens()
    total.add(report.regular)
    total.add(report.overhead)
    return total


def show(label, report):
    print(f"\n{label} | {report.requests:,} regular requests | {len(report.compactions):,} compactions")
    print(f"{'':<17} {'Input':>13} {'Cached input':>13} {'Uncached input':>13} {'Output':>13} {'Total':>13}")
    print(f"{'Regular':<17} {format_tokens(report.regular)}")
    print(f"{'Compaction':<17} {format_tokens(report.overhead)}")
    print(f"{'Recorded total':<17} {format_tokens(combined(report))}")
    if report.unknown_costs or report.gaps:
        print(f"Incomplete usage data | {report.unknown_costs} unknown compaction costs, {report.gaps} log gaps")
    for event in sorted(report.compactions, key=lambda event: event.time):
        print(f"  {event.time:%Y-%m-%d %H:%M UTC} {event.thread} ({event.model or 'unknown'})")
        if event.before is not None and event.after is not None:
            print(f"    Adjacent requests | input {event.before.input:,} → {event.after.input:,}, "
                  f"uncached {event.before.uncached:,} → {event.after.uncached:,}")
        else:
            print("    A request before or after compaction is missing.")
        if event.cost is not None:
            print(f"    Compaction request | input {event.cost.input:,}, uncached {event.cost.uncached:,}, "
                  f"output {event.cost.output:,}")


def resolve_rollout(value, paths, parser):
    path = Path(value).expanduser()
    if path.is_file():
        return path.resolve()
    matches = [path for path in paths if path.stem.endswith(f"-{value}")]
    if len(matches) != 1:
        parser.error(f"expected a rollout path or unique full thread ID, got {value!r}")
    return matches[0].resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")),
                        help="Codex home directory (default: $CODEX_HOME or ~/.codex)")
    parser.add_argument("--since", help="Include events on or after this ISO date/time (UTC if no offset)")
    parser.add_argument("--model", help="Include only requests for this model")
    parser.add_argument("--compare", nargs=2, metavar=("BASELINE", "CANDIDATE"),
                        help="Two comparable root-thread IDs or JSONL paths, one per compaction setting")
    args = parser.parse_args()
    try:
        since = parse_time(args.since) if args.since else None
    except ValueError:
        parser.error("--since must be an ISO date or date/time")

    home = args.home.expanduser()
    paths = sorted(path for folder in ("sessions", "archived_sessions")
                   for path in (home / folder).rglob("rollout-*.jsonl"))
    if not args.compare:
        if not paths:
            parser.error(f"no local rollout logs under {home}")
        report = Report()
        for path in paths:
            read_rollout(path, report, since, args.model)
        show("Root threads", report)
        print("Adjacent requests show observed context changes. Use --compare for net token use.")
        return

    baseline_path, candidate_path = [resolve_rollout(value, paths, parser) for value in args.compare]
    if baseline_path == candidate_path:
        parser.error("choose two distinct rollouts")
    baseline, candidate = Report(), Report()
    for label, path, report in (("Baseline", baseline_path, baseline), ("Candidate", candidate_path, candidate)):
        read_rollout(path, report, since, args.model, include_child=True)
        show(label, report)

    if not baseline.requests or not candidate.requests:
        print("\nNet comparison needs regular requests in both logs.")
    elif baseline.gaps or candidate.gaps or baseline.unknown_costs or candidate.unknown_costs:
        print("\nNet comparison unavailable with incomplete usage data.")
    elif len(baseline.models) != 1 or baseline.models != candidate.models or "unknown" in baseline.models:
        print("\nNet comparison needs the same single model in both logs.")
    else:
        base, trial = combined(baseline), combined(candidate)
        saved = base.input + base.output - trial.input - trial.output
        print(f"\nTokens saved (baseline minus candidate, including compaction) | {saved:+,}")
        print(f"  Cached input {base.cached - trial.cached:+,}, uncached input {base.uncached - trial.uncached:+,}, "
              f"output {base.output - trial.output:+,}")
        print("  A negative value means the candidate used more. Use comparable workloads and settings.")
    print("Only the selected rollouts are counted. The totals exclude separate child threads and do not measure credits.")


if __name__ == "__main__":
    main()
