#!/usr/bin/env python3
"""Audit generated campaign plans against the request and source data."""

from __future__ import annotations

import csv
import json
import re
import sqlite3
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any


CODE_DIR = Path(__file__).resolve().parent.parent
ROOT = CODE_DIR.parent if (CODE_DIR.parent / "dataset").is_dir() else CODE_DIR
DATA = ROOT / "dataset"
OUTPUT = ROOT / "output.csv"
EVALUATION_DIR = ROOT / "code" / "evaluation" if (ROOT / "code").is_dir() else ROOT / "evaluation"
REPORT = EVALUATION_DIR / "evaluation.md"
EXPECTED_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def table(dataset: Path, database: str, name: str) -> list[dict[str, Any]]:
    """Load a single evaluation source table using only the standard library."""
    with sqlite3.connect(dataset / database) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute(f'SELECT * FROM "{name}"')]


def latest(rows: list[dict[str, Any]], cutoff: str) -> dict[str, Any] | None:
    """Use only the last report published by the decision date."""
    eligible = [row for row in rows if row["reported_on"] <= cutoff]
    return max(eligible, key=lambda row: (row["reported_on"], row.get("report_id", "")), default=None)


class PlanEvaluator:
    """Check output integrity, evidence lineage, metric math, and decision constraints."""

    def __init__(
        self,
        dataset: Path = DATA,
        output_path: Path = OUTPUT,
        trace_path: Path | None = None,
    ):
        self.dataset = dataset
        self.output_path = output_path
        self.trace_path = trace_path or ROOT / "agent-trace" / "scored_cases.jsonl"
        self.requests = {
            row["case_id"]: row
            for row in csv.DictReader((dataset / "marketing_requests.csv").open(encoding="utf-8-sig", newline=""))
        }
        self.scopes = {row["scope_id"]: row for row in table(dataset, "case_scopes.sqlite", "case_scopes")}
        self.ads = {row["ad_id"]: row for row in table(dataset, "ads.sqlite", "ads")}
        self.deliveries = table(dataset, "delivery_report.sqlite", "delivery_report")
        self.outcomes = table(dataset, "outcome_reports.sqlite", "outcome_reports")
        self.secondary = table(dataset, "secondary_reports.sqlite", "secondary_reports")
        self.limits = table(dataset, "ad_limits.sqlite", "ad_limits")
        self.tests = table(dataset, "ab_tests.sqlite", "ab_tests")
        self.outcomes_by_delivery = defaultdict(list)
        self.secondary_by_delivery = defaultdict(list)
        self.deliveries_by_scope_ad = defaultdict(list)
        self.limits_by_scope_ad = defaultdict(list)
        for row in self.outcomes:
            self.outcomes_by_delivery[(row["delivery_id"], row["event"])].append(row)
        for row in self.secondary:
            self.secondary_by_delivery[(row["delivery_id"], row["metric"])].append(row)
        for row in self.deliveries:
            self.deliveries_by_scope_ad[(row["scope_id"], row["ad_id"])].append(row)
        for row in self.limits:
            self.limits_by_scope_ad[(row["scope_id"], row["ad_id"])].append(row)
        self.traces: dict[str, dict[str, Any]] = {}
        if self.trace_path.is_file():
            with self.trace_path.open(encoding="utf-8") as source:
                for line_number, line in enumerate(source, 1):
                    if not line.strip():
                        continue
                    trace = json.loads(line)
                    trace_id = trace.get("case_id")
                    if not trace_id or trace_id in self.traces:
                        raise ValueError(f"Missing or duplicate trace case_id on line {line_number}.")
                    self.traces[trace_id] = trace

    def _visible_delivery_metrics(self, request: dict[str, str], scope_id: str, ad_id: str) -> dict[str, Any]:
        """Independently recompute the primary and secondary candidate metrics."""
        cutoff = request["as_of"]
        rows = [
            row for row in self.deliveries_by_scope_ad[(scope_id, ad_id)]
            if row["delivery_date"] <= cutoff
        ]
        spend = outcomes = numerator = denominator = 0
        primary_pending = secondary_pending = False
        primary_sources, secondary_sources = set(), set()
        for delivery in rows:
            report = latest(self.outcomes_by_delivery[(delivery["delivery_id"], request["success_event"])], cutoff)
            if not report:
                continue
            if report["count"] is None or (report["settles_on"] and report["settles_on"] > cutoff):
                primary_pending = True
            else:
                spend += float(delivery["spend_usd"])
                outcomes += int(report["count"])
                primary_sources.add(report["report_id"])
            secondary = latest(self.secondary_by_delivery[(delivery["delivery_id"], request["secondary_metric"])], cutoff)
            if not secondary:
                secondary_pending = True
            elif secondary["numerator"] is None or (secondary["settles_on"] and secondary["settles_on"] > cutoff):
                secondary_pending = True
            elif secondary["denominator"]:
                numerator += int(secondary["numerator"])
                denominator += int(secondary["denominator"])
                secondary_sources.add(secondary["report_id"])
        if request["objective"] == "cost_per_outcome":
            primary_value = spend / outcomes if outcomes else None
        elif request["objective"] == "net_value":
            unit_value = float(request["outcome_value_usd"]) if request["outcome_value_usd"] else None
            if unit_value is None:
                match = re.search(
                    rf"\$(\d+(?:\.\d+)?)\s*(?:per|for each)\s+(?:qualifying\s+)?(?:unit|order|outcome)[^.]*?\b{re.escape(ad_id)}\b",
                    request["question"],
                    re.I,
                )
                unit_value = float(match.group(1)) if match else None
            incentive = float(request["incentive_cost_usd"]) if request["incentive_cost_usd"] else 0.0
            primary_value = outcomes * (unit_value - incentive) - spend if unit_value is not None else None
        else:
            primary_value = outcomes
        secondary_value = numerator * 100 / denominator if denominator else None
        return {
            "spend": spend,
            "outcomes": outcomes,
            "primary_value": primary_value,
            "primary_pending": primary_pending,
            "secondary_value": secondary_value,
            "secondary_pending": secondary_pending,
            "secondary_numerator": numerator,
            "secondary_denominator": denominator,
            "primary_sources": primary_sources,
            "secondary_sources": secondary_sources,
        }

    def audit_case(self, case_id: str, output: dict[str, str]) -> tuple[str, list[str]]:
        """Evaluate one row and return its verdict and human-readable audit trail."""
        request = self.requests[case_id]
        checks: list[str] = []
        errors: list[str] = []

        # Every JSON cell must satisfy the published array-of-objects contract.
        try:
            parsed = {
                column: json.loads(output[column])
                for column in EXPECTED_HEADER
                if column.endswith("_json")
            }
            for column, value in parsed.items():
                if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
                    errors.append(f"{column} is not an array of objects")
            checks.append("JSON output shape parsed")
        except (json.JSONDecodeError, KeyError) as error:
            return "FAIL", [f"Malformed JSON output: {error}"]

        allocations = parsed["allocations_json"]
        metrics = parsed["decision_metrics_json"]
        creatives = parsed["creative_recommendations_json"]
        comparisons = parsed["comparisons_json"]
        references = parsed["evidence_refs_json"]
        source_ids = {row.get("source_id") for row in references}
        budget = float(request["budget_usd"])
        total = sum(float(item.get("allocation_usd", 0)) for item in allocations)
        remaining = float(output["unallocated_budget_usd"])
        if abs(total + remaining - budget) > 0.011 or total > budget + 0.011 or remaining < -0.001:
            errors.append(f"budget reconciliation failed: ${total:.2f} allocated + ${remaining:.2f} remaining vs ${budget:.2f}")
        else:
            checks.append("budget reconciles to request")

        if case_id not in source_ids or request["campaign_id"] not in source_ids:
            errors.append("request or campaign brief is missing from evidence references")
        else:
            checks.append("request and campaign brief are cited")
        trace = self.traces.get(case_id)
        if not trace:
            errors.append("per-case agent retrieval trace is missing")
        else:
            steps = trace.get("steps", [])
            step_names = [step.get("tool") for step in steps]
            required_steps = [
                "language_detection", "retrieve_brief", "retrieve_performance",
                "inspect_creatives", "reconstruct_comparisons", "cite_evidence", "generate_plan",
            ]
            if step_names != required_steps:
                errors.append("per-case trace is missing or reorders required retrieval/decision steps")
            else:
                traced_sources = set(steps[-2].get("source_ids", []))
                if traced_sources != source_ids:
                    errors.append("trace evidence IDs do not match output evidence references")
                if steps[-1].get("allocations", []) != allocations:
                    errors.append("trace allocations do not match output allocations")
                checks.append("per-case retrieval trace matches evidence and decision")
        for creative in creatives:
            creative_source = creative.get("source_id")
            if creative_source and creative_source not in source_ids:
                errors.append(f"creative recommendation source {creative_source} is not cited")
        metrics_by_pair = {
            (item.get("ad_variant_id"), item.get("scope", {}).get("scope_id")): item
            for item in metrics
        }
        allocated_by_scope = defaultdict(float)
        allocated_by_ad = defaultdict(float)
        for allocation in allocations:
            ad_id = allocation.get("ad_variant_id")
            scope_id = allocation.get("scope", {}).get("scope_id")
            scope = self.scopes.get(scope_id)
            ad = self.ads.get(ad_id)
            amount = float(allocation.get("allocation_usd", 0))
            if not scope or scope["case_id"] != case_id or scope["eligible"] != 1:
                errors.append(f"{ad_id}/{scope_id} is not an eligible scope for this case")
                continue
            if not ad or ad["campaign_id"] != request["campaign_id"] or ad["ad_source"] != "campaign":
                errors.append(f"{ad_id} is not a client-campaign ad")
                continue
            allocated_by_scope[scope_id] += amount
            allocated_by_ad[(scope_id, ad_id)] += amount
            if scope_id not in source_ids:
                errors.append(f"allocated scope {scope_id} is not cited")
            metric = metrics_by_pair.get((ad_id, scope_id))
            if not metric:
                errors.append(f"no decision metrics for funded {ad_id}/{scope_id}")
                continue
            primary = metric.get("primary", {})
            secondary = metric.get("secondary", {})
            if primary.get("status") != "confirmed" or secondary.get("status") != "confirmed":
                errors.append(f"funded {ad_id}/{scope_id} uses unsettled evidence")
            if secondary.get("meets_limit") is not True:
                errors.append(f"funded {ad_id}/{scope_id} does not pass its secondary limit")
            if not any(
                delivery_id in source_ids
                for delivery_id in (
                    row["delivery_id"] for row in self.deliveries_by_scope_ad[(scope_id, ad_id)]
                    if row["delivery_date"] <= request["as_of"]
                )
            ):
                errors.append(f"no cited delivery supports funded {ad_id}/{scope_id}")

            expected = self._visible_delivery_metrics(request, scope_id, ad_id)
            reported = primary.get("value")
            if expected["primary_pending"]:
                errors.append(f"funded {ad_id}/{scope_id} includes a pending primary outcome")
            elif expected["primary_value"] is None:
                errors.append(f"funded {ad_id}/{scope_id} has no computable primary metric")
            elif reported is None or abs(float(reported) - expected["primary_value"]) > 0.02:
                errors.append(f"primary metric mismatch for {ad_id}/{scope_id}")
            if expected["secondary_pending"]:
                errors.append(f"funded {ad_id}/{scope_id} includes a pending secondary report")
            elif expected["secondary_value"] is None or secondary.get("value") is None:
                errors.append(f"funded {ad_id}/{scope_id} has no computable secondary rate")
            elif abs(float(secondary["value"]) - expected["secondary_value"]) > 0.02:
                errors.append(f"secondary rate mismatch for {ad_id}/{scope_id}")
            if not expected["primary_sources"].issubset(source_ids) or not expected["secondary_sources"].issubset(source_ids):
                errors.append(f"source report citations incomplete for funded {ad_id}/{scope_id}")

        # Scope caps are shared across ads; ad-specific caps apply to their own placement.
        for scope_id, spend in allocated_by_scope.items():
            cap = self.scopes[scope_id]["max_spend_usd"]
            if cap is not None and spend > float(cap) + 0.011:
                errors.append(f"scope cap exceeded in {scope_id}")
        for (scope_id, ad_id), spend in allocated_by_ad.items():
            visible_limits = [
                row for row in self.limits_by_scope_ad[(scope_id, ad_id)]
                if row["effective_on"] <= request["as_of"] and row["reported_on"] <= request["as_of"]
            ]
            if visible_limits:
                limit = max(visible_limits, key=lambda row: (row["reported_on"], row["effective_on"]))
                if limit["max_spend_usd"] is not None and spend > float(limit["max_spend_usd"]) + 0.011:
                    errors.append(f"ad-specific spend cap exceeded for {ad_id}/{scope_id}")

        # Re-evaluate the exact secondary comparison operator from reported values.
        for metric in metrics:
            secondary = metric.get("secondary", {})
            value = secondary.get("value")
            if value is None:
                expected_pass = None
            else:
                operator = request.get("secondary_operator")
                limit = float(request["secondary_limit_pct"]) if request.get("secondary_limit_pct") else None
                if limit is None or not operator:
                    expected_pass = None
                    if secondary.get("meets_limit") != expected_pass:
                        errors.append(f"secondary limit logic mismatch for {metric.get('ad_variant_id')}/{metric.get('scope', {}).get('scope_id')}")
                    continue
                expected_pass = {
                    "<=": value <= limit,
                    "<": value < limit,
                    ">=": value >= limit,
                    ">": value > limit,
                    "=": value == limit,
                }.get(operator)
            if secondary.get("meets_limit") != expected_pass:
                errors.append(f"secondary limit logic mismatch for {metric.get('ad_variant_id')}/{metric.get('scope', {}).get('scope_id')}")

        # Future tests may be proposed, but their delivery records cannot be presented as completed.
        for comparison in comparisons:
            if comparison.get("status") == "analyzed":
                comparison_id = comparison.get("comparison_id")
                if not comparison_id or len(comparison.get("arms", [])) < 2:
                    errors.append("completed comparison has no ID or two arms")
                if not comparison.get("finding") or not comparison.get("varied") or not comparison.get("held_fixed"):
                    errors.append(f"completed comparison {comparison_id} lacks a finding or design description")
            elif comparison.get("status") == "proposed":
                if comparison.get("comparison_id") is not None:
                    errors.append("proposed comparison incorrectly has a completed-test ID")
                if (
                    len(comparison.get("arms", [])) < 2
                    or not comparison.get("varied")
                    or not comparison.get("held_fixed")
                    or not comparison.get("decision_rule")
                ):
                    errors.append("proposed test is missing arms, a controlled variable, fixed conditions, or a decision rule")
                if "estimated_cost_usd" in comparison:
                    if comparison["estimated_cost_usd"] != 2 * (
                        comparison.get("per_arm_available_usd", 0)
                    ) + comparison.get("headroom_usd", 0) - comparison.get("shortfall_usd", 0):
                        # The generic cost fields can differ when a one-time fee exists; validate the declared fit separately.
                        if comparison.get("fits_budget") != (
                            comparison["available_for_test_usd"] >= comparison["estimated_cost_usd"]
                        ):
                            errors.append("proposed test cost/feasibility arithmetic is inconsistent")

        if not output["rationale"].strip():
            errors.append("rationale is empty")
        if errors:
            verdict = "FAIL" if any("budget" in item or "eligible" in item or "cap" in item for item in errors) else "REVIEW"
            checks.extend(f"issue: {item}" for item in errors)
        else:
            verdict = "PASS"
            checks.extend([
                f"{len(allocations)} eligible placements checked",
                f"{len(metrics)} ad/scope evidence rows checked",
                f"{len(comparisons)} completed/proposed comparisons checked",
            ])
        return verdict, checks

    def run(self, report_path: Path = REPORT) -> tuple[int, int]:
        """Audit the whole scored run and write one verdict for every request."""
        with self.output_path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            rows = list(reader)
            header_ok = reader.fieldnames == EXPECTED_HEADER
        output_by_id = {row["case_id"]: row for row in rows}
        lines = [
            "# Evaluation",
            "",
            "Deterministic, source-grounded audit of the submitted full-dataset run. Each verdict checks output shape, budget reconciliation, case-scope eligibility, campaign/ad identity, report cutoffs, primary/secondary metric arithmetic, limit enforcement, evidence references, and comparison/test structure.",
            "",
            f"- Scored requests: {len(self.requests)}",
            f"- Output records: {len(rows)}",
            f"- Header matches contract: {'yes' if header_ok else 'no'}",
            f"- Per-case retrieval traces: {len(self.traces)}/{len(self.requests)}",
            "",
            "## Case verdicts",
            "",
        ]
        passed = 0
        for case_id in self.requests:
            output = output_by_id.get(case_id)
            if output is None:
                verdict, details = "FAIL", ["missing output row"]
            elif not header_ok:
                verdict, details = "FAIL", ["CSV header does not match the output contract"]
            else:
                verdict, details = self.audit_case(case_id, output)
            passed += verdict == "PASS"
            lines.append(f"- **{case_id}: {verdict}.** " + "; ".join(details) + ".")
        extra_ids = sorted(set(output_by_id) - set(self.requests))
        if extra_ids:
            lines.extend(["", f"Unexpected output case IDs: {', '.join(extra_ids)}."])
        lines.extend([
            "",
            f"Overall: **{passed}/{len(self.requests)} PASS**; "
            f"{len(self.requests) - passed} cases require review or failed a deterministic check.",
            "",
            "A PASS is a deterministic contract-and-evidence check, not a guarantee of optimal spend or a substitute for human review of creative semantics. Optional configured model support handles translation and multimodal review; without it, arbitrary non-English instructions and unseen visual details remain unverified.",
        ])
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return passed, len(self.requests)


def main() -> None:
    """Run the full audit against output.csv and per-case traces."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA, help="Directory containing challenge inputs.")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Generated plans CSV.")
    parser.add_argument("--trace", type=Path, default=ROOT / "agent-trace" / "scored_cases.jsonl")
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    evaluator = PlanEvaluator(args.dataset, args.output, args.trace)
    passed, total = evaluator.run(args.report)
    print(f"Evaluated {total} cases: {passed} PASS, {total - passed} require review.")


if __name__ == "__main__":
    main()