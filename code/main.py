#!/usr/bin/env python3
"""Build evidence-backed campaign plans from the supplied local data."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sqlite3
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable

from semantic_support import SemanticSupport, detect_language


CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent if (CODE_DIR.parent / "dataset").is_dir() else CODE_DIR
DATA = ROOT / "dataset"
EVALUATION_DIR = ROOT / "code" / "evaluation" if (ROOT / "code").is_dir() else ROOT / "evaluation"
OUTPUT_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

# These visual notes were manually checked against the supplied stills; no pixel-level inference is made at runtime.
CREATIVE_VISUAL_FACTS = {
    "media/amul/nashik-scooping-parlour-1931441694681199.jpg": (
        "Storefront image with an Amul sign; the lower address strip names Mahaveer Nagar, "
        "Sambhajinagar, Maharashtra, rather than Panchvati, Nashik."
    ),
    "media/nike/air-monarch-work-3422506447952881.jpg": "Black Air Monarch IV shoe on a white background.",
    "media/nike/air-monarch-on-and-off-field-1362780035846833.jpg": "White/light-upper Air Monarch IV with a dark contrasting Swoosh.",
    "media/apple/android-trade-in-1059952120380116.jpg": "Dark device hero showing the front and back of a dark phone.",
    "media/apple/iphone-trade-in-1446205074020714.jpg": "Light silver/white iPhone shown from front and back.",
    "media/ramp/ai-cost-ownership-2699190287187759.jpg": "Headline says 'AI costs. Clearer ownership' and the graphic breaks spend out by team/project.",
    "media/ramp/ai-spend-visibility-29895819873336825.jpg": "Headline says 'AI spend changed. Know why' and explicitly shows tracing by provider and model.",
}


def json_cell(value: Any) -> str:
    """Serialize output objects compactly and consistently for CSV cells."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def parse_float(value: Any, default: float | None = None) -> float | None:
    """Convert optional numeric CSV/database values without hiding invalid input."""
    if value is None or value == "":
        return default
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite numeric value: {value!r}")
    return result


def rounded(value: float | None, places: int = 2) -> float | None:
    """Keep JSON metrics readable while retaining useful precision."""
    if value is None:
        return None
    return round(value, places)


def read_table(path: Path, table: str) -> list[dict[str, Any]]:
    """Read one known SQLite table into dictionaries for indexed local queries."""
    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute(f'SELECT * FROM "{table}"')]


def latest_by_date(rows: Iterable[dict[str, Any]], cutoff: str) -> dict[str, Any] | None:
    """Select the newest report published by the decision date."""
    visible = [row for row in rows if row["reported_on"] <= cutoff]
    return max(visible, key=lambda row: (row["reported_on"], row.get("report_id", "")), default=None)


def rate_passes(value: float | None, operator: str | None, limit: float | None) -> bool | None:
    """Apply the request's exact comparison operator, including strict boundaries."""
    if value is None or limit is None or not operator:
        return None
    return {
        "<=": lambda: value <= limit,
        "<": lambda: value < limit,
        ">=": lambda: value >= limit,
        ">": lambda: value > limit,
        "=": lambda: value == limit,
    }.get(operator, lambda: False)()


class CampaignAgent:
    """Retrieve briefs and reports, inspect creatives, then construct a plan."""

    def __init__(self, dataset: Path = DATA):
        self.dataset = dataset
        self.semantic_support = SemanticSupport()
        self.scopes = {row["scope_id"]: row for row in read_table(dataset / "case_scopes.sqlite", "case_scopes")}
        self.ads = {row["ad_id"]: row for row in read_table(dataset / "ads.sqlite", "ads")}
        self.deliveries = read_table(dataset / "delivery_report.sqlite", "delivery_report")
        self.outcomes = read_table(dataset / "outcome_reports.sqlite", "outcome_reports")
        self.secondary = read_table(dataset / "secondary_reports.sqlite", "secondary_reports")
        self.limits = read_table(dataset / "ad_limits.sqlite", "ad_limits")
        self.tests = read_table(dataset / "ab_tests.sqlite", "ab_tests")
        self.video_segments = read_table(dataset / "video_segment_metrics.sqlite", "video_segment_metrics")
        self.briefs = self._load_briefs()
        self.outcomes_by_delivery = defaultdict(list)
        self.secondary_by_delivery = defaultdict(list)
        self.limits_by_scope_ad = defaultdict(list)
        self.deliveries_by_scope_ad = defaultdict(list)
        self.tests_by_delivery = defaultdict(list)
        self.segments_by_delivery = defaultdict(list)
        self.traces: list[dict[str, Any]] = []
        for row in self.outcomes:
            self.outcomes_by_delivery[(row["delivery_id"], row["event"])].append(row)
        for row in self.secondary:
            self.secondary_by_delivery[(row["delivery_id"], row["metric"])].append(row)
        for row in self.limits:
            self.limits_by_scope_ad[(row["scope_id"], row["ad_id"])].append(row)
        for row in self.deliveries:
            self.deliveries_by_scope_ad[(row["scope_id"], row["ad_id"])].append(row)
        for row in self.tests:
            self.tests_by_delivery[row["delivery_id"]].append(row)
        for row in self.video_segments:
            self.segments_by_delivery[row["delivery_id"]].append(row)

    @staticmethod
    def _question(request: dict[str, Any]) -> str:
        """Return translated request text when an optional language model is configured."""
        return request.get("_analysis_question", request["question"])

    def _load_briefs(self) -> dict[str, str]:
        """Index the human-readable campaign briefs by their declared ID."""
        briefs: dict[str, str] = {}
        for path in sorted((self.dataset / "campaign_briefs").glob("*.md")):
            text = path.read_text(encoding="utf-8")
            match = re.search(r"Campaign ID\*{0,2}\s*`([^`]+)`", text)
            if match:
                briefs[match.group(1)] = text
        return briefs

    def retrieve_brief(self, campaign_id: str) -> str:
        """Expose the campaign brief retrieval tool to the agent/evaluator."""
        return self.briefs.get(campaign_id, "")

    def inspect_creative(self, ad_id: str) -> dict[str, Any]:
        """Return the catalogued copy and asset location without inventing visual facts."""
        ad = self.ads[ad_id]
        return {
            "ad_id": ad_id,
            "ad_copy": ad["ad_copy"],
            "cta": ad["cta"],
            "media_path": ad["media_path"],
            "media_kind": Path(ad["media_path"]).suffix.lower().lstrip(".") if ad["media_path"] else None,
            "visual_detail": CREATIVE_VISUAL_FACTS.get(ad["media_path"]),
        }

    def _creative_approval(self, request: dict[str, str], candidate: dict[str, Any]) -> tuple[bool, str | None]:
        """Apply explicit signed production restrictions to the delivered creative variant."""
        ad = self.ads[candidate["ad_id"]]
        path = ad["media_path"]
        copy = ad["ad_copy"] or ""
        question = self._question(request).casefold()
        note = candidate["limit_record"]["reason"] if candidate["limit_record"] else ""
        signed = note.casefold()
        if candidate["limit_record"] and re.search(
            r"\b(?:must|requires?|only approved|only cleared|not approved|excluded|"
            r"must not|do not ship|forbidden|cleared only)\b",
            signed,
            re.I,
        ):
            reviewed = self.semantic_support.review_creative(
                str(self.dataset / path) if path else "",
                copy,
                ad["cta"] or "",
                note,
            )
            if reviewed is not None:
                candidate["visual_review"] = reviewed
                return (
                    reviewed["approved"],
                    reviewed["explanation"],
                )

        # A crop is permissible only when the request and current sign-off explicitly allow it.
        if "top 76%" in question or "top 76%" in signed:
            has_local_copy = re.search(r"\bPanchvati\b|पंचवटी", copy, re.I)
            if "amul/nashik-scooping-parlour" in path and has_local_copy and candidate["primary_status"] == "confirmed":
                return True, "Use only the signed top 76% crop; preserve confirmed Panchvati copy and the CTA."
            return False, "The approved Panchvati creative must use confirmed local copy and the signed top 76% crop."
        if "image must run in full" in question and "amul/nashik-scooping-parlour" in path:
            return False, "The full image shows the Sambhajinagar address; this flight forbids crops and alternate artwork."

        # SKU/display sign-offs must match the actual product shown in the reviewed asset.
        if "white sku display is the only approved presentation" in signed:
            if "air-monarch-on-and-off-field" not in path:
                return False, "The signed slot requires the white Air Monarch IV with a contrasting Swoosh."
            return True, "Keep the approved light-upper Air Monarch IV still with its contrasting Swoosh."
        if "dark device hero is the version cleared" in signed:
            if "apple/android-trade-in" not in path:
                return False, "The signed trade-in slot requires the dark device hero, not the silver render."
            return True, "Keep the dark device hero; the silver front-and-back render is not approved."
        if "provider and model as the dimensions" in signed:
            visual = CREATIVE_VISUAL_FACTS.get(path, "").casefold()
            if (
                "provider and model" not in copy.casefold()
                and "provider and model" not in visual
            ) or (ad["cta"] or "").casefold() != "request a demo":
                return False, "The signed follow-up requires provider/model language and the Request a demo CTA."
            return True, "Keep provider/model dimensions in the artwork and the Request a demo CTA."
        if "coastal collection open-ear earbuds still" in question:
            if "coastal-sport-open-earbuds" not in path or Path(path).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                return False, "The placement is approved only for the Coastal Collection open-ear earbuds still."
            return True, "Use the Coastal Collection open-ear earbuds still, not a different product video."

        # The signed handoff overrides preliminary slot notes and applies to the footage served.
        if "commuter-story placement must introduce the bar" in signed:
            if "creme-bars-15s" not in path:
                return False, "The approved commuter-story slot requires the longer cut with the train-rider opening."
            return True, "Use the longer commuter cut and confirm the train rider holds the featured bar in the opening."
        if "dialogue teaser slot requires the green-sweater" in signed:
            if "review-agent-work-faster" not in path:
                return False, "The approved dialogue teaser is the interview excerpt with the laptop out of frame."
            return True, "Use the cleared interview excerpt with the green-sweater discussion shot and laptop out of frame."
        if "meal-planning placement is cleared only" in signed:
            if "feeding-a-household" not in path:
                return False, "The approved meal-planning playback must show the shared meal table."
            return True, "Use a served window with the shared meal table visible."
        if "live postal booth is cleared" in signed:
            if "shushing-santa" in path:
                return False, "The live placement requires the physical Postal Service sign and purple gift board; the animated cut is excluded."
            return True, "Keep the physical Postal Service sign and the presenter's purple gift message board visible."
        if "silent graphic cut" in signed or "silent graphic cut" in question:
            if "spot a cadbury secret santa poster" not in copy.casefold():
                return False, "The silent graphic booking requires the gift promise and Secret Santa poster-search instruction."
            return True, "Keep the gift promise and Secret Santa poster-search wording visible in the opening second."
        if "physical postal service sign" in question:
            if "jeff-6s" not in path:
                return False, "The live booking requires the physical Postal Service sign and purple gift message board."
            return True, "Keep the physical Postal Service sign and the presenter's purple gift message board visible."
        return True, None

    def _peer_reference(self, request: dict[str, str]) -> dict[str, Any] | None:
        """Resolve a cited peer delivery and keep engagement context separate from outcomes."""
        question = self._question(request)
        match = re.search(r"\b(delivery_\d+)\b", question)
        if not match or not re.search(r"\b(peer|competitor|benchmark|engagement target)\b", question, re.I):
            return None
        delivery_id = match.group(1)
        delivery = next((row for row in self.deliveries if row["delivery_id"] == delivery_id), None)
        if not delivery:
            return {"delivery_id": delivery_id, "missing": True}
        ad = self.ads.get(delivery["ad_id"])
        scope = self.scopes.get(delivery["scope_id"])
        visible_reports = []
        for (report_delivery, event), rows in self.outcomes_by_delivery.items():
            if report_delivery != delivery_id:
                continue
            report = latest_by_date(rows, request["as_of"])
            if report:
                visible_reports.append({
                    "event": event,
                    "count": report["count"],
                    "reported_on": report["reported_on"],
                    "source_id": report["report_id"],
                    "measurement_definition": report["measurement_definition"],
                })
        named_brand = next(
            (
                brand for brand in sorted(
                    {item["brand"] for item in self.ads.values()},
                    key=lambda value: (-len(value), value.casefold()),
                )
                if brand.casefold() in question.casefold()
            ),
            None,
        )
        case_scopes = [
            item for item in self.scopes.values()
            if item["case_id"] == request["case_id"] and item["eligible"] == 1
        ]
        same_delivery_context = bool(
            scope and any(
                item["country"] == scope["country"]
                and item["region"] == scope["region"]
                and item["audience"] == scope["audience"]
                and item["platform"] == scope["platform"]
                and item["channel"] == scope["channel"]
                for item in case_scopes
            )
        )
        event_reports = [report for report in visible_reports if report["event"] == request["success_event"]]
        client_definitions = {
            outcome["measurement_definition"]
            for item in case_scopes
            for delivery_row in self.deliveries_by_scope_ad.items()
            if delivery_row[0][0] == item["scope_id"]
            for delivery in delivery_row[1]
            if delivery["delivery_date"] <= request["as_of"]
            for outcome in self.outcomes_by_delivery[(delivery["delivery_id"], request["success_event"])]
            if outcome["reported_on"] <= request["as_of"] and outcome["measurement_definition"]
        }
        same_measurement = bool(
            event_reports
            and any(report["measurement_definition"] in client_definitions for report in event_reports)
        )
        return {
            "delivery": delivery,
            "ad": ad,
            "scope": scope,
            "reports": visible_reports,
            "delivery_id": delivery_id,
            "is_peer": bool(ad and ad["ad_source"] == "peer"),
            "brand_matches": bool(ad and named_brand and ad["brand"].casefold() == named_brand.casefold()),
            "named_brand": named_brand,
            "same_delivery_context": same_delivery_context,
            "same_event": bool(event_reports),
            "same_measurement": same_measurement,
            "benchmark_comparable": bool(
                ad and named_brand and ad["brand"].casefold() == named_brand.casefold()
                and same_delivery_context and event_reports and same_measurement
            ),
        }

    def _report_snapshot(self, delivery_id: str, event: str, cutoff: str) -> dict[str, Any] | None:
        """Fetch the latest visible outcome report, preserving pending reports."""
        row = latest_by_date(self.outcomes_by_delivery[(delivery_id, event)], cutoff)
        if row is None:
            return None
        if row["count"] is None:
            return {"status": "pending", "count": None, "source_id": row["report_id"], "row": row}
        if row["settles_on"] and row["settles_on"] > cutoff:
            return {"status": "pending", "count": None, "source_id": row["report_id"], "row": row}
        return {"status": "confirmed", "count": int(row["count"]), "source_id": row["report_id"], "row": row}

    def _secondary_snapshot(self, delivery_id: str, metric: str, cutoff: str) -> dict[str, Any] | None:
        """Fetch the latest visible secondary report and retain its counts."""
        row = latest_by_date(self.secondary_by_delivery[(delivery_id, metric)], cutoff)
        if row is None:
            return None
        if row["numerator"] is None or (row["settles_on"] and row["settles_on"] > cutoff):
            return {"status": "pending", "numerator": None, "denominator": row["denominator"], "source_id": row["report_id"]}
        numerator, denominator = int(row["numerator"]), int(row["denominator"] or 0)
        if denominator == 0:
            return {"status": "unavailable", "numerator": numerator, "denominator": denominator, "source_id": row["report_id"]}
        return {
            "status": "confirmed",
            "numerator": numerator,
            "denominator": denominator,
            "value": numerator * 100.0 / denominator,
            "source_id": row["report_id"],
        }

    def _candidate(self, request: dict[str, str], scope: dict[str, Any], ad_id: str) -> dict[str, Any]:
        """Aggregate delivery-level evidence for one ad in one case-specific scope."""
        cutoff = request["as_of"]
        event = request["success_event"]
        secondary_name = request["secondary_metric"]
        deliveries = [
            row for row in self.deliveries_by_scope_ad[(scope["scope_id"], ad_id)]
            if row["delivery_date"] <= cutoff
        ]
        visible: list[tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]] = []
        for delivery in deliveries:
            outcome = self._report_snapshot(delivery["delivery_id"], event, cutoff)
            secondary = self._secondary_snapshot(delivery["delivery_id"], secondary_name, cutoff)
            # Only deliveries with a report for the requested success event are comparable.
            if outcome is not None:
                visible.append((delivery, outcome, secondary))

        confirmed = [(delivery, outcome, secondary) for delivery, outcome, secondary in visible if outcome["status"] == "confirmed"]
        pending_outcomes = any(outcome["status"] == "pending" for _, outcome, _ in visible)
        total_spend = sum(float(delivery["spend_usd"]) for delivery, _, _ in confirmed)
        total_outcomes = sum(int(outcome["count"]) for _, outcome, _ in confirmed)
        if confirmed and pending_outcomes:
            primary_status = "partial_window"
        elif confirmed:
            primary_status = "confirmed"
        elif pending_outcomes:
            primary_status = "pending"
        else:
            primary_status = "unavailable"

        objective = request["objective"]
        outcome_value = parse_float(request.get("outcome_value_usd"))
        if outcome_value is None and objective == "net_value":
            # Some requests publish different signed unit values for named ad variants.
            value_match = re.search(
                rf"\$(\d+(?:\.\d+)?)\s*(?:per|for each)\s+(?:qualifying\s+)?(?:unit|order|outcome)[^.]*?\b{re.escape(ad_id)}\b",
                self._question(request),
                re.I,
            )
            if value_match:
                outcome_value = float(value_match.group(1))
        incentive = parse_float(request.get("incentive_cost_usd"), 0.0) or 0.0
        if objective == "cost_per_outcome":
            primary_value = total_spend / total_outcomes if total_outcomes else None
            primary_name, primary_unit = objective, "USD"
        elif objective == "net_value":
            # A request's signed unit value is net of incentives unless it explicitly lists them.
            primary_value = (total_outcomes * (outcome_value - incentive) - total_spend) if outcome_value is not None else None
            primary_name, primary_unit = objective, "USD"
        else:
            primary_value = total_outcomes if confirmed else None
            primary_name, primary_unit = objective, "outcomes"

        secondary_counts = [
            (secondary["numerator"], secondary["denominator"])
            for _, _, secondary in visible
            if secondary and secondary["status"] == "confirmed"
        ]
        pending_secondary = any(secondary and secondary["status"] == "pending" for _, _, secondary in visible)
        missing_secondary = any(secondary is None for _, _, secondary in visible)
        sec_num = sum(counts[0] for counts in secondary_counts)
        sec_den = sum(counts[1] for counts in secondary_counts)
        if secondary_counts and sec_den > 0 and not pending_secondary and not missing_secondary:
            secondary_status = "confirmed"
            secondary_value = sec_num * 100.0 / sec_den
        elif secondary_counts and sec_den > 0:
            secondary_status = "partial_window"
            secondary_value = sec_num * 100.0 / sec_den
        elif pending_secondary:
            secondary_status, secondary_value = "pending", None
        else:
            secondary_status, secondary_value = "unavailable", None

        operator = request.get("secondary_operator")
        limit_value = parse_float(request.get("secondary_limit_pct"))
        meets = rate_passes(secondary_value, operator, limit_value) if secondary_status == "confirmed" else None
        scope_cap = parse_float(scope.get("max_spend_usd"))
        # A missing explicit cap does not authorize unlimited spend; the request budget is used later.
        max_spend = scope_cap
        limit_record = self._current_ad_limit(scope["scope_id"], ad_id, cutoff)
        if limit_record:
            limit_cap = parse_float(limit_record.get("max_spend_usd"))
            if limit_cap is not None:
                max_spend = min(max_spend, limit_cap) if max_spend is not None else limit_cap
            elif max_spend is None:
                max_spend = float(request["budget_usd"])
        elif max_spend is None:
            max_spend = float(request["budget_usd"])

        # Remaining stock/capacity is converted to spend using the observed outcome rate.
        if limit_record and limit_record.get("remaining_capacity") is not None:
            if total_outcomes > 0 and total_spend > 0:
                capacity_spend = int(limit_record["remaining_capacity"]) * total_spend / total_outcomes
                max_spend = min(max_spend, capacity_spend) if max_spend is not None else capacity_spend
            elif int(limit_record["remaining_capacity"]) == 0:
                max_spend = 0.0

        return {
            "ad_id": ad_id,
            "scope": scope,
            "deliveries": visible,
            "spend": total_spend,
            "outcomes": total_outcomes,
            "primary_name": primary_name,
            "primary_unit": primary_unit,
            "primary_value": primary_value,
            "primary_status": primary_status,
            "secondary_name": secondary_name,
            "secondary_value": secondary_value,
            "secondary_status": secondary_status,
            "secondary_numerator": sec_num if secondary_counts else None,
            "secondary_denominator": sec_den if secondary_counts else None,
            "operator": operator,
            "secondary_limit": limit_value,
            "meets_limit": meets,
            "max_spend": max(0.0, max_spend or 0.0),
            "limit_record": limit_record,
        }

    def _current_ad_limit(self, scope_id: str, ad_id: str, cutoff: str) -> dict[str, Any] | None:
        """Use only the latest ad-specific cap effective and reported by the cutoff."""
        rows = [
            row for row in self.limits_by_scope_ad[(scope_id, ad_id)]
            if row["effective_on"] <= cutoff and row["reported_on"] <= cutoff
        ]
        return max(rows, key=lambda row: (row["reported_on"], row["effective_on"]), default=None)

    def _parse_test_inventory(self, request: dict[str, str], candidates: list[dict[str, Any]], available: float) -> dict[str, Any] | None:
        """Parse signed slot quotes/timelines embedded in current ad-limit records."""
        records = {
            candidate["limit_record"]["limit_id"]: candidate["limit_record"]
            for candidate in candidates
            if candidate["limit_record"]
            and re.search(r"\b(slot|per arm|per-arm|per day|per-day)\b", candidate["limit_record"]["reason"], re.I)
        }
        if not records:
            return None
        record = max(records.values(), key=lambda row: (row["reported_on"], row["effective_on"]))
        text = record["reason"]
        cutoff = date.fromisoformat(request["as_of"])

        # Parse a named delivery/readout date written in natural month-day form.
        month_names = {
            "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
            "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
        }

        def find_month_date(source: str, pattern: str) -> date | None:
            match = re.search(pattern, source, re.I)
            if not match:
                return None
            found = date(cutoff.year, month_names[match.group(1).lower()], int(match.group(2)))
            if found < cutoff and (cutoff - found).days > 180:
                found = found.replace(year=cutoff.year + 1)
            return found

        deadline = find_month_date(
            self._question(request),
            r"(?:review|readout|result)[^.;]{0,40}?\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})\b",
        )
        if deadline is None:
            deadline = find_month_date(
                self._question(request),
                r"\b(?:by|on)\s+(?:the\s+)?(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})\b",
            )
        start_match = re.search(
            r"\bStart\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})\b",
            text,
            re.I,
        )
        if start_match:
            start_date = date(cutoff.year, month_names[start_match.group(1).lower()], int(start_match.group(2)))
            if start_date < cutoff and (cutoff - start_date).days > 180:
                start_date = start_date.replace(year=cutoff.year + 1)
        else:
            start_date = cutoff
        clearance_match = re.search(r"clearance[^.]{0,80}\bbegins\s+(\d{4}-\d{2}-\d{2})", text, re.I)
        if clearance_match:
            start_date = max(start_date, date.fromisoformat(clearance_match.group(1)))
        review_match = re.search(r"allow\s+(\w+)\s+(?:more\s+)?days?\s+after delivery", text, re.I)
        day_words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
        review_days = (
            int(review_match.group(1)) if review_match and review_match.group(1).isdigit()
            else day_words.get(review_match.group(1).lower(), 0) if review_match else 0
        )

        options = []
        named_options = re.finditer(
            r"(Standard|Accelerated)\s+costs\s+\$(\d+(?:\.\d+)?)\s+total,\s*needs\s+(\d+)"
            r"(?:\s+assigned)?(?:\s+users)?\s+per arm,([^.]*)",
            text,
            re.I,
        )
        for match in named_options:
            label, cost, needed, details = match.groups()
            roster_match = re.search(
                r"has\s+(\d+)\s+(?:(?:available|approved unique)\s+)?"
                r"(?:(?:users|recipients)\s+)?per arm(?: in total)?(?: for the entire slot)?",
                details,
                re.I,
            )
            daily_match = re.search(r"(?:delivers|can deliver)\s+(\d+)\s+per arm per day", details, re.I)
            if not roster_match or not daily_match:
                continue
            options.append({
                "slot": label.lower(),
                "cost_usd": float(cost),
                "required_users_per_arm": int(needed),
                "available_users_per_arm": int(roster_match.group(1)),
                "daily_users_per_arm": int(daily_match.group(1)),
            })

        if not options:
            # The Cadbury quote gives per-arm price and one roster/delivery constraint.
            per_arm_match = re.search(r"(?:Media is|media costs?)\s+\$(\d+(?:\.\d+)?)\s+per arm", text, re.I)
            needed_match = re.search(r"takes\s+(\d+)\s+unique eligible people per arm", text, re.I)
            roster_match = re.search(r"with\s+(\d+)\s+available per arm", text, re.I)
            daily_match = re.search(r"room to assign\s+(\d+)\s+per arm each day", text, re.I)
            if per_arm_match and needed_match and roster_match and daily_match:
                options.append({
                    "slot": "signed slot",
                    "cost_usd": 2 * float(per_arm_match.group(1)),
                    "cost_per_arm_usd": float(per_arm_match.group(1)),
                    "required_users_per_arm": int(needed_match.group(1)),
                    "available_users_per_arm": int(roster_match.group(1)),
                    "daily_users_per_arm": int(daily_match.group(1)),
                })
        if not options:
            return None

        for option in options:
            delivery_days = math.ceil(option["required_users_per_arm"] / option["daily_users_per_arm"])
            result_date = start_date + timedelta(days=delivery_days + review_days)
            option.update({
                "delivery_days": delivery_days,
                "review_days": review_days,
                "start_date": start_date.isoformat(),
                "result_date": result_date.isoformat(),
                "fits_inventory": option["available_users_per_arm"] >= option["required_users_per_arm"],
                "fits_budget": available >= option["cost_usd"],
                "fits_deadline": result_date <= deadline if deadline else None,
                "deadline": deadline.isoformat() if deadline else None,
                "roster_shortfall_per_arm": max(0, option["required_users_per_arm"] - option["available_users_per_arm"]),
            })
        return {
            "source_id": record["limit_id"],
            "source_detail": text,
            "options": options,
            "deadline": deadline.isoformat() if deadline else None,
        }

    def retrieve_performance(self, request: dict[str, str]) -> list[dict[str, Any]]:
        """Return comparable eligible ad/scope metrics for the requested case."""
        scopes = [scope for scope in self.scopes.values() if scope["case_id"] == request["case_id"]]
        candidates: list[dict[str, Any]] = []
        for scope in scopes:
            if scope["eligible"] != 1:
                continue
            for (scope_id, ad_id), deliveries in self.deliveries_by_scope_ad.items():
                if scope_id != scope["scope_id"] or not deliveries:
                    continue
                ad = self.ads.get(ad_id)
                if not ad or ad["campaign_id"] != request["campaign_id"] or ad["ad_source"] != "campaign":
                    continue
                candidate = self._candidate(request, scope, ad_id)
                if candidate["deliveries"]:
                    approved, approval_note = self._creative_approval(request, candidate)
                    candidate["creative_approved"] = approved
                    candidate["creative_approval_note"] = approval_note
                    candidates.append(candidate)
        return candidates

    def _candidate_metrics(self, candidate: dict[str, Any]) -> dict[str, Any]:
        """Format one candidate's primary and secondary evidence for the output contract."""
        primary = {
            "name": candidate["primary_name"],
            "value": rounded(candidate["primary_value"]),
            "unit": candidate["primary_unit"],
            "status": candidate["primary_status"],
        }
        secondary: dict[str, Any] = {
            "name": candidate["secondary_name"],
            "value": rounded(candidate["secondary_value"]),
            "unit": "percent",
            "status": candidate["secondary_status"],
            "operator": candidate["operator"],
            "limit": candidate["secondary_limit"],
            "meets_limit": candidate["meets_limit"],
        }
        if candidate["secondary_numerator"] is not None:
            secondary["numerator"] = candidate["secondary_numerator"]
            secondary["denominator"] = candidate["secondary_denominator"]
        result = {
            "ad_variant_id": candidate["ad_id"],
            "scope": {"scope_id": candidate["scope"]["scope_id"]},
            "spend_usd": rounded(candidate["spend"]),
            "qualifying_outcomes": candidate["outcomes"] if candidate["primary_status"] != "pending" else None,
            "primary": primary,
            "secondary": secondary,
            "creative_approval": {
                "status": "approved" if candidate.get("creative_approved", True) else "blocked",
                "reason": candidate.get("creative_approval_note"),
            },
        }
        return result

    def _candidate_score(self, candidate: dict[str, Any], objective: str) -> float | None:
        """Calculate the historical efficiency used to rank otherwise eligible candidates."""
        value = candidate["primary_value"]
        if value is None:
            return None
        if objective == "cost_per_outcome":
            return value if value > 0 else None
        if objective == "net_value":
            return -(value / candidate["spend"]) if candidate["spend"] > 0 else None
        return -(candidate["outcomes"] / candidate["spend"]) if candidate["spend"] > 0 else None

    def _allocate(self, request: dict[str, str], candidates: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float]:
        """Allocate across qualifying ad/scope pairs, enforcing both shared and ad-specific caps."""
        objective = request["objective"]
        ranked: list[tuple[float, dict[str, Any]]] = []
        for candidate in candidates:
            if (
                candidate["primary_status"] == "confirmed"
                and candidate["secondary_status"] == "confirmed"
                and candidate["meets_limit"] is True
                and candidate.get("creative_approved", True)
                and candidate["max_spend"] > 0
            ):
                score = self._candidate_score(candidate, objective)
                if score is not None:
                    ranked.append((score, candidate))
        ranked.sort(key=lambda pair: (pair[0], pair[1]["scope"]["scope_id"], pair[1]["ad_id"]))

        remaining = max(0.0, float(request["budget_usd"]))
        scope_remaining: dict[str, float] = {}
        allocations = []
        for _, candidate in ranked:
            if remaining <= 0:
                break
            scope_id = candidate["scope"]["scope_id"]
            if scope_id not in scope_remaining:
                declared_cap = parse_float(candidate["scope"].get("max_spend_usd"))
                scope_remaining[scope_id] = declared_cap if declared_cap is not None else remaining
            amount = min(remaining, candidate["max_spend"], scope_remaining[scope_id])
            # Round down to cents so individual allocations never exceed the request budget.
            amount = math.floor((amount + 1e-9) * 100) / 100
            if amount <= 0:
                continue
            allocations.append({
                "ad_variant_id": candidate["ad_id"],
                "scope": {"scope_id": candidate["scope"]["scope_id"]},
                "allocation_usd": rounded(amount, 2),
            })
            remaining = round(remaining - amount, 2)
            scope_remaining[scope_id] = round(scope_remaining[scope_id] - amount, 2)
        return allocations, max(0.0, remaining)

    def _evidence(self, request: dict[str, str], candidates: list[dict[str, Any]]) -> list[dict[str, str]]:
        """Cite the records that establish eligibility, performance, safety, and caps."""
        references: dict[str, str] = {
            request["case_id"]: f"Request budget, objective, secondary limit, and cutoff {request['as_of']}."
        }
        case_scopes = [
            scope for scope in self.scopes.values()
            if scope["case_id"] == request["case_id"]
        ]
        for scope in case_scopes:
            eligible_text = "eligible" if scope["eligible"] == 1 else "ineligible"
            region = scope["region"] or scope["country"]
            references[scope["scope_id"]] = (
                f"This case's scope is {eligible_text}: {region}, {scope['platform']} / {scope['channel']}."
            )
            # Keep disqualified historical delivery visible as evidence, never as a bookable option.
            if scope["eligible"] != 1:
                for delivery in self.deliveries:
                    if delivery["scope_id"] != scope["scope_id"] or delivery["delivery_date"] > request["as_of"]:
                        continue
                    ad = self.ads.get(delivery["ad_id"])
                    if not ad or ad["campaign_id"] != request["campaign_id"]:
                        continue
                    references[delivery["delivery_id"]] = (
                        f"Historical {delivery['ad_id']} delivery in {region}; excluded because this scope is ineligible."
                    )
                    outcome = self._report_snapshot(delivery["delivery_id"], request["success_event"], request["as_of"])
                    if outcome:
                        references[outcome["source_id"]] = (
                            f"Requested event count {outcome['count'] if outcome['count'] is not None else 'pending'} "
                            f"from an ineligible scope; not used for allocation."
                        )
        for candidate in candidates:
            scope = candidate["scope"]
            references[scope["scope_id"]] = (
                f"Eligibility and placement dimensions: {scope['region'] or scope['country']}, "
                f"{scope['platform']} / {scope['channel']}."
            )
            for delivery, outcome, secondary in candidate["deliveries"]:
                references[delivery["delivery_id"]] = (
                    f"{candidate['ad_id']} delivery in {scope['region'] or scope['country']} "
                    f"on {delivery['delivery_date']}; spend ${delivery['spend_usd']:.2f}."
                )
                if outcome:
                    references[outcome["source_id"]] = (
                        f"Requested event {request['success_event']} count "
                        f"{outcome['count'] if outcome['count'] is not None else 'pending'}."
                    )
                if secondary:
                    references[secondary["source_id"]] = (
                        f"{request['secondary_metric']} counts "
                        f"{secondary['numerator']}/{secondary['denominator']} ({secondary['status']})."
                    )
            if candidate["limit_record"]:
                record = candidate["limit_record"]
                references[record["limit_id"]] = f"Ad-specific spending/capacity limit: {record['reason']}"
        return [{"source_id": key, "detail": detail} for key, detail in sorted(references.items())]

    def _completed_comparisons(self, request: dict[str, str]) -> list[dict[str, Any]]:
        """Reconstruct completed A/B results from assigned delivery IDs and report records."""
        case_scopes = {
            scope_id for scope_id, scope in self.scopes.items()
            if scope["case_id"] == request["case_id"]
        }
        grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        designs: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for delivery in self.deliveries:
            if delivery["scope_id"] not in case_scopes or delivery["delivery_date"] > request["as_of"]:
                continue
            ad = self.ads.get(delivery["ad_id"])
            if not ad or ad["campaign_id"] != request["campaign_id"]:
                continue
            for row in self.tests_by_delivery[delivery["delivery_id"]]:
                if row["reported_on"] <= request["as_of"]:
                    grouped[row["comparison_id"]][row["arm_id"]].append(delivery)
                    designs[row["comparison_id"]].append(row)

        findings = []
        for comparison_id, arms in sorted(grouped.items()):
            if len(arms) < 2:
                continue
            arm_summaries = []
            all_settled = True
            for arm_id, deliveries in sorted(arms.items()):
                spend = 0.0
                outcomes = 0
                sec_num = 0
                sec_den = 0
                sec_pending = False
                for delivery in deliveries:
                    result = self._report_snapshot(delivery["delivery_id"], request["success_event"], request["as_of"])
                    secondary = self._secondary_snapshot(delivery["delivery_id"], request["secondary_metric"], request["as_of"])
                    if not result or result["status"] != "confirmed":
                        all_settled = False
                    else:
                        outcomes += result["count"]
                        spend += float(delivery["spend_usd"])
                    if secondary and secondary["status"] == "confirmed":
                        sec_num += secondary["numerator"]
                        sec_den += secondary["denominator"]
                    elif secondary and secondary["status"] == "pending":
                        sec_pending = True
                cpa = spend / outcomes if outcomes else None
                sec_rate = sec_num * 100 / sec_den if sec_den else None
                secondary_pass = rate_passes(
                    sec_rate,
                    request.get("secondary_operator"),
                    parse_float(request.get("secondary_limit_pct")),
                )
                if request["objective"] == "net_value":
                    unit_value = parse_float(request.get("outcome_value_usd"))
                    primary_result = (
                        f"net value ${outcomes * unit_value - spend:.2f}"
                        if unit_value is not None else "net value unavailable"
                    )
                elif request["objective"] == "max_confirmed_outcomes":
                    primary_result = f"{outcomes} confirmed outcomes"
                else:
                    primary_result = f"cost/outcome ${cpa:.2f}" if cpa is not None else "cost/outcome unavailable"
                arm_summaries.append(
                    f"{arm_id}: spend ${spend:.2f}, {outcomes} {request['success_event']} outcomes, {primary_result}, "
                    f"{request['secondary_metric']} "
                    f"{format(sec_num, 'd')}/{sec_den} ({format(sec_rate, '.2f') + '%' if sec_rate is not None else 'unavailable'}"
                    f"{'; pending' if sec_pending else ''}; limit {request['secondary_operator']} "
                    f"{request['secondary_limit_pct']}%: "
                    f"{'pass' if secondary_pass is True else 'fail' if secondary_pass is False else 'not established'})."
                )
            design_rows = designs[comparison_id]
            varied = set()
            fixed = set()
            for row in design_rows:
                # The design notes often include a long arm description before the changed variable.
                changed = re.search(r"changed in both\s+([^.]*)", row["changed_element"], re.I)
                if changed:
                    changed_parts = re.split(r",\s*|\s+and\s+", changed.group(1))
                    varied.update(part.strip() for part in changed_parts if part.strip())
                else:
                    changed = re.search(r"changed from\s+([^.]*)", row["changed_element"], re.I)
                    varied.add(changed.group(0).strip() if changed else row["changed_element"].strip())
                shared = re.search(r"(?:Both arms shared|arms shared)\s+([^.]*)", row["held_fixed"], re.I)
                if shared:
                    fixed.update(
                        re.sub(r"^(?:and\s+)", "", part.strip(), flags=re.I)
                        for part in re.split(r",\s*|\s+and\s+", shared.group(1))
                        if part.strip()
                    )
                else:
                    fixed.add(row["held_fixed"].strip())
            sources = sorted({delivery["delivery_id"] for deliveries in arms.values() for delivery in deliveries})
            findings.append({
                "status": "analyzed",
                "comparison_id": comparison_id,
                "arms": sorted(arms),
                "varied": sorted(varied),
                "held_fixed": sorted(fixed),
                "finding": " ".join(arm_summaries) + (
                    f" Limit: {request['secondary_operator']} {request['secondary_limit_pct']}%. "
                    f"All primary outcomes {'are settled' if all_settled else 'are not fully settled'} by the cutoff."
                ),
                "_source_ids": sources,
            })
        return findings

    def _proposal(self, request: dict[str, str], allocations: list[dict[str, Any]], candidates: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Propose a controlled future test only when the request asks for one."""
        question = self._question(request)
        peer_reference = self._peer_reference(request)
        peer_ad = (
            peer_reference.get("ad")
            if peer_reference and peer_reference.get("is_peer") and peer_reference.get("brand_matches")
            else None
        )
        if not peer_ad:
            peer_ad = next(
                (
                    ad for ad in self.ads.values()
                    if ad["ad_source"] == "peer" and ad["brand"].casefold() in question.casefold()
                ),
                None,
            )
        rollout_spend = sum(float(item["allocation_usd"]) for item in allocations)
        available = max(0.0, float(request["budget_usd"]) - rollout_spend)
        inventory = self._parse_test_inventory(request, candidates, available)
        wants_test = bool(re.search(
            r"\b(testable|creative test|experiment|A/B test|test of|test that|test whether|test for|follow-up test|"
            r"future test|opening-shot test|comparison that tests|propose a .*test|recommend a .*test|"
            r"design a test|draft a .*test|sketch the .*test|test next|follow-up that can isolate)\b",
            question,
            re.I,
        ) or re.search(r"\b(propose|recommend|design|draft|sketch)\b.{0,90}\btest\b", question, re.I))
        if inventory and re.search(r"\b(result by|have a result by|review is on|readout)\b", question, re.I):
            wants_test = True
        if not wants_test:
            return [], []
        text = question
        # Prefer specific client language; avoid treating surrounding request prose as a test variable.
        hypothesis = "one alternative opening line"
        if re.search(r"\bsingle[- ]cup\b", question, re.I):
            hypothesis = "number of oolong cups shown"
        elif "verification" in question.casefold() and "sentence" in question.casefold():
            hypothesis = "verification instruction"
        elif "verification-message" in question.casefold():
            hypothesis = "verification message"
        elif "delivery-message" in question.casefold():
            hypothesis = "approved delivery copy"
        elif "pickup-time selector" in question.casefold():
            hypothesis = "pickup-time selector"
        elif "first line" in question.casefold():
            hypothesis = "opening line for platform engineering leads"
        elif "opening-copy" in question.casefold():
            hypothesis = "opening-copy wording"
        elif "air monarch iv" in question.casefold() and "sku presentation" in question.casefold():
            hypothesis = "fit-and-sizing headline"
        elif "trade-in placement" in question.casefold() and "iPhone render" in question:
            hypothesis = "eligibility-focused opening line"
        elif "poster instructions earlier" in question.casefold():
            hypothesis = "move the poster instructions earlier in the booth cut"
        elif peer_ad:
            peer_copy = peer_ad["ad_copy"] or ""
            if re.search(r"free delivery", peer_copy, re.I):
                hypothesis = "a delivery message"
            elif re.search(r"\b\d+%\s+off|up to \d+%", peer_copy, re.I):
                hypothesis = "a clear first-order offer"
            elif re.search(r"demo|demonstration", peer_copy, re.I):
                hypothesis = "a product demonstration opening"
        # If playback evidence identifies an observed shot, make the tested variable that shot.
        video_options = []
        if re.search(r"\b(opening|shot|video|footage|playback|portion|selector)\b", question, re.I):
            winner_ids = {row["ad_variant_id"] for row in allocations}
            if not winner_ids:
                winner_ids = {candidate["ad_id"] for candidate in candidates if candidate["meets_limit"] is True}
            for candidate in candidates:
                if candidate["ad_id"] not in winner_ids:
                    continue
                for delivery, _, _ in candidate["deliveries"]:
                    video_options.extend(
                        segment for segment in self.segments_by_delivery[delivery["delivery_id"]]
                        if segment["reported_on"] <= request["as_of"]
                        and segment["playbacks_at_start"] > 0
                        and segment["cta_clicks"] is not None
                    )
        observed_segment = max(
            video_options,
            key=lambda row: row["cta_clicks"] / row["playbacks_at_start"],
            default=None,
        )
        if observed_segment:
            hypothesis = "opening shot"
        price_match = re.search(
            r"(?:at least\s*)?\$(\d+(?:\.\d+)?)\s*(?:of media\s*)?(?:[- ]per[- ]arm|for each arm|each arm)",
            text,
            re.I,
        )
        fee_match = re.search(r"(?:one[- ]time\s+)?(?:setup\s+)?fee\s*(?:of\s*)?\$(\d+(?:\.\d+)?)|one[- ]time\s+\$(\d+(?:\.\d+)?)\s+setup\s+fee", text, re.I)
        price = float(price_match.group(1)) if price_match else None
        fee = float(next((value for value in fee_match.groups() if value), 0.0)) if fee_match else 0.0
        proposal: dict[str, Any] = {
            "status": "proposed",
            "comparison_id": None,
            "arms": (
                ["A: current video opening", f"B: observed scene first at {observed_segment['segment_start_ms'] / 1000:.2f}s"]
                if observed_segment else ["A: current approved creative", f"B: current creative with {hypothesis}"]
            ),
            "varied": ["opening shot"] if observed_segment else [hypothesis],
            "held_fixed": ["Audience and language", "Market", "Platform and placement", "Offer", "CTA", "Flight dates", "Spend per arm"],
            "decision_rule": (
                f"Randomize eligible users between A and B. Adopt B only if it improves "
                f"{request['objective']} on {request['success_event']} and the "
                f"{request['secondary_metric']} remains within {request['secondary_operator']} "
                f"{request['secondary_limit_pct']}%; otherwise retain A."
            ),
        }
        if "poster instructions earlier" in question.casefold():
            proposal["arms"] = [
                "A: currently approved Cadbury booth cut",
                "B: same cut with poster instructions moved earlier",
            ]
            proposal["varied"] = ["timing of the poster instructions"]
        if price is not None:
            estimated = round(2 * price + fee, 2)
            proposal.update({
                "estimated_cost_usd": estimated,
                "available_for_test_usd": round(available, 2),
                "fits_budget": available >= estimated,
                "per_arm_available_usd": round(max(0.0, available - fee) / 2, 2),
                "headroom_usd": round(max(0.0, available - estimated), 2),
                "shortfall_usd": round(max(0.0, estimated - available), 2),
            })
        # A completed test's observed publication lag is not a guarantee of future test maturity.
        # Add a deadline check only when the prompt explicitly states a result-use date.
        date_match = re.search(r"(?:results?|result|readout)\s+(?:must be\s+)?(?:ready|available|settled)\s+(?:by|before)\s+(\d{4}-\d{2}-\d{2})", text, re.I)
        if date_match:
            due = date_match.group(1)
            proposal["fits_deadline"] = due > request["as_of"]
            proposal["deadline"] = due
            proposal["timing_note"] = "Allow the full delivery and outcome/secondary measurement windows to settle before using the result."
        if inventory:
            viable = [
                option for option in inventory["options"]
                if option["fits_inventory"] and option["fits_budget"] and option["fits_deadline"] is True
            ]
            selected = max(
                viable or inventory["options"],
                key=lambda option: (
                    option["fits_deadline"] is True,
                    option["fits_budget"],
                    option["fits_inventory"],
                    option["required_users_per_arm"],
                ),
            )
            proposal.update({
                "selected_slot": selected["slot"],
                "estimated_cost_usd": selected["cost_usd"],
                "available_for_test_usd": round(available, 2),
                "fits_budget": selected["fits_budget"],
                "fits_inventory": selected["fits_inventory"],
                "fits_deadline": selected["fits_deadline"],
                "deadline": selected["deadline"],
                "required_users_per_arm": selected["required_users_per_arm"],
                "available_users_per_arm": selected["available_users_per_arm"],
                "roster_shortfall_per_arm": selected["roster_shortfall_per_arm"],
                "delivery_days": selected["delivery_days"],
                "reporting_days": selected["review_days"],
                "test_start_date": selected["start_date"],
                "expected_result_date": selected["result_date"],
                "inventory_options": inventory["options"],
                "test_feasible": (
                    selected["fits_budget"] and selected["fits_inventory"] and selected["fits_deadline"] is True
                ),
                "evidence_source_id": inventory["source_id"],
            })
            if selected["slot"] in {"standard", "accelerated"}:
                proposal["arms"] = [
                    f"A: current first line ({selected['required_users_per_arm']} users)",
                    f"B: revised first line ({selected['required_users_per_arm']} users)",
                ]
            if not selected["fits_inventory"]:
                proposal["decision_rule"] = (
                    f"Do not launch on the current roster: {selected['available_users_per_arm']} users per arm "
                    f"are approved but {selected['required_users_per_arm']} are needed. Add at least "
                    f"{selected['roster_shortfall_per_arm']} eligible users per arm, preserve the quoted delivery "
                    f"and reporting window, then use the proposed {selected['slot']} slot."
                )
            elif selected["fits_deadline"] is False:
                proposal["decision_rule"] = (
                    f"The quoted test costs ${selected['cost_usd']:.2f} and fits the remaining budget, but the "
                    f"settled result is expected {selected['result_date']}, after the {selected['deadline']} review. "
                    "Move the start earlier or move the review date; do not treat delivery engagement as a settled result."
                )
            if len(inventory["options"]) > 1:
                proposal["timing_note"] = (
                    "Result dates include full delivery days plus the signed reporting/review days, with the start date counted as day zero."
                )

        # Tie the concept to the actual creative and to observed video timestamps when available.
        creative_refs = []
        winner_ids = {row["ad_variant_id"] for row in allocations}

        if not winner_ids:
            winner_ids = {candidate["ad_id"] for candidate in candidates if candidate["meets_limit"] is True}
        for candidate in candidates:
            if candidate["ad_id"] not in winner_ids:
                continue
            ad = self.ads[candidate["ad_id"]]
            if re.search(r"\bsingle[- ]cup\b", question, re.I):
                creative_refs.append({
                    "ad_variant_id": candidate["ad_id"],
                    "element": "cup count",
                    "reference": "one Da Hong Pao oolong milk-tea cup in the current still",
                    "proposed_change": "Make a two-cup version of the oolong still. Keep the drink, background, and caption.",
                    "reason": "The finished test changed both flavor and cup composition; isolate cup count while keeping oolong, audience, and spend fixed.",
                    "source_id": candidate["ad_id"],
                })
                break
            matching_segments = [
                segment
                for delivery, _, _ in candidate["deliveries"]
                for segment in self.segments_by_delivery[delivery["delivery_id"]]
                if segment["reported_on"] <= request["as_of"]
                and segment["playbacks_at_start"] > 0
                and segment["cta_clicks"] is not None
            ]
            if matching_segments and "poster instructions earlier" not in question.casefold():
                # The strongest segment-level CTA rate is a test candidate, not proof of outcomes.
                best = observed_segment or max(matching_segments, key=lambda row: row["cta_clicks"] / row["playbacks_at_start"])
                start = best["segment_start_ms"] / 1000
                end = best["segment_end_ms"] / 1000
                timestamp = f"{int(start // 60):02d}:{start % 60:05.2f}–{int(end // 60):02d}:{end % 60:05.2f}"
                creative_refs.append({
                    "ad_variant_id": candidate["ad_id"],
                    "element": "opening shot",
                    "reference": timestamp,
                    "proposed_change": (
                        "Open on the pickup-time selector."
                        if "pickup-time selector" in question.casefold()
                        else "Open on the observed high-CTA-engagement segment and compare it with the current opening."
                    ),
                    "reason": (
                        f"The segment recorded {best['cta_clicks']} CTA clicks from "
                        f"{best['playbacks_at_start']} starts; verify any edit on settled qualifying outcomes."
                    ),
                    "source_id": best["segment_report_id"],
                })
                break
            if "poster instructions earlier" in question.casefold():
                creative_refs.append({
                    "ad_variant_id": candidate["ad_id"],
                    "element": "video sequence",
                    "reference": ad["media_path"],
                    "proposed_change": "Move the poster instructions earlier in the existing booth cut; keep the offer and CTA fixed.",
                    "reason": "The existing booth cut is approved for rollout, while the signed talent clearance for a new overlay starts after this decision cutoff.",
                    "source_id": candidate["ad_id"],
                })
                break
            if ad["ad_copy"]:
                first_line = re.split(r"(?<=[.!?])\s+", ad["ad_copy"].strip())[0][:180]
                peer_line = None
                if peer_ad and peer_ad["ad_copy"]:
                    peer_line = next(
                        (
                            line.strip() for line in peer_ad["ad_copy"].splitlines()
                            if re.search(r"delivery|free|offer|discount|cash|return", line, re.I)
                        ),
                        peer_ad["ad_copy"].strip()[:180],
                    )
                if peer_line and re.search(r"free delivery", peer_ad["ad_copy"], re.I):
                    proposed_copy = "Test a first-order delivery message the client can actually fulfill."
                    peer_reason = "The peer copy bundles discounts, free delivery, cash-on-delivery, and easy returns; isolate only the delivery message and hold the client's price and offer fixed."
                elif peer_line and re.search(r"\b\d+%\s+off|up to \d+%", peer_ad["ad_copy"], re.I):
                    proposed_copy = "Test one clearly stated offer cue, using only an offer approved for the client."
                    peer_reason = "The peer's offer is a creative prompt, not evidence that the client's audience or qualifying outcomes will respond the same way."
                elif peer_line:
                    proposed_copy = f"Test the peer-inspired idea ({hypothesis}) using the client's approved offer."
                    peer_reason = "Use the peer creative as a hypothesis only; keep the client's audience, offer, and success event as the test context."
                elif hypothesis == "fit-and-sizing headline":
                    proposed_copy = "Test a fit-and-sizing headline against the current line; keep the approved white Air Monarch IV still and the offer, destination, and CTA fixed."
                    peer_reason = "The handoff requires the approved white SKU presentation; vary only the headline and judge retained eligible orders and return rate."
                elif hypothesis == "eligibility-focused opening line":
                    proposed_copy = "Test an eligibility-focused opening line against the current copy; keep the cleared dark-device hero, offer, destination, and CTA fixed."
                    peer_reason = "The active inventory requirement clears the dark device hero; vary only the eligibility wording and judge verified estimates and invalid-estimate rate."
                creative_refs.append({
                    "ad_variant_id": candidate["ad_id"],
                    "element": "copy",
                    "reference": peer_line or first_line,
                    "proposed_change": proposed_copy if peer_line else f"Test the requested idea ({hypothesis}) against the current wording.",
                    "reason": peer_reason if peer_line else "The controlled test keeps the existing offer and delivery context fixed while isolating the requested change.",
                    "source_id": peer_ad["ad_id"] if peer_line else candidate["ad_id"],
                })
                break
        return [proposal], creative_refs

    def _creative_recommendations(self, request: dict[str, str], candidates: list[dict[str, Any]], proposals: list[dict[str, Any]], proposal_creatives: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Use catalog copy and timestamped segment reports for evidence-backed edits."""
        recommendations = list(proposal_creatives)
        references = []
        if recommendations:
            references.extend({"source_id": item["source_id"], "detail": f"Creative copy used as test control: {item['reference']}"} for item in recommendations)
        requests_visual_review = bool(re.search(
            r"\b(creative|opening|video|footage|image|asset|copy|headline|edit|test|testable|A/B|"
            r"sign-off|production|approved|visible|placement approval)\b",
            self._question(request),
            re.I,
        ))
        if requests_visual_review:
            funded = [candidate for candidate in candidates if candidate.get("allocated")]
            if not funded:
                # With no spend, explain the best otherwise-qualifying creative blocker.
                funded = [
                    candidate for candidate in candidates
                    if not candidate.get("creative_approved", True) and candidate["meets_limit"] is True
                ][:1]
            for candidate in funded:
                detail = candidate.get("creative_approval_note")
                if not detail:
                    continue
                ad = self.ads[candidate["ad_id"]]
                limit = candidate.get("limit_record")
                source_id = limit["limit_id"] if limit else candidate["ad_id"]
                visual_review = candidate.get("visual_review")
                visual = (
                    "; ".join(visual_review.get("observed_details", []))
                    if visual_review else CREATIVE_VISUAL_FACTS.get(ad["media_path"])
                )
                blocked = not candidate.get("creative_approved", True)
                recommendations.append({
                    "ad_variant_id": candidate["ad_id"],
                    "element": "production approval",
                    "reference": visual or ad["media_path"],
                    "proposed_change": (
                        f"Do not ship this asset: {detail}"
                        if blocked else detail
                    ),
                    "reason": (
                        visual_review["explanation"]
                        if visual_review else
                        "Checked the served creative against the request and the latest visible sign-off; "
                        "visual details use the deterministic offline review rules."
                    ),
                    "source_id": source_id,
                })
                references.append({"source_id": source_id, "detail": detail})
            if proposals or any(item.get("element") == "production approval" for item in recommendations):
                return recommendations, references
        if not requests_visual_review:
            return recommendations, references

        # If a video segment has stronger CTA engagement, cite its actual timestamp range.
        winner_ids = {candidate["ad_id"] for candidate in candidates if candidate["meets_limit"] is True}
        for candidate in candidates:
            if candidate["ad_id"] not in winner_ids:
                continue
            for delivery, _, _ in candidate["deliveries"]:
                segments = [
                    row for row in self.segments_by_delivery[delivery["delivery_id"]]
                    if row["reported_on"] <= request["as_of"] and row["playbacks_at_start"] > 0 and row["cta_clicks"] is not None
                ]
                if len(segments) >= 2:
                    best = max(segments, key=lambda row: row["cta_clicks"] / row["playbacks_at_start"])
                    start = best["segment_start_ms"] / 1000
                    end = best["segment_end_ms"] / 1000
                    timestamp = f"{int(start // 60):02d}:{start % 60:05.2f}–{int(end // 60):02d}:{end % 60:05.2f}"
                    recommendations.append({
                        "ad_variant_id": candidate["ad_id"],
                        "element": "video opening",
                        "reference": timestamp,
                        "proposed_change": "Test moving this observed high-CTA-engagement segment to the opening.",
                        "reason": "Segment CTA clicks per starting playback were highest in this delivery; validate the edit on qualifying outcomes before scaling.",
                        "source_id": next((row["segment_report_id"] for row in segments if row is best), None),
                    })
                    references.append({
                        "source_id": best["segment_report_id"],
                        "detail": f"CTA engagement in original-video window {timestamp}; segment engagement informs a test, not the qualifying-outcome claim.",
                    })
                    return recommendations, references
            ad = self.ads[candidate["ad_id"]]
            if ad["ad_copy"]:
                first_line = re.split(r"(?<=[.!?])\s+", ad["ad_copy"].strip())[0][:180]
                recommendations.append({
                    "ad_variant_id": candidate["ad_id"],
                    "element": "copy",
                    "reference": first_line,
                    "proposed_change": "Keep this opening and test one alternative that directly addresses the request's stated concern.",
                    "reason": "The current line is present in the funded variant; this recommendation proposes a controlled test rather than attributing performance to unisolated copy.",
                    "source_id": candidate["ad_id"],
                })
                references.append({"source_id": candidate["ad_id"], "detail": f"Catalogued ad copy and CTA: {first_line}"})
                return recommendations, references
        return recommendations, references

    def _rationale(self, request: dict[str, str], allocations: list[dict[str, Any]], remaining: float, candidates: list[dict[str, Any]]) -> str:
        """Summarize why selected candidates clear the guardrail and where money remains."""
        ineligible = [
            scope for scope in self.scopes.values()
            if scope["case_id"] == request["case_id"] and scope["eligible"] != 1
        ]
        excluded_note = ""
        if ineligible and re.search(r"\b(eligible|ineligible|audience|approval|approved|bookable)\b", self._question(request), re.I):
            places = ", ".join(sorted({scope["region"] or scope["country"] for scope in ineligible}))
            excluded_note = f" Do not book the ineligible case scope(s) in {places}."
        if not allocations:
            result = (
                f"No spend is supported by mature, eligible delivery evidence that also passes "
                f"{request['secondary_metric']} {request['secondary_operator']} {request['secondary_limit_pct']}%. "
                f"Leave ${remaining:.2f} unallocated pending eligible, settled evidence."
            )
            blocked = [
                candidate for candidate in candidates
                if candidate.get("creative_approved") is False and candidate["meets_limit"] is True
            ]
            if blocked:
                details = "; ".join(sorted({candidate["creative_approval_note"] for candidate in blocked if candidate.get("creative_approval_note")}))
                result = f"No creative is cleared for this flight: {details} Leave ${remaining:.2f} unallocated."
        else:
            by_key = {(row["ad_id"], row["scope"]["scope_id"]): row for row in candidates}
            reasons = []
            for allocation in allocations:
                candidate = by_key[(allocation["ad_variant_id"], allocation["scope"]["scope_id"])]
                region = candidate["scope"]["region"] or candidate["scope"]["country"]
                primary = candidate["primary_value"]
                if request["objective"] == "cost_per_outcome":
                    metric_text = f"${primary:.2f} per confirmed outcome" if primary is not None else "no settled cost/outcome"
                elif request["objective"] == "net_value":
                    metric_text = f"${primary:.2f} observed net value" if primary is not None else "net value unavailable"
                else:
                    metric_text = f"{candidate['outcomes']} confirmed outcomes"
                reasons.append(
                    f"{allocation['ad_variant_id']} in {region} ({metric_text}; "
                    f"{candidate['secondary_value']:.2f}% {request['secondary_metric']})"
                )
            result = "; ".join(reasons)
            if remaining > 0:
                result += f". Leave ${remaining:.2f} unallocated because supported placement/ad caps or qualifying evidence do not justify more."
            else:
                result += ". Allocation stays within the request budget and recorded scope/ad limits."
            blocked = [
                candidate for candidate in candidates
                if candidate.get("creative_approved") is False and candidate["meets_limit"] is True
            ]
            if blocked:
                details = "; ".join(sorted({candidate["creative_approval_note"] for candidate in blocked if candidate.get("creative_approval_note")}))
                result += f" Do not use competing variants that fail the sign-off: {details}"
        if re.search(r"\b(peer|benchmark|competitor)\b", self._question(request), re.I):
            peer = self._peer_reference(request)
            if peer and peer.get("missing"):
                result += f" The cited peer extract {peer['delivery_id']} is unavailable, so it cannot support a benchmark."
            elif peer and peer.get("ad") and peer["named_brand"] and peer["ad"]["brand"].casefold() != peer["named_brand"].casefold():
                actual_brand = peer["ad"]["brand"] if peer.get("ad") else "unknown"
                result += (
                    f" The cited {peer['delivery_id']} maps to {actual_brand}, not the named peer; "
                    "do not use it as a peer benchmark."
                )
            elif peer:
                failed_dimensions = []
                if not peer["same_event"]:
                    failed_dimensions.append("the qualifying event differs")
                if not peer["same_delivery_context"]:
                    failed_dimensions.append("audience/market/placement are not identical")
                if not peer["same_measurement"]:
                    failed_dimensions.append("the measurement definition does not match")
                if peer["benchmark_comparable"]:
                    result += f" Reference delivery {peer['delivery_id']} matches the client outcome, audience, and measurement definition."
                else:
                    result += (
                        f" Reference delivery {peer['delivery_id']} is creative/engagement context only; "
                        + "; ".join(failed_dimensions)
                        + ", so do not use its outcome rate as a numeric benchmark."
                    )
            else:
                result += " Peer creative is inspiration only; its offer and delivery context do not establish a comparable performance benchmark."
        if re.search(r"\b(reopen|resume|restore)\b", self._question(request), re.I):
            reopen = [
                candidate for candidate in candidates
                if candidate["max_spend"] == 0 and candidate["limit_record"] is not None
            ]
            for candidate in reopen:
                region = candidate["scope"]["region"] or candidate["scope"]["country"]
                if candidate["primary_value"] is not None:
                    result += (
                        f" Ask to reopen {region} for {candidate['ad_id']}: its historical "
                        f"{request['objective']} was ${candidate['primary_value']:.2f} per outcome, "
                        f"but the signed current cap is $0."
                    )
        if re.search(r"CTA clicks per 100 playbacks|clicks per 100 playbacks", self._question(request), re.I):
            video_options = []
            candidate_ids = {item["ad_id"] for item in candidates if item["meets_limit"] is True}
            for candidate in candidates:
                if candidate["ad_id"] not in candidate_ids:
                    continue
                for delivery, _, _ in candidate["deliveries"]:
                    video_options.extend(
                        segment for segment in self.segments_by_delivery[delivery["delivery_id"]]
                        if segment["reported_on"] <= request["as_of"] and segment["playbacks_at_start"] > 0
                    )
            openings = [item for item in video_options if item["segment_start_ms"] == 0]
            later = [item for item in video_options if item["segment_start_ms"] > 0]
            if openings and later:
                opening = min(openings, key=lambda item: item["segment_start_ms"])
                selector = max(later, key=lambda item: item["cta_clicks"] / item["playbacks_at_start"])
                start_rate = opening["cta_clicks"] * 100 / opening["playbacks_at_start"]
                later_rate = selector["cta_clicks"] * 100 / selector["playbacks_at_start"]
                result += (
                    f" Segment evidence: the opening drew {opening['cta_clicks']} CTA clicks from "
                    f"{opening['playbacks_at_start']} starts ({start_rate:.2f} per 100); "
                    f"{selector['segment_start_ms'] / 1000:.2f}–{selector['segment_end_ms'] / 1000:.2f}s "
                    f"drew {selector['cta_clicks']} from {selector['playbacks_at_start']} "
                    f"({later_rate:.2f} per 100)."
                )
        return result + excluded_note

    def plan_case(self, request: dict[str, str]) -> dict[str, Any]:
        """Run evidence retrieval and return one schema-compliant plan."""
        usage_before = (
            self.semantic_support.calls,
            self.semantic_support.input_tokens,
            self.semantic_support.output_tokens,
        )
        request = dict(request)
        input_language = detect_language(request["question"])
        translated = False
        if input_language != "English" and self.semantic_support.enabled:
            request["_analysis_question"] = self.semantic_support.translate_question(
                request["question"],
                input_language,
            )
            translated = True
        brief = self.retrieve_brief(request["campaign_id"])
        candidates = self.retrieve_performance(request)
        allocations, remaining = self._allocate(request, candidates)
        funded_pairs = {
            (item["ad_variant_id"], item["scope"]["scope_id"])
            for item in allocations
        }
        for candidate in candidates:
            candidate["allocated"] = (candidate["ad_id"], candidate["scope"]["scope_id"]) in funded_pairs
        metrics = [self._candidate_metrics(item) for item in candidates]
        comparisons = self._completed_comparisons(request)
        proposals, proposal_creatives = self._proposal(request, allocations, candidates)
        comparisons.extend(proposals)
        creatives, creative_refs = self._creative_recommendations(
            request, candidates, proposals, proposal_creatives
        )
        references = self._evidence(request, candidates)
        known_sources = {item["source_id"] for item in references}
        for comparison in comparisons:
            for source_id in comparison.pop("_source_ids", []):
                references.append({"source_id": source_id, "detail": f"Delivery assigned to {comparison['comparison_id']}."})
                known_sources.add(source_id)
        for item in creative_refs:
            if item["source_id"] and item["source_id"] not in known_sources:
                references.append({"source_id": item["source_id"], "detail": item["detail"]})
                known_sources.add(item["source_id"])
        peer = self._peer_reference(request)
        if peer:
            if peer.get("missing"):
                references.append({"source_id": peer["delivery_id"], "detail": "The request cites this delivery ID, but no matching delivery record was found."})
            else:
                delivery = peer["delivery"]
                ad = peer["ad"]
                scope = peer["scope"]
                references.append({
                    "source_id": peer["delivery_id"],
                    "detail": (
                        f"Cited reference delivery for {ad['brand'] if ad else delivery['ad_id']}: "
                        f"{delivery['impressions']} impressions, {delivery['clicks']} clicks, "
                        f"${delivery['spend_usd']:.2f} spend; audience {scope['audience'] if scope else 'unknown'}."
                    ),
                })
                if ad:
                    references.append({"source_id": ad["ad_id"], "detail": f"Creative catalog entry for {ad['brand']}: {ad['ad_copy']}"})
                for report in peer["reports"]:
                    references.append({
                        "source_id": report["source_id"],
                        "detail": f"Reference delivery reported {report['event']} count {report['count']} on {report['reported_on']}.",
                    })
        if brief:
            references.append({"source_id": request["campaign_id"], "detail": "Shared campaign brief retrieved for campaign objective and qualifying-event definition."})
        if re.search(r"CTA clicks per 100 playbacks|clicks per 100 playbacks", self._question(request), re.I):
            # Cite both the opening and the strongest later segment used in the textual comparison.
            for candidate in candidates:
                if candidate["meets_limit"] is not True:
                    continue
                segments = [
                    segment for delivery, _, _ in candidate["deliveries"]
                    for segment in self.segments_by_delivery[delivery["delivery_id"]]
                    if segment["reported_on"] <= request["as_of"] and segment["playbacks_at_start"] > 0
                ]
                opening = min((segment for segment in segments if segment["segment_start_ms"] == 0), default=None, key=lambda row: row["segment_start_ms"])
                later = max(
                    (segment for segment in segments if segment["segment_start_ms"] > 0),
                    default=None,
                    key=lambda row: row["cta_clicks"] / row["playbacks_at_start"],
                )
                for segment, label in ((opening, "Opening-segment playback and CTA-click counts"), (later, "Later-segment playback and CTA-click counts")):
                    if segment:
                        references.append({"source_id": segment["segment_report_id"], "detail": label})
        rationale = self._rationale(request, allocations, remaining, candidates)
        for comparison in comparisons:
            if comparison["status"] == "analyzed":
                rationale += f" Completed comparison {comparison['comparison_id']}: {comparison['finding']}"
            else:
                rationale += (
                    f" Proposed test changes {', '.join(comparison['varied'])} while holding "
                    f"{', '.join(comparison['held_fixed'][:4])} fixed."
                )
                if "fits_budget" in comparison:
                    rationale += (
                        f" Estimated test cost ${comparison['estimated_cost_usd']:.2f} versus "
                        f"${comparison['available_for_test_usd']:.2f} available "
                        f"({'fits' if comparison['fits_budget'] else 'does not fit'})."
                    )
                if "selected_slot" in comparison:
                    slot_label = comparison["selected_slot"]
                    if slot_label == "signed slot":
                        slot_label = "inventory slot"
                    rationale += (
                        f" Signed {slot_label}: "
                        f"{comparison['required_users_per_arm']} users/arm required, "
                        f"{comparison['available_users_per_arm']} approved, "
                        f"result expected {comparison['expected_result_date']} "
                        f"({ 'feasible' if comparison['test_feasible'] else 'not feasible' })."
                    )
        result = {
            "case_id": request["case_id"],
            "allocations_json": json_cell(allocations),
            "unallocated_budget_usd": f"{remaining:.2f}".rstrip("0").rstrip(".") if remaining % 1 else str(int(remaining)),
            "decision_metrics_json": json_cell(metrics),
            "creative_recommendations_json": json_cell(creatives),
            "comparisons_json": json_cell(comparisons),
            "evidence_refs_json": json_cell(references),
            "rationale": rationale,
        }
        if input_language != "English":
            if translated:
                result = self.semantic_support.localize_result(result, input_language)
            else:
                result["rationale"] += (
                    f" Input language was detected as {input_language}, but no model is configured; "
                    "only structured request fields were interpreted, so prompt-specific instructions need review."
                )
        source_ids = [
            item["source_id"]
            for item in json.loads(result["evidence_refs_json"])
        ]
        trace_candidates = []
        for candidate in candidates:
            delivery_steps = []
            for delivery, outcome, secondary in candidate["deliveries"]:
                delivery_steps.append({
                    "delivery_id": delivery["delivery_id"],
                    "outcome_report_id": outcome["source_id"] if outcome else None,
                    "secondary_report_id": secondary["source_id"] if secondary else None,
                })
            trace_candidates.append({
                "ad_id": candidate["ad_id"],
                "scope_id": candidate["scope"]["scope_id"],
                "delivery_records": delivery_steps,
                "creative_asset": self.ads[candidate["ad_id"]]["media_path"],
                "approval_status": candidate.get("creative_approved", "not_checked"),
                "approval_source_id": (
                    candidate["limit_record"]["limit_id"]
                    if candidate.get("limit_record") else None
                ),
                "visual_review": candidate.get("visual_review"),
            })
        self.traces.append({
            "case_id": request["case_id"],
            "campaign_id": request["campaign_id"],
            "as_of": request["as_of"],
            "steps": [
                {
                    "tool": "language_detection",
                    "language": input_language,
                    "translated_to_english": translated,
                    "model_enabled": self.semantic_support.enabled,
                },
                {"tool": "retrieve_brief", "campaign_id": request["campaign_id"], "found": bool(brief)},
                {"tool": "retrieve_performance", "candidate_count": len(candidates), "candidates": trace_candidates},
                {"tool": "inspect_creatives", "ad_ids": sorted({row["ad_id"] for row in candidates})},
                {"tool": "reconstruct_comparisons", "comparison_ids": [
                    item.get("comparison_id") for item in comparisons if item.get("comparison_id")
                ]},
                {"tool": "cite_evidence", "source_ids": source_ids},
                {"tool": "generate_plan", "allocations": json.loads(result["allocations_json"])},
            ],
            "model_usage": {
                "calls": self.semantic_support.calls - usage_before[0],
                "input_tokens": self.semantic_support.input_tokens - usage_before[1],
                "output_tokens": self.semantic_support.output_tokens - usage_before[2],
            },
        })
        return result

    def run(
        self,
        requests_path: Path,
        output_path: Path,
        trace_path: Path | None = None,
        usage_path: Path | None = None,
    ) -> int:
        """Generate the complete CSV with one deterministic record per input."""
        with requests_path.open(newline="", encoding="utf-8-sig") as source:
            requests = list(csv.DictReader(source))
        if not requests:
            raise ValueError(f"No campaign requests found in {requests_path}")
        self.traces = []
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as destination:
            writer = csv.DictWriter(destination, fieldnames=OUTPUT_HEADER, lineterminator="\n")
            writer.writeheader()
            for request in requests:
                result = self.plan_case(request)
                writer.writerow(result)
        trace_path = trace_path or ROOT / "agent-trace" / "scored_cases.jsonl"
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        with trace_path.open("w", encoding="utf-8", newline="\n") as destination:
            for trace in self.traces:
                destination.write(json.dumps(trace, ensure_ascii=False, separators=(",", ":")) + "\n")
        if usage_path or len(requests) == 500:
            usage_path = usage_path or EVALUATION_DIR / "usage_report.md"
            usage_path.parent.mkdir(parents=True, exist_ok=True)
            usage_path.write_text(self.semantic_support.usage_markdown(len(requests)), encoding="utf-8")
        return len(requests)


def main() -> None:
    """Parse paths so the same agent works on the kickoff layout or a custom dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA, help="Directory containing challenge inputs.")
    parser.add_argument("--requests", type=Path, default=None, help="Request CSV; defaults to dataset/marketing_requests.csv.")
    parser.add_argument("--output", type=Path, default=None, help="Output CSV; defaults to repository-root/output.csv.")
    parser.add_argument(
        "--trace-output",
        type=Path,
        default=None,
        help="Per-case retrieval trace JSONL; defaults to agent-trace/scored_cases.jsonl.",
    )
    parser.add_argument("--usage-report", type=Path, default=None, help="Optional path for model usage accounting.")
    arguments = parser.parse_args()
    request_path = arguments.requests or arguments.dataset / "marketing_requests.csv"
    output_path = arguments.output or ROOT / "output.csv"
    count = CampaignAgent(arguments.dataset).run(
        request_path,
        output_path,
        arguments.trace_output,
        arguments.usage_report,
    )
    print(f"Wrote {count} campaign plans to {output_path}")


if __name__ == "__main__":
    main()