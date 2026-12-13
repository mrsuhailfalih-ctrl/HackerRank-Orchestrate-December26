import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE))

from main import CampaignAgent, rate_passes
from semantic_support import SemanticSupport, detect_language


class CampaignAgentTests(unittest.TestCase):
    def test_missing_secondary_limit_is_unproven_not_an_exception(self):
        with (ROOT / "dataset/marketing_requests.csv").open(encoding="utf-8-sig", newline="") as source:
            request = next(csv.DictReader(source))
        request["secondary_limit_pct"] = ""
        plan = CampaignAgent().plan_case(request)
        allocations = json.loads(plan["allocations_json"])
        self.assertEqual(allocations, [])
        self.assertEqual(float(plan["unallocated_budget_usd"]), float(request["budget_usd"]))
        self.assertIsNone(rate_passes(3.0, "<=", None))
        self.assertIsNone(rate_passes(None, "<=", 10.0))

    def test_language_detection_and_no_credentials_default(self):
        self.assertEqual(detect_language("¿Dónde está la campaña para el cliente?"), "Spanish")
        self.assertEqual(detect_language("यह विज्ञापन अभियान का बजट है"), "Hindi")
        self.assertFalse(SemanticSupport().enabled)

    def test_optional_model_translation_and_localization(self):
        class FakeResponse:
            def __init__(self, content):
                self.content = content

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return json.dumps({
                    "choices": [{"message": {"content": self.content}}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 7},
                }).encode()

        with patch.dict(os.environ, {
            "CAMPAIGN_MODEL_API_KEY": "test-key",
            "CAMPAIGN_MODEL_NAME": "test-model",
            "CAMPAIGN_MODEL_BASE_URL": "https://example.invalid/v1",
        }):
            support = SemanticSupport()
            with patch("urllib.request.urlopen", return_value=FakeResponse('{"english":"Fund the eligible ad."}')):
                self.assertEqual(support.translate_question("Financia el anuncio elegible.", "Spanish"), "Fund the eligible ad.")
            result = {
                "rationale": "Fund the eligible ad.",
                "creative_recommendations_json": json.dumps([{
                    "ad_variant_id": "ad_01",
                    "reason": "The image passed review.",
                    "reference": "Exact source line",
                }]),
                "comparisons_json": "[]",
                "evidence_refs_json": "[]",
            }
            with patch("urllib.request.urlopen", return_value=FakeResponse(
                '{"translations":["Financie el anuncio elegible.","La imagen pasó la revisión."]}'
            )):
                localized = support.localize_result(result, "Spanish")
            creative = json.loads(localized["creative_recommendations_json"])[0]
            self.assertEqual(localized["rationale"], "Financie el anuncio elegible.")
            self.assertEqual(creative["reason"], "La imagen pasó la revisión.")
            self.assertEqual(creative["reference"], "Exact source line")
            self.assertEqual(support.calls, 2)
            self.assertEqual(support.input_tokens + support.output_tokens, 36)
            with tempfile.TemporaryDirectory() as temporary:
                image = Path(temporary) / "creative.png"
                image.write_bytes(
                    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
                    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\x0bIDATx\x9cc``\x00\x02"
                    b"\x00\x01\xa5\xf6E@\x00\x00\x00\x00IEND\xaeB`\x82"
                )
                with patch("urllib.request.urlopen", return_value=FakeResponse(
                    '{"approved":false,"observed_details":["requirement not visible"],"explanation":"The required label is absent."}'
                )):
                    review = support.review_creative(str(image), "Sample copy", "Shop now", "Required label visible")
                self.assertIs(review["approved"], False)
                self.assertEqual(support.calls, 3)

    def test_sample_run_writes_one_trace_per_request(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "plans.csv"
            trace = Path(temporary) / "trace.jsonl"
            count = CampaignAgent().run(
                ROOT / "dataset/sample_marketing_requests.csv",
                output,
                trace,
            )
            with output.open(encoding="utf-8", newline="") as source:
                plans = list(csv.DictReader(source))
            traces = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(count, 37)
            self.assertEqual(len(plans), 37)
            self.assertEqual([row["case_id"] for row in plans], [row["case_id"] for row in traces])
            self.assertEqual(
                [step["tool"] for step in traces[0]["steps"]],
                [
                    "language_detection", "retrieve_brief", "retrieve_performance",
                    "inspect_creatives", "reconstruct_comparisons", "cite_evidence", "generate_plan",
                ],
            )

    def test_packaged_entrypoint_accepts_external_dataset_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            location = Path(temporary)
            for name in ("main.py", "semantic_support.py"):
                (location / name).write_bytes((CODE / name).read_bytes())
            output = location / "plans.csv"
            trace = location / "trace.jsonl"
            command = [
                sys.executable, str(location / "main.py"),
                "--dataset", str(ROOT / "dataset"),
                "--requests", str(ROOT / "dataset/sample_marketing_requests.csv"),
                "--output", str(output),
                "--trace-output", str(trace),
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)
            with output.open(encoding="utf-8", newline="") as source:
                self.assertEqual(len(list(csv.DictReader(source))), 37)
            self.assertEqual(len(trace.read_text(encoding="utf-8").splitlines()), 37)

    def test_packaged_evaluator_accepts_external_dataset_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            location = Path(temporary)
            (location / "evaluation").mkdir()
            evaluator = location / "evaluation/main.py"
            evaluator.write_bytes((CODE / "evaluation/main.py").read_bytes())
            output = location / "output.csv"
            trace = location / "scored_cases.jsonl"
            report = location / "evaluation/evaluation.md"
            run_command = [
                sys.executable, str(CODE / "main.py"),
                "--dataset", str(ROOT / "dataset"),
                "--requests", str(ROOT / "dataset/marketing_requests.csv"),
                "--output", str(output),
                "--trace-output", str(trace),
            ]
            subprocess.run(run_command, check=True, capture_output=True, text=True)
            command = [
                sys.executable, str(evaluator),
                "--dataset", str(ROOT / "dataset"),
                "--output", str(output),
                "--trace", str(trace),
                "--report", str(report),
            ]
            completed = subprocess.run(command, check=True, capture_output=True, text=True)
            self.assertIn("500 PASS", completed.stdout)
            self.assertTrue(report.is_file())


if __name__ == "__main__":
    unittest.main()
