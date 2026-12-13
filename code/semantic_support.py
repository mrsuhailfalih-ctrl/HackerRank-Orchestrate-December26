"""Optional language and visual review through an OpenAI-compatible API."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import shutil
import subprocess
import tempfile
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


LANGUAGE_MARKERS = {
    "Spanish": {"el", "la", "los", "las", "que", "por", "para", "una", "uno", "con", "puede", "presupuesto"},
    "French": {"le", "la", "les", "des", "pour", "avec", "une", "est", "campagne", "budget"},
    "German": {"der", "die", "das", "und", "für", "mit", "eine", "ist", "budget", "anzeigen"},
    "Portuguese": {"que", "uma", "para", "com", "dos", "das", "não", "campanha", "orçamento"},
    "Italian": {"che", "per", "con", "una", "del", "della", "campagna", "budget", "annuncio"},
    "Dutch": {"het", "een", "voor", "met", "deze", "welke", "campagne", "budget"},
}

SCRIPT_LANGUAGES = {
    "ARABIC": "Arabic",
    "BENGALI": "Bengali",
    "DEVANAGARI": "Hindi",
    "GREEK": "Greek",
    "GUJARATI": "Gujarati",
    "HEBREW": "Hebrew",
    "HIRAGANA": "Japanese",
    "KATAKANA": "Japanese",
    "HANGUL": "Korean",
    "CJK": "Chinese",
    "THAI": "Thai",
    "TELUGU": "Telugu",
    "TAMIL": "Tamil",
    "MALAYALAM": "Malayalam",
    "KANNADA": "Kannada",
    "CYRILLIC": "Russian",
}


def detect_language(text: str) -> str:
    """Best-effort language hint; provider translation remains authoritative."""
    script_counts: dict[str, int] = {}
    letters = 0
    for character in text:
        if not character.isalpha():
            continue
        letters += 1
        name = unicodedata.name(character, "")
        for marker, language in SCRIPT_LANGUAGES.items():
            if marker in name:
                script_counts[language] = script_counts.get(language, 0) + 1
                break
    if script_counts:
        language, count = max(script_counts.items(), key=lambda item: item[1])
        if count >= 3 and count / max(letters, 1) >= 0.12:
            return language
    words = {word.strip(".,!?;:()[]{}\"'“”‘’").casefold() for word in text.split()}
    matches = [
        (len(words & markers), language)
        for language, markers in LANGUAGE_MARKERS.items()
    ]
    count, language = max(matches, default=(0, "English"))
    return language if count >= 3 else "English"


class SemanticSupport:
    """Optional compatible model client; disabled unless all required settings exist."""

    def __init__(self) -> None:
        self.api_key = os.environ.get("CAMPAIGN_MODEL_API_KEY", "")
        self.base_url = os.environ.get("CAMPAIGN_MODEL_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = os.environ.get("CAMPAIGN_MODEL_NAME", "")
        self.provider = os.environ.get("CAMPAIGN_MODEL_PROVIDER", "OpenAI-compatible")
        self.enabled = bool(self.api_key and self.model)
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self._creative_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def usage_markdown(self, requests: int) -> str:
        """Report observed provider usage without guessing unknown model prices."""
        input_rate = os.environ.get("CAMPAIGN_MODEL_INPUT_COST_PER_1M")
        output_rate = os.environ.get("CAMPAIGN_MODEL_OUTPUT_COST_PER_1M")
        estimated_cost: float | None = None
        if input_rate is not None and output_rate is not None:
            estimated_cost = (
                self.input_tokens * float(input_rate) + self.output_tokens * float(output_rate)
            ) / 1_000_000
        if self.calls == 0:
            estimated_cost = 0.0
        cost_text = f"${estimated_cost:.6f}" if estimated_cost is not None else "Unknown (set model token rates)"
        average = lambda count: count / requests if requests else 0
        provider = f"{self.provider} compatible endpoint" if self.enabled and self.calls else "None (offline deterministic agent)"
        model = self.model if self.enabled and self.calls else "None"
        return "\n".join([
            "# Token usage and cost report",
            "",
            "Counts are from the most recent run that generated the output CSV. No credentials or configuration secrets are recorded.",
            "",
            "| Provider | Model | Calls | Input tokens | Output tokens | Total tokens | Estimated cost |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            f"| {provider} | {model} | {self.calls} | {self.input_tokens} | {self.output_tokens} | {self.input_tokens + self.output_tokens} | {cost_text} |",
            "",
            f"- Requests in run: {requests}",
            f"- Average input tokens/request: {average(self.input_tokens):.2f}",
            f"- Average output tokens/request: {average(self.output_tokens):.2f}",
            f"- Average total tokens/request: {average(self.input_tokens + self.output_tokens):.2f}",
            f"- Estimated cost/request: {f'${estimated_cost / requests:.6f}' if estimated_cost is not None and requests else 'Unknown'}",
            "- Model configuration uses `CAMPAIGN_MODEL_API_KEY`, `CAMPAIGN_MODEL_BASE_URL`, and `CAMPAIGN_MODEL_NAME` environment variables.",
            "",
        ])

    def _chat(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        if not self.enabled:
            raise RuntimeError("Model support is disabled; configure the documented CAMPAIGN_MODEL_* variables.")
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "response_format": {"type": "json_object"},
        }).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Configured model request failed: {error}") from error
        usage = result.get("usage", {})
        self.calls += 1
        self.input_tokens += int(usage.get("prompt_tokens", 0))
        self.output_tokens += int(usage.get("completion_tokens", 0))
        try:
            return json.loads(result["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise RuntimeError("Configured model returned a non-JSON or incomplete response.") from error

    def translate_question(self, text: str, language: str) -> str:
        """Translate a request to English without changing IDs, numbers, or constraints."""
        result = self._chat([{
            "role": "user",
            "content": (
                "Translate the following marketing request from " + language +
                " into English. Preserve all IDs, names, dates, numbers, units, limits, "
                "and logical conditions exactly. Return JSON with an 'english' string only.\n\n" + text
            ),
        }])
        translated = result.get("english")
        if not isinstance(translated, str) or not translated.strip():
            raise RuntimeError("Model translation response did not contain a non-empty 'english' string.")
        return translated

    def localize_result(self, result: dict[str, Any], language: str) -> dict[str, Any]:
        """Translate narrative values only; preserve schema keys and source identifiers."""
        copy = dict(result)
        fields: list[tuple[str, Any, str]] = []
        copy["rationale"] = result["rationale"]
        fields.append(("rationale", copy, "rationale"))
        narrative_fields = {
            "finding", "decision_rule", "timing_note", "proposed_change", "reason", "detail"
        }
        for column in ("creative_recommendations_json", "comparisons_json", "evidence_refs_json"):
            objects = json.loads(result[column])
            for index, item in enumerate(objects):
                for key in narrative_fields:
                    if isinstance(item.get(key), str) and item[key]:
                        fields.append((f"{column}:{index}:{key}", item, key))
            copy[column] = objects
        if not fields:
            return result
        translated = self._chat([{
            "role": "user",
            "content": (
                f"Translate each text value into {language}. Keep IDs, names, dates, numbers, "
                "metric names, source references, and the number/order of entries unchanged. "
                "Return JSON with a 'translations' array of strings in the same order.\n\n"
                + json.dumps([copy_ref[2] for copy_ref in fields], ensure_ascii=False)
            ),
        }]).get("translations")
        if not isinstance(translated, list) or len(translated) != len(fields) or not all(isinstance(item, str) for item in translated):
            raise RuntimeError("Model localization response did not preserve the narrative field list.")
        for (_, target, key), text in zip(fields, translated):
            target[key] = text
        for column in ("creative_recommendations_json", "comparisons_json", "evidence_refs_json"):
            if column in copy and isinstance(copy[column], list):
                copy[column] = json.dumps(copy[column], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return copy

    @staticmethod
    def _media_images(path: Path) -> list[tuple[str, str]]:
        """Return still image data or sampled video frames for vision-capable models."""
        if not path.is_file():
            return []
        suffix = path.suffix.casefold()
        if suffix in {".jpg", ".jpeg", ".png", ".webp"}:
            mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            return [(mime, encoded)]
        if suffix != ".mp4":
            return []
        ffmpeg = os.environ.get("CAMPAIGN_FFMPEG", "ffmpeg")
        if not (Path(ffmpeg).is_file() or shutil.which(ffmpeg)):
            return []
        frames: list[tuple[str, str]] = []
        with tempfile.TemporaryDirectory(prefix="campaign-frames-") as directory:
            for index, offset in enumerate(("00:00:01", "00:00:03", "00:00:06")):
                frame_path = Path(directory) / f"frame-{index}.jpg"
                command = [
                    ffmpeg, "-loglevel", "error", "-ss", offset,
                    "-i", str(path), "-frames:v", "1", "-vf", "scale=768:-1",
                    "-y", str(frame_path),
                ]
                completed = subprocess.run(command, capture_output=True, check=False)
                if completed.returncode == 0 and frame_path.is_file():
                    encoded = base64.b64encode(frame_path.read_bytes()).decode("ascii")
                    frames.append(("image/jpeg", encoded))
        return frames

    def review_creative(
        self,
        media_path: str,
        ad_copy: str,
        cta: str,
        clearance_note: str,
    ) -> dict[str, Any] | None:
        """Check the supplied asset against its signed note using image/video frames."""
        if not self.enabled:
            return None
        cache_key = (media_path, clearance_note)
        if cache_key in self._creative_cache:
            return self._creative_cache[cache_key]
        images = self._media_images(Path(media_path))
        if not images:
            return None
        content: list[dict[str, Any]] = [{
            "type": "text",
            "text": (
                "Review this delivered ad asset for the explicit signed production requirement below. "
                "Do not infer unseen frames or treat copy as proof of a visual requirement. "
                "Return JSON with approved (boolean), observed_details (array of concise strings), "
                "and explanation (string). Mark approved false when the requirement is contradicted "
                "or cannot be verified from the supplied image/frame(s). "
                f"\nSigned requirement: {clearance_note}\nAd copy: {ad_copy}\nCTA: {cta}"
            ),
        }]
        content.extend({
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{encoded}"},
        } for mime, encoded in images)
        result = self._chat([{"role": "user", "content": content}])
        if not isinstance(result.get("approved"), bool):
            raise RuntimeError("Vision response omitted boolean 'approved'.")
        if not isinstance(result.get("observed_details"), list) or not isinstance(result.get("explanation"), str):
            raise RuntimeError("Vision response omitted observation details or explanation.")
        self._creative_cache[cache_key] = result
        return result
