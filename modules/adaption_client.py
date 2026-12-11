"""Official Adaption Labs Python SDK integration (https://docs.adaptionlabs.ai/).

All API calls use the official `adaption` package. When ADAPTION_API_KEY is missing or
unavailable, methods return structured error/status results without fabricating success.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from adaption import Adaption

from modules.config import get_secret


@dataclass
class AdaptionResult:
    """Structured result for Adaption platform operations."""

    success: bool
    message: str
    is_real_api: bool = True
    dataset_id: str | None = None
    status: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class AdaptionService:
    """Wrapper around the official `adaption.Adaption` SDK client."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = (api_key if api_key is not None else get_secret("ADAPTION_API_KEY")).strip()
        self._client: Adaption | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _get_client(self) -> Adaption:
        if not self.is_configured:
            raise ValueError(
                "ADAPTION_API_KEY is not configured. Add it to .env or Streamlit secrets, "
                "or use the Manual Adaption Dataset Upload workflow."
            )
        if self._client is None:
            self._client = Adaption(api_key=self.api_key)
        return self._client

    def test_connection(self) -> AdaptionResult:
        """Verify live connectivity by listing up to 1 dataset via `client.datasets.list`."""
        if not self.is_configured:
            return AdaptionResult(
                success=False,
                is_real_api=False,
                message="ADAPTION_API_KEY not found.",
                error="Missing ADAPTION_API_KEY",
            )
        try:
            client = self._get_client()
            page = client.datasets.list(limit=1)
            items = list(page)
            return AdaptionResult(
                success=True,
                is_real_api=True,
                message="Connected to Adaption Labs API.",
                data={"sample_dataset_count": len(items)},
            )
        except Exception as exc:
            return AdaptionResult(
                success=False,
                is_real_api=True,
                message=f"Adaption API connection failed: {exc}",
                error=str(exc),
            )

    def list_datasets(self, limit: int = 20) -> AdaptionResult:
        """List datasets in the user's Adaption workspace."""
        try:
            client = self._get_client()
            cursor = client.datasets.list(limit=limit)
            datasets = []
            for item in cursor:
                datasets.append(
                    {
                        "dataset_id": getattr(item, "dataset_id", getattr(item, "id", "")),
                        "name": getattr(item, "name", "Unnamed"),
                        "status": getattr(item, "status", "unknown"),
                        "row_count": getattr(item, "row_count", None),
                        "created_at": str(getattr(item, "created_at", "")),
                    }
                )
            return AdaptionResult(
                success=True,
                is_real_api=True,
                message=f"Retrieved {len(datasets)} dataset(s) from Adaption.",
                data={"datasets": datasets},
            )
        except Exception as exc:
            return AdaptionResult(
                success=False,
                is_real_api=self.is_configured,
                message=f"Failed to list Adaption datasets: {exc}",
                error=str(exc),
            )

    def upload_dataset(
        self,
        file_path: Path | str,
        name: str | None = None,
        prompt_col: str = "instruction",
        completion_col: str = "response",
    ) -> AdaptionResult:
        """Upload a local CSV/JSON/JSONL file using `client.datasets.upload_file`."""
        path_obj = Path(file_path)
        if not path_obj.exists():
            return AdaptionResult(
                success=False,
                is_real_api=False,
                message=f"File not found: {path_obj}",
                error="FileNotFoundError",
            )
        try:
            client = self._get_client()
            upload = client.datasets.upload_file(
                path=str(path_obj),
                name=name or path_obj.stem,
                column_mapping={"prompt": prompt_col, "completion": completion_col},
            )
            dataset_id = getattr(upload, "dataset_id", None)
            return AdaptionResult(
                success=True,
                is_real_api=True,
                dataset_id=dataset_id,
                status="uploaded",
                message=f"Dataset uploaded to Adaption (ID: {dataset_id}).",
                data={"dataset_id": dataset_id},
            )
        except Exception as exc:
            return AdaptionResult(
                success=False,
                is_real_api=self.is_configured,
                message=f"Upload to Adaption failed: {exc}",
                error=str(exc),
            )

    def _validate_dataset_id(self, dataset_id: str) -> AdaptionResult | None:
        cleaned = (dataset_id or "").strip()
        if not cleaned or cleaned.lower() == "manual-upload":
            return AdaptionResult(
                success=False,
                is_real_api=False,
                dataset_id=cleaned or None,
                message=(
                    "No valid Adaption Dataset ID provided. Upload a dataset in Section 2 "
                    "('Upload Original Dataset to Adaption') or select a real Dataset ID from 'List Workspace Datasets'."
                ),
                error="InvalidDatasetID",
            )
        return None

    def get_dataset_status(self, dataset_id: str) -> AdaptionResult:
        """Fetch live dataset status via `client.datasets.get_status` and `client.datasets.get`."""
        invalid = self._validate_dataset_id(dataset_id)
        if invalid is not None:
            return invalid
        try:
            client = self._get_client()
            status_resp = client.datasets.get_status(dataset_id)
            dataset_resp = client.datasets.get(dataset_id)
            status_val = getattr(status_resp, "status", getattr(dataset_resp, "status", "unknown"))
            row_count = getattr(status_resp, "row_count", getattr(dataset_resp, "row_count", None))
            eval_summary = getattr(dataset_resp, "evaluation_summary", None)
            return AdaptionResult(
                success=True,
                is_real_api=True,
                dataset_id=dataset_id,
                status=str(status_val),
                message=f"Dataset {dataset_id} status: {status_val}",
                data={
                    "dataset_id": dataset_id,
                    "status": str(status_val),
                    "row_count": row_count,
                    "name": getattr(dataset_resp, "name", ""),
                    "evaluation_summary": str(eval_summary) if eval_summary else None,
                },
            )
        except Exception as exc:
            return AdaptionResult(
                success=False,
                is_real_api=self.is_configured,
                dataset_id=dataset_id,
                message=f"Failed to fetch status for {dataset_id}: {exc}",
                error=str(exc),
            )

    def run_adaptation(
        self,
        dataset_id: str,
        prompt_col: str = "instruction",
        completion_col: str = "response",
        max_rows: int = 500,
    ) -> AdaptionResult:
        """Trigger Adaptive Data optimization using `client.datasets.adapt`."""
        invalid = self._validate_dataset_id(dataset_id)
        if invalid is not None:
            return invalid
        try:
            client = self._get_client()
            job = client.datasets.adapt(
                dataset_id,
                column_mapping={"prompt": prompt_col, "completion": completion_col},
                job_specification={"max_rows": max_rows},
                training_type="instruction_dataset",
            )
            return AdaptionResult(
                success=True,
                is_real_api=True,
                dataset_id=dataset_id,
                status="adapting",
                message=f"Adaptive Data job started for dataset {dataset_id}.",
                data={
                    "dataset_id": dataset_id,
                    "estimated_minutes": getattr(job, "estimated_minutes", None),
                    "job_id": getattr(job, "job_id", None),
                },
            )
        except Exception as exc:
            return AdaptionResult(
                success=False,
                is_real_api=self.is_configured,
                dataset_id=dataset_id,
                message=f"Failed to start Adaptive Data job: {exc}",
                error=str(exc),
            )

    def wait_and_download(
        self,
        dataset_id: str,
        output_path: Path | str,
        file_format: str = "jsonl",
        timeout: float = 600.0,
    ) -> AdaptionResult:
        """Wait for Adaption job completion and download the improved dataset."""
        invalid = self._validate_dataset_id(dataset_id)
        if invalid is not None:
            return invalid
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            client = self._get_client()
            status_resp = client.datasets.wait_for_completion(dataset_id, timeout=timeout)
            binary_resp = client.datasets.download(dataset_id, file_format=file_format)
            binary_resp.write_to_file(str(out))
            return AdaptionResult(
                success=True,
                is_real_api=True,
                dataset_id=dataset_id,
                status=str(getattr(status_resp, "status", "completed")),
                message=f"Downloaded improved dataset to {out.name}.",
                data={"output_path": str(out), "file_format": file_format},
            )
        except Exception as exc:
            return AdaptionResult(
                success=False,
                is_real_api=self.is_configured,
                dataset_id=dataset_id,
                message=f"Download failed for {dataset_id}: {exc}",
                error=str(exc),
            )

    def download_dataset(
        self,
        dataset_id: str,
        output_path: Path | str,
        file_format: str = "jsonl",
    ) -> AdaptionResult:
        """Download a completed Adaption dataset directly via `client.datasets.download`."""
        invalid = self._validate_dataset_id(dataset_id)
        if invalid is not None:
            return invalid
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            client = self._get_client()
            binary_resp = client.datasets.download(dataset_id, file_format=file_format)
            binary_resp.write_to_file(str(out))
            return AdaptionResult(
                success=True,
                is_real_api=True,
                dataset_id=dataset_id,
                status="downloaded",
                message=f"Downloaded dataset {dataset_id} to {out.name}.",
                data={"output_path": str(out), "file_format": file_format},
            )
        except Exception as exc:
            return AdaptionResult(
                success=False,
                is_real_api=self.is_configured,
                dataset_id=dataset_id,
                message=f"Download failed for {dataset_id}: {exc}",
                error=str(exc),
            )
