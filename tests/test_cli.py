from __future__ import annotations

import json
from pathlib import Path

import pytest

from token_calculate.cli import main


@pytest.mark.unit
def test_cli_models_dry_run_status_and_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "cli.db"
    payload_path = tmp_path / "payload.json"
    receipt_path = tmp_path / "receipt.md"
    payload_path.write_text(
        json.dumps(
            {
                "model": "o3-mini",
                "messages": [
                    {"role": "system", "content": "Be strict"},
                    {"role": "user", "content": "Check tokens"},
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("TC_DB_PATH", str(db_path))

    assert main(["models"]) == 0
    models_out = capsys.readouterr().out
    assert "o3-mini" in models_out

    assert main(["dry-run", "--file", str(payload_path), "--session", "cli-test"]) == 0
    dry_out = capsys.readouterr().out
    assert "DRY-RUN FLIGHT REPORT" in dry_out
    assert "What-If Matrix" in dry_out

    assert main(["status", "--session", "cli-test"]) == 0
    status_out = capsys.readouterr().out
    assert "FLIGHT COMPUTER STATUS [cli-test]" in status_out

    assert (
        main(
            [
                "receipt",
                "--session",
                "cli-test",
                "--format",
                "markdown",
                "--out",
                str(receipt_path),
            ]
        )
        == 0
    )
    assert receipt_path.exists()
    assert "Token Calculate — Session Receipt" in receipt_path.read_text(encoding="utf-8")
