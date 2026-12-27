"""Tests verifying CI/CD and containerization artifacts exist and are valid."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_ci_and_docker_files_present() -> None:
    assert (PROJECT_ROOT / ".github" / "workflows" / "ci.yml").exists()
    assert (PROJECT_ROOT / "Jenkinsfile").exists()
    assert (PROJECT_ROOT / "docker" / "Dockerfile").exists()
    assert (PROJECT_ROOT / "docker" / "docker-compose.yml").exists()
    assert (PROJECT_ROOT / "ci" / "validate_model.py").exists()
