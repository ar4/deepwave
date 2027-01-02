"""Exercise qualification accounting with tiny pytest children, never Deepwave."""

import sys
from pathlib import Path

import pytest

from scripts import release_check as release


@pytest.mark.parametrize(
    ("body", "collect_only", "valid", "passed", "skipped"),
    [
        ('pytest.skip("unavailable reference")', False, False, 0, 1),
        ("assert True", False, True, 1, 0),
        ("assert False", False, False, 0, 0),
        ('pytest.skip("unavailable reference")', True, True, 0, 0),
    ],
)
def test_stage_requires_executed_tests(
    tmp_path, body, collect_only, valid, passed, skipped
):
    """Collection may plan skipped tests; execution needs a real passing test."""
    child = tmp_path / "test_child.py"
    child.write_text(
        f"import pytest\n\ndef test_case():\n    {body}\n", encoding="utf-8"
    )
    result = release._pytest(
        sys.executable,
        (str(child), "--confcutdir", str(tmp_path)),
        tmp_path,
        "stage",
        collect_only=collect_only,
        extra_env={"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
    )
    assert result["valid"] is valid
    assert result["selected"] == 1
    assert result["passed"] == passed
    assert result["skipped"] == skipped


def test_stage_reports_optional_skip_with_executed_test(tmp_path):
    """An optional reference skip remains visible without invalidating real work."""
    child = tmp_path / "test_mixed.py"
    child.write_text(
        'import pytest\n\ndef test_optional():\n    pytest.skip("optional")\n'
        "\ndef test_executed():\n    assert 2 + 2 == 4\n",
        encoding="utf-8",
    )
    result = release._pytest(
        sys.executable,
        (str(child), "--confcutdir", str(tmp_path)),
        tmp_path,
        "stage",
        extra_env={"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
    )
    assert result["valid"]
    assert result["passed"] == result["skipped"] == 1


def test_stage_cannot_reuse_a_previous_success_report(tmp_path):
    """A successful help-only child supplies no evidence of test execution."""
    child = tmp_path / "test_child.py"
    child.write_text("def test_case():\n    assert True\n", encoding="utf-8")
    args = (str(child), "--confcutdir", str(tmp_path))
    env = {"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    first = release._pytest(sys.executable, args, tmp_path, "stage", extra_env=env)
    assert first["valid"]
    second = release._pytest(
        sys.executable, (*args, "--help"), tmp_path, "stage", extra_env=env
    )
    assert second["exit_code"] == 0
    assert not second["valid"]
    assert second["selected"] is None


def test_relative_output_is_resolved_before_changing_child_directory(
    tmp_path, monkeypatch
):
    """An invocation outside the checkout keeps its logs and report together."""
    monkeypatch.chdir(tmp_path)
    out = Path("results")
    out.mkdir()
    child = tmp_path / "test_child.py"
    child.write_text("def test_case():\n    assert True\n", encoding="utf-8")
    result = release._pytest(
        sys.executable,
        (str(child), "--confcutdir", str(tmp_path)),
        out,
        "stage",
        extra_env={"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
    )
    assert result["valid"]
    assert result["passed"] == 1
    assert (out / "stage.json").is_file()
    assert Path(result["log"]).is_absolute()


def test_stage_enforces_warnings_as_errors_and_ascii_locale(tmp_path):
    """Release pytest stages fail on unexpected warnings and run under LC_ALL=C."""
    warn_child = tmp_path / "test_warn.py"
    warn_child.write_text(
        "import warnings\n\n"
        "def test_emits_warning():\n"
        "    warnings.warn('should fail under -W error', UserWarning, stacklevel=1)\n",
        encoding="utf-8",
    )
    warn_res = release._pytest(
        sys.executable,
        (str(warn_child), "--confcutdir", str(tmp_path)),
        tmp_path,
        "warn_stage",
        extra_env={"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
    )
    assert not warn_res["valid"]
    assert warn_res["failed"] == 1

    locale_child = tmp_path / "test_locale.py"
    locale_child.write_text(
        "import os\n\n"
        "def test_ascii_env():\n"
        "    assert os.environ.get('LC_ALL') == 'C'\n"
        "    assert os.environ.get('PYTHONUTF8') == '0'\n"
        "    assert os.environ.get('PYTHONCOERCECLOCALE') == '0'\n",
        encoding="utf-8",
    )
    locale_res = release._pytest(
        sys.executable,
        (str(locale_child), "--confcutdir", str(tmp_path)),
        tmp_path,
        "locale_stage",
        extra_env={"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
    )
    assert locale_res["valid"]
    assert locale_res["passed"] == 1


def test_metadata_fatbin_and_wheel_size_guards(tmp_path):
    """Static metadata, fatbin compression, and wheel size gates fail closed."""
    (tmp_path / "src" / "deepwave").mkdir(parents=True)
    (tmp_path / "src" / "deepwave" / "_version.py").write_text(
        '__version__ = "1.2.3"\n', encoding="utf-8"
    )
    (tmp_path / "CITATION.cff").write_text("version: 1.2.3\n", encoding="utf-8")
    (tmp_path / "CMakeLists.txt").write_text(
        "# compress-all in a comment is allowed\nproject(deepwave)\n",
        encoding="utf-8",
    )

    ok_ver, _ = release._check_version_consistency("1.2.3", tmp_path)
    bad_ver, _ = release._check_version_consistency("0.0.0", tmp_path)
    assert ok_ver
    assert not bad_ver

    ok_fatbin, _ = release._check_no_fatbin_compression(tmp_path)
    assert ok_fatbin
    (tmp_path / "CMakeLists.txt").write_text(
        "set(FLAGS -Xfatbin=-compress-all)\n", encoding="utf-8"
    )
    bad_fatbin, _ = release._check_no_fatbin_compression(tmp_path)
    assert not bad_fatbin

    wheel = tmp_path / "dummy.whl"
    wheel.write_bytes(b"0" * 128)
    ok_sz, _ = release._check_wheel_size(wheel, budget_bytes=256)
    bad_sz, _ = release._check_wheel_size(wheel, budget_bytes=64)
    assert ok_sz
    assert not bad_sz
