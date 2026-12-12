"""Tests of scripts/rename/voxstrata.py, the slidesim to voxstrata rename.

Run: uvx --with numpy --with matplotlib pytest -q scripts/tests/test_rename_voxstrata.py
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "rename" / "voxstrata.py"

_spec = importlib.util.spec_from_file_location("voxstrata_rename", SCRIPT)
assert _spec is not None and _spec.loader is not None
rename = importlib.util.module_from_spec(_spec)
sys.modules["voxstrata_rename"] = rename
_spec.loader.exec_module(rename)

SAMPLES = [
    "SLIDESIM_THREADS slidesim run Slidesim",
    "slidesim-viewer slidesim_alloc @slidesim/viewer slidesim.wasm",
    "https://matthiaskoenig.github.io/slidesim/",
    '"result/2" "result/3" result-2-run.schema.json contracts.md#result3',
    "use contracts::{RESULT_3_CONTRACT, Result3Meta};",
    "mod result3;",
    "/data/slidesim/performance/target/release/slidesim",
    "slide slides whole-slide slideviz",
    '"written by slidesim" // voxstrata-rename: keep',
]


def test_the_name_is_renamed_in_its_three_cases():
    assert (
        rename.rename_text("SLIDESIM_THREADS slidesim run Slidesim")
        == "VOXSTRATA_THREADS voxstrata run Voxstrata"
    )


def test_compound_names_are_renamed():
    for old in [
        "slidesim-viewer",
        "slidesim_alloc",
        "@slidesim/viewer",
        "slidesim.wasm",
        "matthiaskoenig.github.io/slidesim/",
    ]:
        assert rename.rename_text(old) == old.replace("slidesim", "voxstrata")


def test_formats_and_anchors_move():
    assert rename.rename_text('"result/2"') == '"result/4"'
    assert rename.rename_text('"result/3"') == '"result/5"'
    assert rename.rename_text("result-2-run.schema.json") == "result-4-run.schema.json"
    assert rename.rename_text("result-3.schema.json") == "result-5.schema.json"
    assert rename.rename_text("contracts.md#result2") == "contracts.md#result4"
    assert rename.rename_text("contracts.md#result3") == "contracts.md#result5"
    assert rename.rename_text('"result/1"') == '"result/1"'


def test_voxel_identifiers_move():
    assert (
        rename.rename_text("use contracts::{RESULT_3_CONTRACT, Result3Meta};")
        == "use contracts::{RESULT_VOXEL_CONTRACT, VoxelResultMeta};"
    )
    assert rename.rename_text("mod result3;") == "mod result_voxel;"
    assert rename.rename_text("result3::x") == "result_voxel::x"
    assert rename.rename_text("src/result3.rs") == "src/result_voxel.rs"
    assert rename.rename_text("schema_result3()") == "schema_result_voxel()"
    assert rename.rename_text("let result3 = 1") == "let result_voxel = 1"


def test_records_and_slide_words_and_kept_lines_stay():
    for same in [
        "/data/slidesim/performance/target/release/slidesim",
        "/work/slidesim/x slidesim-work/y",
        "/lustre/biologie/koenigmx/slidesim/run",
        "/datam2/workspaces/slidesim-remote/remote-check.sh",
        "/datam2/worktrees/slidesim-split",
        "slide slides whole-slide slideviz",
        '"written by slidesim" // voxstrata-rename: keep',
    ]:
        assert rename.rename_text(same) == same
    assert rename.rename_text(
        "a slidesim run\nkeep slidesim # voxstrata-rename: keep\nslidesim\n"
    ) == ("a voxstrata run\nkeep slidesim # voxstrata-rename: keep\nvoxstrata\n")
    assert rename.rename_text("myslidesim slidesimx 3slidesim") == (
        "myslidesim slidesimx 3slidesim"
    )


def test_it_is_idempotent():
    text = "\n".join(SAMPLES)
    once = rename.rename_text(text)
    assert once != text
    assert rename.rename_text(once) == once


def test_skipped_paths():
    for path in [
        "docs/superpowers/specs/x.md",
        "docs/results/a/raw/b.json",
        "docs/results/a.md",
        "Cargo.lock",
        "wasm/js/package-lock.json",
        "schemas/result-2.schema.json",
        "scripts/rename/voxstrata.py",
        "scripts/tests/test_rename_voxstrata.py",
        "scripts/tests/test_rename_cross.py",
        "LICENSE",
    ]:
        assert rename.is_skipped(path), path
    for path in ["docs/resultsx/a.md", "crates/voxel/src/lib.rs"]:
        assert not rename.is_skipped(path), path


def _run(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def test_check_reports_and_fails(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "a.txt").write_text("fine\nrun slidesim now\n", encoding="utf-8")
    (tmp_path / "slidesim.md").write_text("fine\n", encoding="utf-8")
    (tmp_path / "bin.dat").write_bytes(b"\0slidesim")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)

    checked = _run(tmp_path, "--check")
    assert checked.returncode == 1
    assert "a.txt:2:" in checked.stdout
    assert "slidesim.md" in checked.stdout
    assert "bin.dat" not in checked.stdout
    assert (tmp_path / "a.txt").read_text(encoding="utf-8").count("slidesim") == 1

    # the file path is not renamed by the script (a git mv does that), so only
    # the content check is expected to pass after a rewrite of a.txt alone
    rewritten = _run(tmp_path, "a.txt")
    assert rewritten.returncode == 0
    assert "voxstrata" in (tmp_path / "a.txt").read_text(encoding="utf-8")
    assert (tmp_path / "bin.dat").read_bytes() == b"\0slidesim"

    subprocess.run(
        ["git", "mv", "slidesim.md", "voxstrata.md"], cwd=tmp_path, check=True
    )
    assert _run(tmp_path, "--check").returncode == 0
    assert _run(tmp_path).returncode == 0


def test_a_name_after_a_regex_escape_is_renamed():
    line = '    (re.compile(r"\\bslidesim_parallel(?:_with_env)?\\("), "1"),'
    assert rename.rename_text(line) == line.replace("slidesim", "voxstrata")
    assert rename.rename_text(r"\Bslidesim") == r"\Bvoxstrata"
    assert rename.rename_text("bslidesim") == "bslidesim"


def test_format_rules_need_word_boundaries():
    for same in ["result/3d", "result/2x", "myresult/2", "result-2x", "x#result3d"]:
        assert rename.rename_text(same) == same
    assert rename.rename_text("(result/2)") == "(result/4)"
    assert rename.rename_text("#result3") == "#result5"
    assert rename.rename_text("a.md#result2.") == "a.md#result4."


def test_result3_moves_inside_identifiers():
    assert (
        rename.rename_text("fn a_result3_store_opens()")
        == "fn a_result_voxel_store_opens()"
    )
    for same in ["RESULT_3D", "3D", "result3d", "result30"]:
        assert rename.rename_text(same) == same


def test_explicit_paths_are_normalised_and_checked(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "docs" / "results").mkdir(parents=True)
    (tmp_path / "docs" / "results" / "a.md").write_text("slidesim\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "slidesim_x.txt").write_text("slidesim\n", encoding="utf-8")
    (tmp_path / "b.bin").write_bytes(b"\0")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)

    inside = _run(tmp_path / "sub", "--check", "slidesim_x.txt", "../docs/results/a.md")
    assert inside.returncode == 1
    assert "sub/slidesim_x.txt:1:" in inside.stdout
    assert "sub/slidesim_x.txt: path contains slidesim" in inside.stdout
    assert "docs/results" not in inside.stdout

    counted = _run(tmp_path, "--check")
    assert "skipped 1 binary or non-UTF-8 files" in counted.stdout


def test_a_cited_record_path_keeps_its_name():
    for same in [
        "(`docs/superpowers/specs/2026-11-25-slidesim-m2-perfusion-design.md`, item 6).",
        "see docs/results/2026-11-slidesim-run/result-2.json and",
        "[run](docs/results/a-slidesim.md#result2)",
    ]:
        assert rename.rename_text(same) == same
    assert (
        rename.rename_text("docs/results/a-slidesim.md) slidesim")
        == "docs/results/a-slidesim.md) voxstrata"
    )
    assert (
        rename.rename_text("`docs/superpowers/x-slidesim.md` slidesim result/2")
        == "`docs/superpowers/x-slidesim.md` voxstrata result/4"
    )
    assert rename.rename_text("mydocs/results/slidesim") == "mydocs/results/voxstrata"
    for stop in [",", ";", "]", ">", "}"]:
        assert (
            rename.rename_text(f"docs/results/x.md{stop}slidesim")
            == f"docs/results/x.md{stop}voxstrata"
        ), stop


def test_escaped_formats_move():
    assert rename.rename_text(r"toThrow(/result\/2/)") == r"toThrow(/result\/4/)"
    assert (
        rename.rename_text(r"/a result\/3 store of the voxel engine, not result\/2$/")
        == r"/a result\/5 store of the voxel engine, not result\/4$/"
    )
    assert rename.rename_text(r"'result\\/2'") == r"'result\\/4'"
    for same in [r"result\/1", r"result\/3d", r"myresult\/2", r"result\\\/2"]:
        assert rename.rename_text(same) == same


def test_records_anchors_move_and_nothing_else(tmp_path):
    record = "in [Contracts](../contracts.md#result2) and #result3, slidesim result/2\n"
    assert rename.rename_anchors(record) == (
        "in [Contracts](../contracts.md#result4) and #result5, slidesim result/2\n"
    )
    kept = "../contracts.md#result2 voxstrata-rename: keep\n"
    assert rename.rename_anchors(kept) == kept
    assert rename.takes_anchors("docs/results/a.md")
    for path in ["docs/superpowers/plans/a.md", "schemas/result-2.schema.json", "a.md"]:
        assert not rename.takes_anchors(path), path

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "docs" / "results").mkdir(parents=True)
    (tmp_path / "docs" / "superpowers").mkdir(parents=True)
    (tmp_path / "docs" / "results" / "a-slidesim.md").write_text(
        record, encoding="utf-8"
    )
    plan = "`#result2` to `#result4`, slidesim\n"
    (tmp_path / "docs" / "superpowers" / "p.md").write_text(plan, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)

    checked = _run(tmp_path, "--check")
    assert checked.returncode == 1
    assert "docs/results/a-slidesim.md:1:" in checked.stdout
    assert "path contains slidesim" not in checked.stdout
    assert "superpowers" not in checked.stdout

    assert _run(tmp_path).returncode == 0
    assert (tmp_path / "docs" / "results" / "a-slidesim.md").read_text(
        encoding="utf-8"
    ) == rename.rename_anchors(record)
    assert (tmp_path / "docs" / "superpowers" / "p.md").read_text(
        encoding="utf-8"
    ) == plan
    assert _run(tmp_path, "--check").returncode == 0
