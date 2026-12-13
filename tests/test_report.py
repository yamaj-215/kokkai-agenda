"""分析の報告（report.py）のテスト。

実際の出力（reports/*/）から作り直した報告が、コミット済みの reports/report.md と
同じかを確かめる。ほかに、雛形に統計の数字が直書きされていないこと、出力が欠けた
ときや判断が変わったときに理由を言って止まることを確かめる。
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from kokkai_agenda import report as rp

ROOT = rp.ROOT

# 雛形に直接書いてよい数字の規則（report.py の冒頭と同じ）。
# 上から順に消していき、最後に数字が残れば直書きとみなす。
DIGIT_RULES: list[tuple[str, re.Pattern]] = [
    ("注釈", re.compile(r"\{#.*?#\}", re.S)),
    ("埋め込み", re.compile(r"\{\{\s*[A-Za-z0-9_]+\s*\}\}")),
    ("条件", re.compile(r"\{%.*?%\}")),
    ("コードの塊", re.compile(r"^```.*?^```", re.S | re.M)),
    ("コード", re.compile(r"`[^`\n]+`")),
    ("数式の塊", re.compile(r"^\$\$.*?^\$\$", re.S | re.M)),
    ("数式", re.compile(r"\$[^$\n]+\$")),
    ("リンクの行き先", re.compile(r"\]\([^)\s]+\)")),
    ("モデルの名前", re.compile(r"Claude Opus 5\.5")),
    ("日付", re.compile(r"(?:19|20)\d{2}-\d{2}-\d{2}")),
    ("年", re.compile(r"(?:19|20)\d{2}(?=年|-|〜|/)")),
    ("月", re.compile(r"(?<!\d)\d{1,2}(?=月)")),
    ("節と章", re.compile(r"(?<![\d.])\d+(?:\.\d+)?(?=節|章)")),
    ("問いの番号", re.compile(r"RQ[1-4]")),
    ("順番", re.compile(r"(?<!\d)[12](?=組目|回目)")),
    ("判定の符号", re.compile(r"判定[012](?:と[012])?")),
    ("単位", re.compile(r"1,000件あたり")),
]
DIGITS = re.compile(r"[0-9０-９]")


def strip_allowed(text: str) -> str:
    for _, pat in DIGIT_RULES:
        text = pat.sub("", text)
    return text


@pytest.fixture(scope="module")
def built() -> str:
    return rp.build(ROOT, rp.TEMPLATE)


def test_report_matches_committed(built):
    committed = (ROOT / rp.OUT_REL).read_bytes().replace(b"\r\n", b"\n")
    assert built.encode("utf-8") == committed, (
        "reports/report.md が出力と合っていない。"
        "python -m kokkai_agenda.report で作り直す"
    )


def test_build_is_deterministic(built):
    assert rp.build(ROOT, rp.TEMPLATE) == built


def test_template_has_no_hardcoded_numbers():
    template = rp.TEMPLATE.read_text(encoding="utf-8")
    rest = strip_allowed(template)
    found = []
    for i, line in enumerate(rest.split("\n"), start=1):
        if DIGITS.search(line):
            found.append(f"{i}: {line.strip()[:60]}")
    assert not found, "雛形に数字が直書きされている:\n" + "\n".join(found)


def test_digit_rules_catch_statistics():
    # 規則がゆるすぎないことを、作り物の文で確かめる。
    for bad in (
        "要約値は1.16件だった。",
        "区間は0.22〜2.11である。",
        "52論点のうち22論点",
        "p = 0.655",
        "1,116件のショック",
        "2016件の発言",
        "目安は0.85以上",
    ):
        assert DIGITS.search(strip_allowed(bad)), bad
    for ok in (
        "2016年以降",
        "2016-01-04の週",
        "分析計画11節と設計資料8章、5.6節",
        "RQ4 と 1組目、2回目",
        "判定2と1を正例",
        "発言1,000件あたり{{b_sum}}件",
        "[計画](analysis_plan.md#5-主張)",
        "`A = log((V + 1) / T)`",
        "3月と8月",
    ):
        assert not DIGITS.search(strip_allowed(ok)), ok


def test_every_placeholder_is_filled(built):
    assert "{{" not in built and "{%" not in built and "{#" not in built


def test_report_wording(built):
    # AI やモデルへの言及は、2組目の判定の方法の1か所だけ。
    assert built.count("Claude") == 1
    assert built.count("claude-opus-5-5") == 1
    for word in (
        "Fable",
        "Sonnet",
        "Generated",
        "Co-Authored",
        "包括的",
        "強力な",
        "シームレス",
        "することができます",
        "以下に示します",
    ):
        assert word not in built, word
    assert "**" not in built
    # 段階Aは規則を満たさなかったので、その主張の文を書かない。
    assert "注目が先に動く傾向がある」とは書かない" in built
    assert not re.search(r"注目が先に動く傾向がある(?!」|、とは)", built)
    # 段階Bは注目だけの効果ではないと書く。
    assert "注目だけの効果ではない" in built


def test_topic_names_follow_config(built):
    names = rp.topic_names(rp.Inputs(ROOT))
    for tid in ("ai", "bullying", "birthrate", "nk_missiles", "abduction"):
        assert names[tid] in built


def test_section_order(built):
    heads = [line for line in built.split("\n") if line.startswith("## ")]
    keys = ["問い", "データ", "測定と妥当性", "識別", "結果", "頑健性", "限界", "結論"]
    pos = [
        next(i for i, h in enumerate(heads) if h.startswith("## " + k)) for k in keys
    ]
    assert pos == sorted(pos)
    # 主分析の係数の図を1枚目に置く。
    images = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", built)
    assert images[0] == "main/main_coefs.png"


# ---------------------------------------------------------------- 止まること


def _copy_inputs(dst: Path) -> None:
    for rel in rp.INPUTS:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dst / rel)
    for rel in ("main/main_coefs.png", "robustness/spec_curve.png"):
        shutil.copyfile(ROOT / "reports" / rel, dst / "reports" / rel)
    shutil.copyfile(
        ROOT / "reports/robustness/placebo.png", dst / "reports/robustness/placebo.png"
    )


def test_copied_inputs_build_same(tmp_path, built):
    _copy_inputs(tmp_path)
    assert rp.build(tmp_path, rp.TEMPLATE) == built


def test_missing_output_stops_with_reason(tmp_path):
    _copy_inputs(tmp_path)
    (tmp_path / "reports/rq1/summary.json").unlink()
    (tmp_path / "reports/cases/summary.json").unlink()
    with pytest.raises(rp.ReportInputError) as e:
        rp.build(tmp_path, rp.TEMPLATE)
    msg = str(e.value)
    assert "reports/rq1/summary.json" in msg and "kokkai_agenda.rq1" in msg
    assert "reports/cases/summary.json" in msg and "kokkai_agenda.cases" in msg


def test_missing_key_stops_with_reason(tmp_path):
    _copy_inputs(tmp_path)
    p = tmp_path / "reports/main/summary.json"
    s = json.loads(p.read_text(encoding="utf-8"))
    del s["stage_c"]
    p.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(rp.ReportInputError, match="stage_c"):
        rp.build(tmp_path, rp.TEMPLATE)


def test_missing_figure_stops(tmp_path):
    _copy_inputs(tmp_path)
    (tmp_path / "reports/robustness/placebo.png").unlink()
    with pytest.raises(rp.ReportInputError, match="placebo.png"):
        rp.build(tmp_path, rp.TEMPLATE)


def test_changed_verdict_stops(tmp_path):
    _copy_inputs(tmp_path)
    p = tmp_path / "reports/main/summary.json"
    s = json.loads(p.read_text(encoding="utf-8"))
    s["stage_b"]["verdict"] = "not_confirmed"
    p.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(rp.ReportClaimError, match="段階Bを満たした"):
        rp.build(tmp_path, rp.TEMPLATE)


def test_stability_result_is_filled_when_present(tmp_path):
    _copy_inputs(tmp_path)
    p = tmp_path / "reports/validity/summary.json"
    s = json.loads(p.read_text(encoding="utf-8"))
    s["stability_a"] = {
        "status": "done",
        "n_planned": 50,
        "n_round2": 50,
        "kappa_3": 0.812,
        "kappa_2_vs_rest": 0.8,
        "kappa_21_vs_0": 0.9,
    }
    p.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    text = rp.build(tmp_path, rp.TEMPLATE)
    assert "50件を判定し直した。1回目との一致はκで0.81（三段階）" in text
    assert "2回目の判定をまだ行っておらず" not in text


# ---------------------------------------------------------------- 雛形の処理


def test_render_conditionals_and_missing_names():
    tmpl = "a {{x}}\n{% if f %}\nyes {{y}}\n{% else %}\nno\n{% endif %}\n{# c #}\nz\n"
    assert rp.render(tmpl, {"x": "1", "f": True, "y": "2"}) == "a 1\nyes 2\nz\n"
    assert rp.render(tmpl, {"x": "1", "f": False}) == "a 1\nno\nz\n"
    with pytest.raises(rp.ReportInputError, match="x"):
        rp.render("{{x}}", {})
    with pytest.raises(ValueError):
        rp.render("{% if f %}\n", {"f": True})


def test_cli_check(tmp_path, built):
    out = tmp_path / "report.md"
    out.write_text(built, encoding="utf-8", newline="\n")
    assert rp.main(["--check", "--out", str(out)]) == 0
    out.write_text(built + "x\n", encoding="utf-8", newline="\n")
    assert rp.main(["--check", "--out", str(out)]) == 1
