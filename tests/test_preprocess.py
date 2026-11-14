import pytest

from deep_mermaid.config import DatasetSpec
from deep_mermaid.data.preprocess import (
    build_examples,
    dedupe,
    example_id,
    filter_by_type,
    normalize_code,
    normalize_text,
)

SPEC = DatasetSpec(name="test/ds", text_field="prompt", code_field="output")

MINDMAP = "mindmap\n  root((Project))\n    Planning\n      Goals\n    Execution"


def test_fence_unwrapping():
    assert normalize_code("```mermaid\ngraph TD\n  A-->B\n```") == "graph TD\n  A-->B"
    assert normalize_code("```\ngraph TD\n  A-->B\n```\n") == "graph TD\n  A-->B"
    assert normalize_code("graph TD\n  A-->B") == "graph TD\n  A-->B"


def test_crlf_and_trailing_whitespace():
    assert normalize_code("graph TD\r\n  A-->B  \r\n\r\n") == "graph TD\n  A-->B"
    assert normalize_code("graph TD\r  A-->B") == "graph TD\n  A-->B"


def test_indentation_is_kept():
    noisy = "\n\n" + "\n".join(line + "   " for line in MINDMAP.split("\n")) + "\n\n"
    assert normalize_code(noisy) == MINDMAP


def test_strip_init_directives_flag():
    code = "%%{init: {'theme': 'dark'}}%%\ngraph TD\n  A-->B"
    assert normalize_code(code) == code
    assert normalize_code(code, strip_init_directives=True) == "graph TD\n  A-->B"


def test_normalize_text():
    assert normalize_text("  Draw   a\n flowchart  ") == "Draw a flowchart"


def test_build_examples_types_ids_and_drops():
    rows = [
        {"prompt": "Seq please", "output": "sequenceDiagram;\n  A->>B: hi"},
        {"prompt": "  ", "output": "graph TD\n A-->B"},          # empty text
        {"prompt": "Empty code", "output": "\n\n"},               # empty code
        {"prompt": "Use case", "output": "usecase\n  actor U"},
    ]
    drops = {}
    exs = build_examples(rows, SPEC, drops=drops)
    assert [e["diagram_type"] for e in exs] == ["sequenceDiagram", "other:usecase"]
    assert all(e["source"] == "test/ds" for e in exs)
    assert drops == {"build/empty_text": 1, "build/empty_code": 1}
    assert exs[0]["id"] == example_id("test/ds", "Seq please", "sequenceDiagram;\n  A->>B: hi")
    assert len(exs[0]["id"]) == 12


def test_misnamed_column_raises():
    bad = DatasetSpec(name="test/ds", text_field="promt", code_field="output")
    with pytest.raises(KeyError, match="text_field 'promt' not found"):
        build_examples([{"prompt": "x", "output": "graph TD"}], bad)
    bad_type = DatasetSpec(name="test/ds", text_field="prompt", code_field="output", type_field="kind")
    with pytest.raises(KeyError, match="type_field 'kind'"):
        build_examples([{"prompt": "x", "output": "graph TD"}], bad_type)


def test_type_field_overrides_inference():
    spec = DatasetSpec(name="x", text_field="t", code_field="c", type_field="kind")
    (ex,) = build_examples([{"t": "a", "c": "graph TD\n A-->B", "kind": "custom"}], spec)
    assert ex["diagram_type"] == "custom"


def test_example_id_is_stable():
    # Fixed value: changing the hash recipe would silently change every split id.
    assert example_id("src", "text", "code") == example_id("src", "text", "code")
    assert example_id("src", "text", "code") != example_id("src", "text", "code2")
    assert example_id("src", "text", "code") == "a3b79a76698e"


def _ex(t, text="t", code="c"):
    return {"id": text + code, "text": text, "code": code, "diagram_type": t, "source": "s"}


def test_filter_by_type():
    exs = [_ex("flowchart"), _ex("pie"), _ex("other:usecase"), _ex("gantt")]
    drops = {}
    kept = filter_by_type(exs, ["flowchart", "gantt", "pie"], ["pie"], drops)
    assert [e["diagram_type"] for e in kept] == ["flowchart", "gantt"]
    assert drops == {"type_filter/pie": 1, "type_filter/other:usecase": 1}
    assert len(filter_by_type(exs, None, [])) == 4


def test_dedupe_first_wins():
    exs = [_ex("a", "x", "1"), _ex("b", "x", "1"), _ex("a", "x", "2")]
    drops = {}
    out = dedupe(exs, drops)
    assert [e["diagram_type"] for e in out] == ["a", "a"]
    assert drops == {"dedupe/duplicate": 1}
