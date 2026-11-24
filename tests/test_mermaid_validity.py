import shutil
from pathlib import Path

import pytest

from deep_mermaid.eval.mermaid_validity import ValidatorError, check_validator, validate_mermaid

VALIDATOR_DIR = Path(__file__).resolve().parents[1] / "tools" / "mermaid_validator"


def _validator_missing() -> str | None:
    try:
        check_validator(VALIDATOR_DIR)
    except ValidatorError as e:
        return str(e)
    return None


needs_node = pytest.mark.skipif(_validator_missing() is not None,
                                reason=f"validator unavailable: {_validator_missing()}")

VALID = {
    "flowchart": "flowchart TD\n    A[Start] --> B{Ok?}\n    B -->|yes| C[Done]",
    "graph": "graph LR\n    A --> B\n    B --> C",
    "sequence": "sequenceDiagram\n    Alice->>Bob: Hello\n    Bob-->>Alice: Hi",
    "class": "classDiagram\n    class Animal {\n        +String name\n        +eat()\n    }\n    Animal <|-- Dog",
    "er": "erDiagram\n    CUSTOMER ||--o{ ORDER : places\n    ORDER {\n        string id PK\n    }",
    "state": "stateDiagram\n    [*] --> Idle\n    Idle --> Busy : start\n    Busy --> [*]",
    "state-v2": "stateDiagram-v2\n    [*] --> Still\n    Still --> Moving\n    Moving --> [*]",
    "gantt": ("gantt\n    title Plan\n    dateFormat YYYY-MM-DD\n    section A\n"
              "    Task one :a1, 2026-01-01, 3d\n    Task two :after a1, 2d"),
    "mindmap": "mindmap\n  root((Project))\n    Goals\n      Ship\n    Risks",
    # needs globalThis.Option in validate.mjs (box colors are parsed with `new Option()`)
    "sequence-box": "sequenceDiagram\n    box Shop\n        participant A as App\n    end\n    A->>B: Hi",
}

DETECTED = {"flowchart": "flowchart-v2", "sequence": "sequence", "class": "classDiagram", "er": "er",
            "state-v2": "stateDiagram", "gantt": "gantt", "mindmap": "mindmap"}

INVALID = {
    "dangling arrow": "graph TD\n    A -->",
    "capital Class": "classDiagram\n    Class Hotel {\n        +String name\n    }",
    "erDiagram;": "erDiagram;\n    CUSTOMER ||--o{ ORDER : places",
    "plain english": "This is a description of a flowchart, not a diagram.",
    "empty": "",
}


@pytest.mark.node
@needs_node
@pytest.mark.parametrize("name", list(VALID))
def test_valid_snippets(name):
    (r,) = validate_mermaid([VALID[name]], VALIDATOR_DIR)
    assert r.valid, f"{name}: {r.error}"
    assert r.error is None
    if name in DETECTED:
        assert r.detected_type == DETECTED[name]


@pytest.mark.node
@needs_node
@pytest.mark.parametrize("name", list(INVALID))
def test_invalid_snippets(name):
    (r,) = validate_mermaid([INVALID[name]], VALIDATOR_DIR)
    assert not r.valid
    assert r.error and "\n" not in r.error
    assert r.detected_type is None


@pytest.mark.node
@needs_node
def test_mixed_batch_keeps_order():
    codes, expected = [], []
    for i in range(20):
        if i % 3 == 0:
            codes.append(INVALID["dangling arrow"])
            expected.append(False)
        else:
            codes.append(list(VALID.values())[i % len(VALID)])
            expected.append(True)
    assert [r.valid for r in validate_mermaid(codes, VALIDATOR_DIR)] == expected


def test_empty_list_starts_no_process(monkeypatch):
    monkeypatch.setattr("subprocess.run", lambda *a, **k: pytest.fail("should not start node"))
    assert validate_mermaid([], "does/not/exist") == []


def test_missing_dir_raises_clear_error(tmp_path):
    with pytest.raises(ValidatorError, match="validator not found"):
        validate_mermaid(["graph TD\n A --> B"], tmp_path / "nope")


def test_missing_node_modules_raises_clear_error(tmp_path):
    (tmp_path / "validate.mjs").write_text("")
    if shutil.which("node") is None:
        pytest.skip("node not installed")
    with pytest.raises(ValidatorError, match="npm ci"):
        validate_mermaid(["graph TD\n A --> B"], tmp_path)
