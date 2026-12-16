import json

from c5 import export_schema
from c5.scene import PosePatch, TypedAction, TypedReply


def test_committed_files_match_models():
    """web/src/types must match the models (run `python -m c5.export_schema`)."""
    for name, text in export_schema.render().items():
        committed = (export_schema.OUT_DIR / name).read_text(encoding="utf-8")
        assert committed == text, f"{name} is stale"


def test_export_writes_files(tmp_path):
    paths = export_schema.export(tmp_path)
    assert {p.name for p in paths} == {"c5.schema.json", "generated.ts"}
    schema = json.loads((tmp_path / "c5.schema.json").read_text())
    assert {"Room", "Scene", "TypedReply", "TypedAction", "PosePatch", "FeedbackRecord",
            "TurnLog"} <= set(
        schema["$defs"]
    )


def test_typescript_shape():
    ts = export_schema.build_ts(export_schema.build_schema())
    assert "export interface Box {" in ts
    assert 'op: "move" | "rotate" | "add" | "delete" | "swap" | "undo" | "nudge";' in ts
    assert "export interface TurnLog {" in ts
    assert "parsed: TypedReply | PosePatch | null;" in ts
    assert "export interface TypedReply {" in ts


def test_llm_facing_models_have_all_fields_required():
    """Strict structured outputs need every property listed in `required`."""
    schema = export_schema.build_schema()["$defs"]
    for model in (TypedReply, TypedAction, PosePatch):
        assert set(schema[model.__name__]["required"]) == set(model.model_fields)
