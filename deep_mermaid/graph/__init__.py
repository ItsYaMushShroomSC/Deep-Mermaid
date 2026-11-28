"""Typed graphs for the structure-aware model: schema, extraction, rendering, canonical order."""

from deep_mermaid.graph.canonical import RenameResult, canonical_order, canonicalize, canonicalize_ids
from deep_mermaid.graph.extract import SUPPORTED_TYPES, ExtractResult, extract_graphs, strip_styling
from deep_mermaid.graph.render import render
from deep_mermaid.graph.schema import Entity, Graph, Relation, graphs_equal, normalize_label

__all__ = [
    "Entity", "Graph", "Relation", "graphs_equal", "normalize_label",
    "ExtractResult", "extract_graphs", "strip_styling", "SUPPORTED_TYPES",
    "canonical_order", "canonicalize", "canonicalize_ids", "RenameResult",
    "render",
]
