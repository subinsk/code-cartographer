"""Per-language AST configuration for the chunker/symbol extractor.

tree-sitter grammars use different node-type names, so we declare, per language,
which nodes are functions/classes/other definitions, which wrap a definition
(decorators, `export`), and which are imports. Everything else falls through to
module-level chunking. Cross-file resolution is best-effort.
"""

from __future__ import annotations

from dataclasses import dataclass

from tree_sitter import Node


@dataclass(frozen=True)
class LangSpec:
    function_types: frozenset[str]
    class_types: frozenset[str]
    other_def_types: dict[str, str]
    wrapper_types: frozenset[str]
    import_types: frozenset[str]
    call_types: frozenset[str]


_PY = LangSpec(
    function_types=frozenset({"function_definition"}),
    class_types=frozenset({"class_definition"}),
    other_def_types={},
    wrapper_types=frozenset({"decorated_definition"}),
    import_types=frozenset({"import_statement", "import_from_statement"}),
    call_types=frozenset({"call"}),
)

_JS = LangSpec(
    function_types=frozenset(
        {"function_declaration", "generator_function_declaration"}
    ),
    class_types=frozenset({"class_declaration"}),
    other_def_types={},
    wrapper_types=frozenset({"export_statement"}),
    import_types=frozenset({"import_statement"}),
    call_types=frozenset({"call_expression"}),
)

_TS = LangSpec(
    function_types=_JS.function_types,
    class_types=frozenset({"class_declaration", "abstract_class_declaration"}),
    other_def_types={
        "interface_declaration": "interface",
        "enum_declaration": "enum",
        "type_alias_declaration": "other",
    },
    wrapper_types=_JS.wrapper_types,
    import_types=_JS.import_types,
    call_types=_JS.call_types,
)

_CPP = LangSpec(
    function_types=frozenset({"function_definition"}),
    class_types=frozenset({"class_specifier", "struct_specifier"}),
    other_def_types={"enum_specifier": "enum", "namespace_definition": "module"},
    wrapper_types=frozenset({"template_declaration"}),
    import_types=frozenset({"preproc_include"}),
    call_types=frozenset({"call_expression"}),
)

_C = LangSpec(
    function_types=frozenset({"function_definition"}),
    class_types=frozenset({"struct_specifier"}),
    other_def_types={"enum_specifier": "enum"},
    wrapper_types=frozenset(),
    import_types=frozenset({"preproc_include"}),
    call_types=frozenset({"call_expression"}),
)

LANGSPECS: dict[str, LangSpec] = {
    "python": _PY,
    "javascript": _JS,
    "typescript": _TS,
    "tsx": _TS,
    "cpp": _CPP,
    "c": _C,
}

CLASS_MEMBER_FUNCTION_TYPES = frozenset(
    {"function_definition", "method_definition", "function_declaration"}
)


def unwrap(node: Node, spec: LangSpec) -> Node:
    """Follow wrapper nodes (decorators, `export`, `template`) to the inner
    definition so we name/span the actual function/class, not the wrapper."""
    cur = node
    seen = 0
    while cur.type in spec.wrapper_types and seen < 5:
        inner = cur.child_by_field_name("declaration") or cur.child_by_field_name(
            "definition"
        )
        if inner is None:
            named = [c for c in cur.named_children if c.type not in {"decorator", "comment"}]
            inner = named[-1] if named else None
        if inner is None:
            break
        cur = inner
        seen += 1
    return cur


def _find_identifier(node: Node) -> str | None:
    """Depth-first search for the first identifier-like token (for C/C++
    declarators where the name is nested in the declarator subtree)."""
    id_types = {"identifier", "type_identifier", "field_identifier"}
    stack = list(node.named_children)
    while stack:
        n = stack.pop(0)
        if n.type in id_types:
            return n.text.decode("utf-8", "replace")
        stack.extend(n.named_children)
    return None


def extract_name(node: Node) -> str | None:
    """Best-effort symbol name for a definition node across languages."""
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return name_node.text.decode("utf-8", "replace")
    declarator = node.child_by_field_name("declarator")
    if declarator is not None:
        return _find_identifier(declarator)
    return _find_identifier(node)


def get_body(node: Node) -> Node | None:
    return node.child_by_field_name("body")
