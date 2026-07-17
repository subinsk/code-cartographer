"""AST-aware chunker + symbol/reference extractor.

The project's core differentiator: code is chunked on syntactic boundaries
(functions, methods, classes), never fixed-size windows. Guarantees:

* Each function/method is a chunk carrying its full signature + body; a function
  is NEVER split from its signature. Oversized functions are split into parts
  that each RE-INCLUDE the signature (+ leading docstring) as context.
* A class produces a lightweight "header" chunk (declaration + docstring +
  class-level attributes, up to the first member), its methods are separate
  chunks with `parent_symbol` set, so method bodies aren't duplicated inside a
  giant class blob.
* Top-level statements (imports, module code) are merged into module chunks up
  to a target size.

Line numbers are 1-indexed and inclusive; chunk text is the exact source span,
so every citation resolves to real lines.
"""

from __future__ import annotations

from dataclasses import dataclass

from tree_sitter import Node
from tree_sitter_language_pack import get_parser

from src.common.types import Chunk, Symbol, SymbolKind
from src.ingest.filters import FileRecord
from src.ingest.langspec import (
    CLASS_MEMBER_FUNCTION_TYPES,
    LANGSPECS,
    LangSpec,
    extract_name,
    get_body,
    unwrap,
)
from src.ingest.models import CallRef, ChunkedFile, ImportRef
from src.llm.tokens import estimate_tokens

MAX_CHUNK_TOKENS = 500
MODULE_TARGET_TOKENS = 300
SPLIT_OVERLAP_LINES = 2


@dataclass
class _Def:
    name: str
    qualified: str
    kind: str
    parent_qualified: str | None
    start_line: int
    end_line: int
    node: Node
    is_class_header: bool = False


def _line_span(node: Node) -> tuple[int, int]:
    return node.start_point[0] + 1, node.end_point[0] + 1


def _callee_name(call_node: Node) -> str | None:
    fn = call_node.child_by_field_name("function")
    target = fn if fn is not None else call_node
    last: str | None = None
    stack = [target]
    while stack:
        n = stack.pop()
        if n.type in {"identifier", "field_identifier", "property_identifier"}:
            last = n.text.decode("utf-8", "replace")
        stack.extend(reversed(n.named_children))
    return last


def chunk_file(record: FileRecord, data: bytes) -> ChunkedFile:
    cf = ChunkedFile(path=record.path, language=record.language, blob_hash=record.blob_hash)
    text = data.decode("utf-8", "replace")
    lines = text.split("\n")

    spec = LANGSPECS.get(record.language)
    if spec is None:
        _emit_module_chunk(cf, record, lines, 1, len(lines))
        return cf

    parser = get_parser(record.language)
    tree = parser.parse(data)
    root = tree.root_node

    defs: list[_Def] = []
    module_node_lines: list[tuple[int, int]] = []
    seen_calls: set[tuple[str, str]] = set()

    def collect_calls(node: Node, caller_qual: str) -> None:
        stack = [node]
        while stack:
            n = stack.pop()
            if n.type in spec.call_types:
                callee = _callee_name(n)
                if callee and (caller_qual, callee) not in seen_calls:
                    seen_calls.add((caller_qual, callee))
                    cf.calls.append(CallRef(caller_qual, callee, record.path))
            stack.extend(n.named_children)

    def handle(node: Node, parent_qual: str, parent_is_class: bool, top: bool) -> None:
        eff = unwrap(node, spec)
        t = eff.type
        is_func = t in spec.function_types or (
            parent_is_class and t in CLASS_MEMBER_FUNCTION_TYPES
        )

        if is_func:
            name = extract_name(eff) or "<anonymous>"
            qual = f"{parent_qual}.{name}" if parent_qual else name
            s, e = _line_span(node)
            kind = SymbolKind.METHOD.value if parent_is_class else SymbolKind.FUNCTION.value
            defs.append(_Def(name, qual, kind, parent_qual or None, s, e, eff))
            collect_calls(eff, qual)
            body = get_body(eff)
            if body is not None:
                for c in body.named_children:
                    handle(c, qual, False, False)
            return

        if t in spec.class_types:
            name = extract_name(eff) or "<anonymous>"
            qual = f"{parent_qual}.{name}" if parent_qual else name
            s, e = _line_span(node)
            body = get_body(eff)
            members = list(body.named_children) if body is not None else []
            member_defs = [
                m
                for m in members
                if unwrap(m, spec).type in spec.function_types
                or m.type in CLASS_MEMBER_FUNCTION_TYPES
                or unwrap(m, spec).type in spec.class_types
                or unwrap(m, spec).type in spec.other_def_types
            ]
            header_end = member_defs[0].start_point[0] if member_defs else e
            header_end = max(s, header_end)
            defs.append(
                _Def(
                    name, qual, SymbolKind.CLASS.value, parent_qual or None,
                    s, header_end, eff, is_class_header=True,
                )
            )
            for m in members:
                handle(m, qual, True, False)
            return

        if t in spec.other_def_types:
            name = extract_name(eff) or "<anonymous>"
            qual = f"{parent_qual}.{name}" if parent_qual else name
            s, e = _line_span(node)
            defs.append(
                _Def(name, qual, spec.other_def_types[t], parent_qual or None, s, e, eff)
            )
            return

        if t in spec.import_types:
            cf.imports.append(
                ImportRef(record.path, eff.text.decode("utf-8", "replace").strip())
            )
            return

        if top:
            s, e = _line_span(node)
            module_node_lines.append((s, e))

    for c in root.named_children:
        handle(c, "", False, True)

    for d in defs:
        _emit_def(cf, record, lines, d)

    _emit_module_chunks(cf, record, lines, module_node_lines)

    return cf


def _make_symbol(record: FileRecord, d: _Def) -> Symbol:
    parent_id = (
        Symbol.make_id(record.path, d.parent_qualified) if d.parent_qualified else None
    )
    return Symbol(
        id=Symbol.make_id(record.path, d.qualified),
        name=d.name,
        kind=d.kind,
        file=record.path,
        start_line=d.start_line,
        end_line=d.end_line,
        parent=parent_id,
    )


def _emit_def(cf: ChunkedFile, record: FileRecord, lines: list[str], d: _Def) -> None:
    cf.symbols.append(_make_symbol(record, d))
    span_text = "\n".join(lines[d.start_line - 1 : d.end_line])

    if d.is_class_header or estimate_tokens(span_text) <= MAX_CHUNK_TOKENS:
        cf.chunks.append(
            Chunk(
                file=record.path,
                start_line=d.start_line,
                end_line=d.end_line,
                language=record.language,
                text=span_text,
                blob_hash=record.blob_hash,
                symbol_name=d.name,
                symbol_kind=d.kind,
                parent_symbol=d.parent_qualified,
            )
        )
        return

    for text, s, e in _split_definition(lines, d.start_line, d.end_line, record.language):
        cf.chunks.append(
            Chunk(
                file=record.path,
                start_line=s,
                end_line=e,
                language=record.language,
                text=text,
                blob_hash=record.blob_hash,
                symbol_name=d.name,
                symbol_kind=d.kind,
                parent_symbol=d.parent_qualified,
            )
        )


def _signature_end_line(lines: list[str], start: int, end: int, language: str) -> int:
    """1-indexed line where the signature ends. Heuristic per family:
    Python signatures end at the first line closing with ':'; brace languages at
    the first line containing '{'. Never split a signature from its opener."""
    opener = ":" if language == "python" else "{"
    for i in range(start, min(end, start + 12) + 1):
        stripped = lines[i - 1].split("#", 1)[0].rstrip()
        if language == "python" and stripped.endswith(":"):
            return i
        if language != "python" and "{" in lines[i - 1]:
            return i
    _ = opener
    return start


def _split_definition(
    lines: list[str], start: int, end: int, language: str
) -> list[tuple[str, int, int]]:
    sig_end = _signature_end_line(lines, start, end, language)
    header_text = "\n".join(lines[start - 1 : sig_end])
    header_tokens = estimate_tokens(header_text)
    body_budget = max(80, MAX_CHUNK_TOKENS - header_tokens)

    parts: list[tuple[str, int, int]] = []
    body_start = sig_end + 1
    if body_start > end:
        return [(header_text, start, sig_end)]

    cur = body_start
    while cur <= end:
        win_end = cur
        while win_end < end:
            candidate = "\n".join(lines[cur - 1 : win_end])
            if estimate_tokens(candidate) >= body_budget:
                break
            win_end += 1
        body_piece = "\n".join(lines[cur - 1 : win_end])
        parts.append((header_text + "\n" + body_piece, start, win_end))
        if win_end >= end:
            break
        cur = max(cur + 1, win_end - SPLIT_OVERLAP_LINES + 1)
    return parts


def _emit_module_chunk(
    cf: ChunkedFile, record: FileRecord, lines: list[str], start: int, end: int
) -> None:
    text = "\n".join(lines[start - 1 : end]).strip("\n")
    if not text.strip():
        return
    cf.chunks.append(
        Chunk(
            file=record.path,
            start_line=start,
            end_line=end,
            language=record.language,
            text=text,
            blob_hash=record.blob_hash,
            symbol_name=None,
            symbol_kind=SymbolKind.MODULE.value,
        )
    )


def _emit_module_chunks(
    cf: ChunkedFile,
    record: FileRecord,
    lines: list[str],
    spans: list[tuple[int, int]],
) -> None:
    if not spans:
        return
    spans = sorted(spans)
    run_start, run_end = spans[0]
    for s, e in spans[1:]:
        piece = "\n".join(lines[run_start - 1 : e])
        if s <= run_end + 2 and estimate_tokens(piece) <= MODULE_TARGET_TOKENS:
            run_end = max(run_end, e)
        else:
            _emit_module_chunk(cf, record, lines, run_start, run_end)
            run_start, run_end = s, e
    _emit_module_chunk(cf, record, lines, run_start, run_end)


_ = LangSpec
