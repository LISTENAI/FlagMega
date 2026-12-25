# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Render the bilingual architecture Atlas in memory."""

from __future__ import annotations

import re
from collections import Counter
from html import escape
from pathlib import Path
from urllib.parse import quote

from flagmega.query.graph import ClassInfo, CodebaseGraph, FunctionInfo, ModuleInfo, SubsystemInfo, build_codebase_graph

_GITHUB = "https://github.com/flagos-ai/FlagMega"
_LAYERS = tuple(f"L{i}" for i in range(7))
_LABELS = {
    "title": ("Code Atlas", "代码图谱"),
    "overview": ("Dependencies between layers, counted from Python source imports.",
                 "从 Python 源码导入统计架构层之间的依赖。"),
    "layers": ("Layer dependencies", "层间依赖"),
    "subsystems": ("Subsystems", "子系统"),
    "radar": ("Architecture Review Radar", "架构审查雷达"),
    "radar_intro": (
        "Rankings use direct internal imports and Ruff C901 complexity, including nested functions and class bodies. "
        "Directory counts exclude `__init__.py`.",
        "排名依据直接内部导入及 Ruff C901 复杂度，计入嵌套函数和类体。目录计数不含 `__init__.py`。",
    ),
    "fan_out": ("Highest fan-out", "扇出最高的模块"),
    "fan_in": ("Highest fan-in", "扇入最高的模块"),
    "largest": ("Largest modules", "行数最多的模块"),
    "complex": ("Highest-complexity functions", "复杂度最高的函数"),
    "directories": ("Directories near the 20-file cap", "接近 20 个文件上限的目录"),
    "coupling": ("Cross-subdomain dependency hotspots", "跨子域依赖热点"),
    "name": ("Name", "名称"),
    "value": ("Value", "数值"),
    "subsystem": ("Subsystem", "子系统"),
    "layer": ("Layer", "层"),
    "modules": ("Modules", "模块"),
    "classes": ("Classes", "类"),
    "functions": ("Functions and methods", "函数与方法"),
    "count_loc": ("LOC", "代码行数"),
    "maximum": ("Max C901", "最高 C901"),
    "incoming": ("Fan-in", "扇入"),
    "outgoing": ("Fan-out", "扇出"),
    "dependencies": ("Subpackage dependencies", "子包依赖"),
    "types": ("Core types", "核心类型"),
    "placement": ("File placement", "文件分布"),
    "inventory": ("Module inventory", "模块清单"),
    "path": ("Path", "路径"),
    "subpackage": ("Subpackage", "子包"),
    "imports": ("Internal imports", "内部导入"),
    "bases": ("Bases", "基类"),
    "fields": ("Fields", "字段"),
    "source": ("Source", "来源"),
    "target": ("Target", "目标"),
    "edges": ("Edges", "依赖边"),
    "internal_edges": ("internal edges", "层内依赖边"),
    "direct_files": ("Direct Python files", "直属 Python 文件"),
    "cap_applies": ("Cap applies", "适用上限"),
    "yes": ("Yes", "是"),
    "no": ("No", "否"),
    "empty": ("No matching entries.", "没有匹配的条目。"),
    "subpackage_intro": ("Internal edges connect subpackages; other subsystems are grouped by layer.",
                         "内部依赖连接子包，其他子系统按架构层分组。"),
    "types_intro": ("Selected protocols, base classes, and dataclasses. Full signatures appear in the inventory.",
                    "展示部分协议、基类和数据类。完整签名见模块清单。"),
    "placement_intro": ("Fan-in and fan-out count distinct internal module edges.",
                        "扇入和扇出统计不同的内部模块依赖。"),
    "io": ("I/O and errors", "输入输出与错误"),
    "ir": ("Core IR", "核心 IR"),
    "contracts": ("Pattern matching and contracts", "模式匹配与契约"),
    "weight_quantization": ("Weight quantization", "权重量化"),
    "abi": ("ABI", "ABI"),
    "engines": ("Evaluation, rewrites, e-graphs, and diagnostics", "求值、重写、等价图与诊断"),
    "passes": ("Passes and stages", "编译遍与阶段"),
    "dialects": ("Dialects", "方言"),
    "importer": ("Importers", "导入器"),
    "targets": ("Targets", "编译目标"),
    "codegen": ("Shared code generation", "共享代码生成"),
    "codegen-triton": ("Triton code generation", "Triton 代码生成"),
    "codegen-cpp": ("C++ code generation", "C++ 代码生成"),
    "artifacts": ("Artifacts", "产物"),
    "runtime": ("Runtime", "运行时"),
    "tooling": ("Hosts, CLI, serving, and developer tools", "宿主、命令行、服务与开发工具"),
}


class _Atlas:
    def __init__(self, graph: CodebaseGraph, locale: str, github_ref: str):
        self.graph = graph
        self.language = ("en", "zh").index(locale)
        self.ref = quote(github_ref, safe="/")

    def label(self, key: str) -> str:
        return _LABELS[key][self.language]

    def link(self, path: str, line: int = 1, title: str | None = None) -> str:
        return f"[{_code(title or path)}]({_GITHUB}/blob/{self.ref}/{quote(path, safe='/')}#L{line})"

    def table(self, keys: tuple[str, ...], rows) -> str:
        header = " | ".join(self.label(key) for key in keys)
        lines = [f"| {header} |", "| " + " | ".join("---" for _ in keys) + " |"]
        lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
        return "\n".join(lines)

    def subsystem_link(self, key: str) -> str:
        return f"[{self.label(key)}](subsystems/{key}.md)"


def _code(value: str) -> str:
    value = value.replace("\n", " ")
    ticks = "`" * (max((len(run) for run in re.findall(r"`+", value)), default=0) + 1)
    return f"{ticks} {value} {ticks}" if "`" in value else f"{ticks}{value}{ticks}"


def _prose(value: str) -> str:
    return escape(value, quote=False).replace("[", "&#91;").replace("]", "&#93;")


def _section(title: str, body: str) -> str:
    return f"## {title}\n\n{body}"


def _flowchart(labels: dict[str, str], edges: Counter) -> str:
    ids = {key: f"n{index}" for index, key in enumerate(labels)}
    lines = ["```mermaid", "flowchart LR"]
    for key, label in labels.items():
        safe = label.replace("#", "#35;").replace('"', "#quot;")
        lines.append(f'  {ids[key]}["{safe}"]')
    lines.extend(f"  {ids[left]} -->|{count}| {ids[right]}" for (left, right), count in sorted(edges.items()))
    return "\n".join((*lines, "```"))


def _index(atlas: _Atlas) -> str:
    graph = atlas.graph
    counts = Counter(module.layer for module in graph.modules.values())
    pairs = ((graph.modules[left].layer, graph.modules[right].layer) for left, right in graph.edges)
    counts_by_pair = Counter(pairs)
    labels = {
        layer: f"{layer} ({counts[layer]} {atlas.label('modules')}, "
               f"{counts_by_pair[layer, layer]} {atlas.label('internal_edges')})"
        for layer in _LAYERS
    }
    edges = Counter({(left, right): count for (left, right), count in counts_by_pair.items() if left != right})
    rows = ((atlas.subsystem_link(key), item.layer, item.module_count, item.class_count, item.function_count,
             item.loc, item.max_complexity, item.fan_in, item.fan_out) for key, item in graph.subsystems.items())
    return "\n\n".join((
        f"# {atlas.label('title')}", atlas.label("overview"), f"[{atlas.label('radar')}](radar.md)",
        _section(atlas.label("layers"), _flowchart(labels, edges)),
        _section(atlas.label("subsystems"), atlas.table(
            ("subsystem", "layer", "modules", "classes", "functions", "count_loc", "maximum", "incoming", "outgoing"),
            rows,
        )),
    )) + "\n"


def _radar(atlas: _Atlas) -> str:
    graph = atlas.graph
    report = graph.radar()
    sections = [f"# {atlas.label('radar')}", atlas.label("radar_intro"), f"[{atlas.label('title')}](index.md)"]
    for title, field, modules in (("fan_out", "fan_out", report.top_fan_out), ("fan_in", "fan_in", report.top_fan_in),
                                  ("largest", "loc", report.top_loc)):
        rows = ((atlas.link(m.path, title=m.module), getattr(m, field), atlas.subsystem_link(m.subsystem))
                for m in modules)
        sections.append(_section(atlas.label(title), atlas.table(("name", "value", "subsystem"), rows)))
    sections.append(_section(atlas.label("complex"), atlas.table(("name", "value", "subsystem"), (
        (atlas.link(item.path, item.line, f"{item.module}.{item.name}"), item.complexity,
         atlas.subsystem_link(item.subsystem)) for item in report.top_complexity
    ))))
    sections.extend((_directory_radar(atlas, report.near_flat_cap_dirs), _coupling_radar(atlas, report)))
    return "\n\n".join(sections) + "\n"


def _directory_radar(atlas: _Atlas, directories) -> str:
    modules = atlas.graph.modules.values()

    def row(item):
        example = next(module for module in modules if Path(module.path).parent.as_posix() == item.path)
        tree = f"[{_code(item.path)}]({_GITHUB}/tree/{atlas.ref}/{quote(item.path, safe='/')})"
        return (tree, atlas.link(example.path, title=Path(example.path).name), item.file_count,
                atlas.label("yes" if item.cap_applies else "no"),
                ", ".join(atlas.subsystem_link(key) for key in item.subsystems))

    return _section(atlas.label("directories"), atlas.table(
        ("path", "source", "direct_files", "cap_applies", "subsystems"), (row(item) for item in directories),
    ))


def _coupling_radar(atlas: _Atlas, report) -> str:
    modules = atlas.graph.modules
    rows = ((atlas.link(modules[item.example_source].path, item.source_line, item.source),
             atlas.link(modules[item.example_target].path, title=item.target), item.edge_count,
             " · ".join(atlas.subsystem_link(key)
                        for key in dict.fromkeys((item.source_subsystem, item.target_subsystem))))
            for item in report.cross_subdomain_hotspots)
    return _section(atlas.label("coupling"), atlas.table(("source", "target", "edges", "subsystems"), rows))


def _subsystem_flowchart(graph: CodebaseGraph, item: SubsystemInfo) -> str:
    labels = {graph.modules[key].subpackage: graph.modules[key].subpackage for key in item.modules}
    edges = Counter()
    for left, right in graph.edges:
        source, target = graph.modules[left], graph.modules[right]
        if item.key not in {source.subsystem, target.subsystem}:
            continue
        left_key = source.subpackage if source.subsystem == item.key else source.layer
        right_key = target.subpackage if target.subsystem == item.key else target.layer
        if left_key != right_key:
            edges[left_key, right_key] += 1
            labels.setdefault(left_key, left_key)
            labels.setdefault(right_key, right_key)
    return _flowchart(dict(sorted(labels.items())), edges)


def _diagram_member(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", value)


def _core_classes(modules: list[ModuleInfo]) -> list[tuple[str, ClassInfo]]:
    classes = [(f"{module.module}.{cls.name}", cls) for module in modules for cls in module.classes]
    parent_names = {re.sub(r"\[.*", "", base).rsplit(".", 1)[-1] for _, cls in classes for base in cls.bases}
    key_classes = {"CompilerHost", "RuntimeHost", "BaseCallGraphRuntime", "TargetPipelineExtension", "Stage"}
    selected = [(key, cls) for key, cls in classes
                if cls.is_protocol or cls.is_abc or cls.is_dataclass or cls.name in parent_names | key_classes
                or cls.bases]
    return sorted(selected, key=lambda item: (
        item[1].name not in key_classes,
        not (item[1].is_protocol or item[1].is_abc), item[1].name not in parent_names,
        not item[1].is_dataclass, item[0],
    ))[:36]


def _class_diagram(atlas: _Atlas, modules: list[ModuleInfo]) -> str:
    selected = _core_classes(modules)
    if not selected:
        return atlas.label("empty")
    lines = ["```mermaid", "classDiagram"]
    ids = {key: f"C{index}_{_diagram_member(cls.name)}" for index, (key, cls) in enumerate(selected)}
    parents = {}
    for key, cls in selected:
        node_id = ids[key]
        lines.append(f'  class {node_id}["{cls.name}"]')
        for field in cls.fields[:6]:
            lines.append(f"  {node_id} : +{_diagram_member(re.split(r'[:=]', field, maxsplit=1)[0].strip())}")
        for name in dict.fromkeys(method.name for method in cls.methods if method.is_public):
            lines.append(f"  {node_id} : +{_diagram_member(name)}()")
        parents.setdefault(cls.name, []).append(key)
    for key, cls in selected:
        for ref in cls.base_refs:
            candidates = parents.get(ref, ())
            parent = ref if ref in ids else candidates[0] if len(candidates) == 1 else None
            if parent and parent != key:
                lines.append(f"  {ids[parent]} <|-- {ids[key]}")
    return "\n".join((*lines, "```"))


def _function_item(atlas: _Atlas, module: ModuleInfo, item: FunctionInfo) -> str:
    link = atlas.link(module.path, item.line, item.signature)
    summary = f" · {_prose(item.docstring)}" if item.docstring else ""
    return f"- {link} · C901 {item.complexity}{summary}"


def _class_items(atlas: _Atlas, module: ModuleInfo, cls: ClassInfo) -> list[str]:
    line = f"- {atlas.link(module.path, cls.line, cls.name)}"
    if cls.bases:
        line += f" · {atlas.label('bases')} {', '.join(_code(base) for base in cls.bases)}"
    if cls.docstring:
        line += f" · {_prose(cls.docstring)}"
    fields = [f"    - {atlas.label('fields')} {', '.join(_code(field) for field in cls.fields)}"] if cls.fields else []
    return [line, *fields, *(f"    {_function_item(atlas, module, method)}" for method in cls.methods)]


def _module_inventory(atlas: _Atlas, module: ModuleInfo) -> str:
    body = [atlas.link(module.path)]
    if module.docstring:
        body.extend(("", _prose(module.docstring)))
    if module.classes:
        body.extend(("", f"**{atlas.label('classes')}**", ""))
        for cls in module.classes:
            body.extend(_class_items(atlas, module, cls))
    if module.functions:
        body.extend(("", f"**{atlas.label('functions')}**", ""))
        body.extend(_function_item(atlas, module, function) for function in module.functions)
    if module.internal_imports:
        body.extend(("", f"**{atlas.label('imports')}**", ""))
        for dependency in module.internal_imports:
            info = atlas.graph.modules.get(dependency)
            body.append(f"- {atlas.link(info.path, title=dependency) if info else _code(dependency)}")
    return "\n".join((f'??? note "{module.path}"', "", *(f"    {line}" if line else "" for line in body)))


def _subsystem(atlas: _Atlas, item: SubsystemInfo) -> str:
    modules = [atlas.graph.modules[key] for key in item.modules]
    rows = ((atlas.link(module.path), _code(module.subpackage), module.loc, len(module.classes),
             len(module.all_functions), module.fan_in, module.fan_out, module.max_complexity)
            for module in modules)
    return "\n\n".join((
        f"# {atlas.label(item.key)} ({item.layer})",
        f"[{atlas.label('title')}](../index.md) · [{atlas.label('radar')}](../radar.md)",
        _section(atlas.label("dependencies"), atlas.label("subpackage_intro") + "\n\n" +
                 _subsystem_flowchart(atlas.graph, item)),
        _section(atlas.label("types"), atlas.label("types_intro") + "\n\n" + _class_diagram(atlas, modules)),
        _section(atlas.label("placement"), atlas.label("placement_intro") + "\n\n" + atlas.table(
            ("path", "subpackage", "count_loc", "classes", "functions", "incoming", "outgoing", "maximum"), rows,
        )),
        _section(atlas.label("inventory"), "\n\n".join(_module_inventory(atlas, module) for module in modules)),
    )) + "\n"


def render_atlas_pages(
    repo_root: str | Path, locale: str = "en", github_ref: str = "main", graph: CodebaseGraph | None = None,
) -> dict[str, str]:
    """Generate localized Markdown keyed by Atlas URI without writing any files."""
    if locale not in {"en", "zh"}:
        raise ValueError(f"Unknown Atlas locale {locale!r}; choose en or zh.")
    atlas = _Atlas(graph or build_codebase_graph(repo_root), locale, github_ref)
    return {
        "atlas/index.md": _index(atlas),
        "atlas/radar.md": _radar(atlas),
        **{f"atlas/subsystems/{key}.md": _subsystem(atlas, item) for key, item in atlas.graph.subsystems.items()},
    }
