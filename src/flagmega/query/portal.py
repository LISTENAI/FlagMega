# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Render the example catalog and vendor matrix from checkout data."""

from __future__ import annotations

import json
import os
import re
import shlex
from collections.abc import Mapping
from html import escape
from pathlib import Path
from urllib.parse import quote, urlsplit

from flagmega.query.domain import query_ext, query_target
from flagmega.query.graph import CodebaseGraph, build_codebase_graph
from flagmega.query.placement import query_where
from flagmega.query.recipes import query_recipe

_CATALOG_SCHEMA = "flagmega.example-catalog/v1"
_RELEASE_SCHEMA = "flagmega.flagrelease-index/v1"
_STATUS = {"source_only": "Build from Source", "available": "FlagRelease Prebuilt"}
_VENDOR_ROLES = ("target", "target-pass", "microkernel", "template", "hal", "runtime-kernel", "cuda-asset")
_EXTENSION_NAMES = {
    "Target", "CodegenBackend", "DeviceHal", "TargetPipelineExtension", "CompilerHost", "RuntimeHost",
    "BaseCallGraphRuntime",
}
_ID = re.compile(r"[a-z0-9][a-z0-9._-]*")


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc


def _release_entries(root: Path, index: Mapping | str | Path | None) -> Mapping:
    if index is None:
        configured = os.environ.get("FLAGMEGA_FLAGRELEASE_INDEX")
        default = root / "ci/flagrelease-index.json"
        index = configured or (default if default.is_file() else {})
    if isinstance(index, (str, Path)):
        index = _read_json(Path(index))
    if not index:
        return {}
    if index.get("schema") != _RELEASE_SCHEMA or not isinstance(index.get("releases"), Mapping):
        raise ValueError(f"Expected a {_RELEASE_SCHEMA} object with a releases mapping")
    return index["releases"]


def _local_file(directory: Path, relative: str) -> Path:
    path = directory / relative
    if not path.resolve().is_relative_to(directory.resolve()) or not path.is_file():
        raise ValueError(f"{directory}: invalid example file {relative!r}")
    return path


def _figure(directory: Path, relative: str) -> Path:
    path = Path(relative)
    if path.parent != Path("figures") or path.suffix != ".svg":
        raise ValueError(f"{directory}: expected an SVG directly under figures/, got {relative!r}")
    return _local_file(directory, relative)


def _merge_release(slot: dict, releases: Mapping) -> dict:
    release_id = slot["release_id"]
    if not _ID.fullmatch(release_id) or slot["status"] != "source_only":
        raise ValueError(f"Invalid source-only FlagRelease slot: {slot!r}")
    release = releases.get(release_id, {})
    status = release.get("status", "source_only")
    if status == "source_only":
        return slot
    url = urlsplit(release.get("url") or "")
    if (status != "available" or url.scheme != "https" or not url.hostname
            or not re.fullmatch(r"[a-fA-F0-9]{64}", release.get("sha256") or "")
            or not release.get("flagtree_ref")):
        raise ValueError(f"Invalid available FlagRelease entry for {release_id}")
    return {**slot, **release, "release_id": release_id}


def _load_example(path: Path, releases: Mapping) -> dict:
    entry = _read_json(path)
    directory = path.parent.parent if path.parent.name == "benchmark" else path.parent
    if entry.get("schema") != _CATALOG_SCHEMA or not _ID.fullmatch(entry.get("id", "")):
        raise ValueError(f"{path}: expected {_CATALOG_SCHEMA} and a valid example ID")
    _local_file(directory, "README.md")
    for relative in entry["figures"]:
        _figure(directory, relative)
    if published := entry["published_artifact"]:
        _local_file(directory, published)
    return {**entry, "directory": directory, "flagrelease": _merge_release(entry["flagrelease"], releases)}


def load_example_catalog(
    root: str | Path, flagrelease_index: Mapping | str | Path | None = None,
) -> list[dict]:
    """Read examples in repository order and attach each example's absolute directory.

    The CI index may be a mapping or a JSON path. An empty mapping selects source-only
    entries. With no explicit index, check the environment and then the repository default.
    """
    root = Path(root).resolve()
    releases = _release_entries(root, flagrelease_index)
    catalogs = (*root.glob("examples/*/*/model.json"), *root.glob("examples/*/*/benchmark/model.json"))
    entries = [_load_example(path, releases) for path in sorted(catalogs)]
    ids = {entry["id"] for entry in entries}
    release_ids = {entry["flagrelease"]["release_id"] for entry in entries}
    if len(ids) != len(entries) or len(release_ids) != len(entries) or "index" in ids:
        raise ValueError("Example IDs and release IDs must be unique and 'index' is reserved for the catalog page")
    return entries


def _targets(entry: dict) -> tuple[str, ...]:
    hardware = entry["hardware"]
    return (hardware["target"], *hardware.get("additional_targets", ()))


def _title(entry: dict) -> str:
    return f'{entry["model"]["name"]} · {entry["hardware"]["device"]} {entry["precision"]["quantization"]}'


def _table(headers: tuple[str, ...], rows) -> str:
    def line(cells):
        return "| " + " | ".join(str(cell).replace("|", r"\|") for cell in cells) + " |"

    return "\n".join((line(headers), line(("---",) * len(headers)), *(line(row) for row in rows)))


def _bash(command: str) -> str:
    return f"```bash\n{command}\n```"


def _github_link(ref: str, path: str, label: str, line: int | None = None) -> str:
    url = f"https://github.com/flagos-ai/FlagMega/blob/{quote(ref, safe='/')}/{quote(path, safe='/')}"
    return f"[{label}]({url}{f'#L{line}' if line else ''})"


def _release_url(release: dict) -> str:
    return quote(release["url"], safe=":/?#[]@!$&'*+,;=%")


def _select(name: str, label: str, options: Mapping[str, str]) -> str:
    choices = "".join(f'<option value="{escape(key)}">{escape(value)}</option>' for key, value in options.items())
    return (f'<label>{label}<select data-catalog-filter="{name}">'
            f'<option value="">All</option>{choices}</select></label>')


def _catalog_controls(entries: list[dict]) -> str:
    vendors = sorted({entry["hardware"]["vendor"] for entry in entries})
    targets = sorted({target for entry in entries for target in _targets(entry)})
    formats = sorted({entry["precision"]["quantization"] for entry in entries})
    return "\n".join((
        '<div class="catalog-filters" data-catalog-controls hidden>',
        _select("vendor", "Vendor", {vendor: vendor for vendor in vendors}),
        _select("target", "Target", {target: target for target in targets}),
        _select("quantization", "Quantization", {fmt: fmt for fmt in formats}),
        _select("status", "Status", _STATUS),
        '<label>Search<input type="search" data-catalog-filter="search" placeholder="Model, checkpoint, or backend">'
        '</label>',
        '<span class="catalog-count" role="status" data-catalog-count></span>',
        "</div>",
    ))


def _catalog_performance(entry: dict) -> str:
    performance = entry["performance"]
    if performance is None:
        return "—"
    workload = escape(performance["workload"].replace("`", ""))
    summary = f'{performance["value"]} {performance["unit"]}<br>{workload}'
    if baseline := performance["baseline"]:
        comparison = baseline.get("speedup")
        if comparison:
            summary += f'<br>{escape(comparison)} vs {escape(baseline["name"])}'
    return summary


def _catalog_row(entry: dict) -> str:
    model, hardware, release = (entry[key] for key in ("model", "hardware", "flagrelease"))
    status = release["status"]
    targets = _targets(entry)
    quantization = entry["precision"]["quantization"]
    search = " ".join((model["name"], model["checkpoint"], entry["backend"]))
    attributes = {"vendor": hardware["vendor"], "target": " ".join(targets), "quantization": quantization,
                  "status": status, "search": search}
    data = " ".join(f'data-{key}="{escape(value)}"' for key, value in attributes.items())
    badge = f'<span class="catalog-badge catalog-badge--{status}">{_STATUS[status]}</span>'
    if status == "available":
        badge = f'<a href="{escape(_release_url(release))}">{badge}</a>'
    return "\n".join((
        f'<tr {data} markdown="block">',
        f'<td markdown="span">[{escape(model["name"])}]({entry["id"]}.md)</td>',
        f'<td>{escape(hardware["device"])}<br><code>{", ".join(map(escape, targets))}</code></td>',
        f'<td>{escape(quantization)}</td>',
        f'<td>{_catalog_performance(entry)}</td>',
        f'<td>{badge}</td>',
        "</tr>",
    ))


def _catalog_page(entries: list[dict]) -> str:
    return "\n".join((
        "# Model and artifact catalog", "",
        "Browse runnable examples and their recorded benchmarks. Public FlagRelease downloads appear here as CI "
        "publishes them. Each example includes its measurement boundary and reproduction commands.", "",
        '<div data-model-catalog markdown="block">', "",
        _catalog_controls(entries), "",
        '<div class="catalog-table" markdown="block">', "",
        '<table markdown="block">',
        '<thead><tr><th scope="col">Model</th><th scope="col">Hardware</th><th scope="col">Quantization</th>'
        '<th scope="col">Recorded result</th><th scope="col">Artifact</th></tr></thead>',
        '<tbody markdown="block">',
        *(_catalog_row(entry) for entry in entries),
        "</tbody></table>", "",
        '<p data-catalog-empty hidden>No examples match these filters.</p>', "",
        "</div>", "", "</div>", "",
    ))


def _benchmark(entry: dict) -> str:
    performance = entry["performance"]
    if performance is None:
        return "## Measurements\n\nThe example README provides a runnable workflow."
    revision = performance["flagtree_ref"]
    metric = f'**{performance["metric"]}** — {performance["value"]} {performance["unit"]}'
    sections = [
        "## Measurements", f'{metric} · {performance["workload"]}', f"FlagTree revision `{revision}`.",
    ]
    if note := performance.get("note"):
        sections.append(note)
    sections.append(performance["boundary"])
    baselines = [item for item in (performance["baseline"], *performance.get("additional_baselines", ())) if item]
    if baselines:
        rows = ((item["name"], item["value"], item.get("speedup") or "—") for item in baselines)
        sections.append(_table(("Baseline", performance["unit"], "Reported comparison"), rows))
    return "\n\n".join(sections)


def _download(release: dict) -> str:
    candidate = Path(urlsplit(release["url"]).path).name
    archive = (
        candidate if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", candidate)
        else f'{release["release_id"]}.tar.zst'
    )
    checksum = release["sha256"].lower()
    return "\n\n".join((
        "## FlagRelease Prebuilt",
        f'[Download {archive}]({_release_url(release)})',
        f'SHA-256 `{checksum}` · FlagTree revision `{release["flagtree_ref"]}`.',
        "Set `ARTIFACT` to the extracted artifact directory, `INPUT` to the input tensor file, "
        "and `DEVICE` to the device for this target. The example README covers inputs and multi-artifact workflows.",
        _bash("\n".join((
            f"curl --fail --location --output {archive} {shlex.quote(release['url'])}",
            f"printf '%s  %s\\n' {checksum} {archive} | sha256sum --check &&",
            f"    tar --extract --file {archive}",
            'flagmega artifact verify "$ARTIFACT" &&',
            '    flagmega artifact run "$ARTIFACT" --input "$INPUT" --device "$DEVICE" --output output.pt',
        ))),
    ))


def _local_commands(entry: dict) -> str:
    sections = [f'### {label}\n\n{_bash(command)}' for key, label in (
        ("setup", "Set up paths and prerequisites"), ("compile", "Compile and verify"), ("run", "Run"),
    ) if (command := entry["commands"].get(key))]
    return "\n\n".join((
        "## Build from Source",
        "Run these commands in the same shell after following the example README's prerequisites. "
        "Adjust checkout and checkpoint paths for your machine.",
        *sections,
    ))


def _detail_page(entry: dict, root: Path, ref: str) -> str:
    model, hardware, precision, release = (entry[key] for key in ("model", "hardware", "precision", "flagrelease"))
    directory = entry["directory"].relative_to(root)
    sources = [_github_link(ref, (directory / "README.md").as_posix(), "Example README")]
    if published := entry["published_artifact"]:
        sources.append(_github_link(ref, (directory / published).as_posix(), "Published artifact manifest"))
    targets = ", ".join(f"`{target}`" for target in _targets(entry))
    metadata = _table(("Field", "Value"), (
        ("Checkpoint", f'`{model["checkpoint"]}`'), ("Task", model["task"]),
        ("Hardware", f'{hardware["device"]} ({hardware["cards"]} card)'), ("Target", targets),
        ("Precision", f'{precision["quantization"]} · {precision["format"]}'), ("Backend", entry["backend"]),
    ))
    figures = [f'![{Path(figure).stem.replace("-", " ").capitalize()}](assets/{entry["id"]}/{Path(figure).name})'
               for figure in entry["figures"]]
    return "\n\n".join((
        f"# {_title(entry)}", "[Model catalog](index.md) · " + " · ".join(sources), metadata,
        _download(release) if release["status"] == "available" else _local_commands(entry),
        _benchmark(entry), *(("## Figures", *figures) if figures else ()),
    )) + "\n"


def _symbols(ref: str, items: list[dict]) -> str:
    return "<br>".join(_github_link(ref, item["path"], f'`{item.get("name", item["path"])}`', item["line"])
                       for item in items) or "—"


def _paths(ref: str, paths: list[str]) -> str:
    return "<br>".join(_github_link(ref, path, f"`{path}`") for path in paths) or "—"


def _target_details(target: dict, ref: str) -> str:
    rows = (
        ("Target modules", _paths(ref, target["target_modules"])),
        ("Policies", _symbols(ref, target["policies"])),
        ("Catalogs", _paths(ref, target["catalogs"])),
        ("Related tests", _symbols(ref, target["tests"])),
    )
    table = _table(("Area", "Source"), rows)
    return f'??? note "{target["name"]} modules, policies, catalogs, and tests"\n\n' + "\n".join(
        f"    {line}" for line in table.splitlines()
    )


def _matrix_targets(root: Path, graph, ref: str) -> str:
    targets = [query_target(graph, root, item["name"]) for item in query_target(graph, root)["targets"]]
    rows = (
        (_github_link(ref, target["path"], target["name"], target["line"]),
         _symbols(ref, target["machines"]), _symbols(ref, target["capabilities"]),
         f'`{target["policy_version"]}`', _symbols(ref, target["device_hal"]))
        for target in targets
    )
    return "\n\n".join((
        "## Built-in targets",
        _table(("Target", "Machine", "Capability", "Policy version", "Device HAL"), rows),
        *(_target_details(target, ref) for target in targets),
    ))


def _matrix_extensions(root: Path, graph, ref: str) -> str:
    extensions = (item for item in query_ext(graph, root)["extensions"] if item["name"] in _EXTENSION_NAMES)
    rows = (
        (_symbols(ref, [item]), _symbols(ref, item["implementations"] or item["subclasses"]), _symbols(ref, [
            {"path": impl.get("registration_path", impl["path"]),
             "line": impl.get("registration_line", impl["line"]), "name": impl["name"]}
            for impl in item["registrations"]
        ]))
        for item in extensions
    )
    return "## Extension contracts\n\n" + _table(("Contract", "Implementations", "Registration sites"), rows)


def _matrix_placement() -> str:
    placements = (query_where(role) for role in _VENDOR_ROLES)
    rows = ((entry["role"], entry["layer"], f'`{entry["directory"]}`', f'`{entry["filename"]}`',
             ", ".join(entry["allowed_import_layers"])) for entry in placements)
    return "\n\n".join((
        "## Five-axis placement",
        "Directory and filename patterns encode the platform, operator category, and data format for each "
        "role and layer. Pass your platform, category, and dtype to `flagmega query where` for a concrete path.",
        _table(("Role", "Layer", "Directory", "Filename", "Allowed import layers"), rows),
    ))


def _matrix_recipe(task: str, ref: str) -> str:
    recipe = query_recipe(task)
    rows = ((step["step"], f'`{step["path_pattern"]}`', step["notes"],
             _github_link(ref, step["example"], "Source example")) for step in recipe["steps"])
    return "\n\n".join((
        f'## {recipe["title"]} (`{task}`)', recipe["summary"],
        _table(("Step", "Path pattern", "Change", "Example"), rows),
        _bash("\n".join(recipe["verify_commands"])),
    ))


def _vendor_page(root: Path, ref: str, graph: CodebaseGraph | None = None) -> str:
    graph = graph or build_codebase_graph(root)
    return "\n\n".join((
        "# Live target and extension matrix",
        "[Vendor integration guide](index.md)",
        _matrix_targets(root, graph, ref), _matrix_extensions(root, graph, ref), _matrix_placement(),
        *(_matrix_recipe(task, ref) for task in ("add-target", "add-microkernel")),
    )) + "\n"


def render_portal_pages(
    root: str | Path, github_ref: str = "main", flagrelease_index: Mapping | str | Path | None = None,
    graph: CodebaseGraph | None = None,
) -> tuple[dict[str, str], dict[str, Path]]:
    """Return virtual Markdown and original SVG paths keyed by their docs URIs."""
    root = Path(root).resolve()
    entries = load_example_catalog(root, flagrelease_index)
    pages = {
        "models/index.md": _catalog_page(entries),
        **{f'models/{entry["id"]}.md': _detail_page(entry, root, github_ref) for entry in entries},
        "vendors/matrix.md": _vendor_page(root, github_ref, graph=graph),
    }
    assets = {
        f'models/assets/{entry["id"]}/{path.name}': _figure(entry["directory"], f"figures/{path.name}")
        for entry in entries for path in sorted(entry["directory"].glob("figures/*.svg"))
    }
    return pages, assets
