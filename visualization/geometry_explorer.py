"""Interactive GB1 geometry explorer (phase 4C).

One self-contained HTML document with two synchronized panels built from the
*already-computed* Phase 4A geometry results (a :class:`CADistanceMatrix`, a
:class:`CAContactMap`, and the target :class:`NeighborhoodResult` objects):

* a left 3D structure panel driven by the documented 3Dmol.js client API,
  loaded from the same CDN the Phase 3/4B viewer uses, fed the parser's
  normalized PDB (:func:`structure_to_pdb`);
* a right interactive 2D Cα contact map (inline SVG);
* a pair-detail panel.

Selecting a cell ``(i, j)`` in the 2D map highlights the two residues in the 3D
view (a third, distinct color) and shows their identifiers and Cα distance. All
geometry is computed in Python and passed in as data; **no distances or contacts
are recomputed in JavaScript**, and residue identity always comes from the
supplied ``ResidueCoordinate`` objects (polymer position is never assumed to
equal the raw PDB residue number).

Scope: visualization and data inspection only. Selecting two nearby Cα atoms
shows only their spatial geometry in the supplied reference structure. It does
not establish a chemical interaction, binding, affinity, molecular recognition,
stability, folding, function, or therapeutic relevance. This is not a
protein-design or binding-prediction system.

The generated page requires the 3Dmol.js CDN to render the 3D panel, so it is
self-contained in data but not fully offline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Union
from xml.sax.saxutils import escape

from .structure_loader import Structure, structure_to_pdb
from .structure_geometry import (
    CADistanceMatrix,
    CAContactMap,
    DEFAULT_CONTACT_CUTOFF,
    DEFAULT_MIN_SEPARATION,
    DEFAULT_TARGET_POSITIONS,
)
from .geometry_visualization import (
    GeometryVisualizationError,
    neighbor_union,
    _require_positive_int,
    _validate_target_positions,
    _validate_contact_map_shape,
    _cell_class,
    _CLASS_FILL,
    _SVG_GRID,
    _SVG_TARGET,
    _TARGET_COLOR,
    _NEIGHBOR_COLOR,
)

# 3Dmol.js client library, same CDN/version the py3Dmol viewer emits. The page
# is self-contained in data but needs this CDN to render the 3D panel.
_THREEDMOL_CDN = "https://cdn.jsdelivr.net/npm/3dmol@3.0.0/build/3Dmol-min.js"

# A clearly distinct color for the user-selected pair (green), separate from the
# warm-red targets and cool-blue neighborhood.
_SELECTED_COLOR = "#2CA02C"

_VIEWER_DIV_ID = "gb1-viewer3d"
_DATA_SCRIPT_ID = "gb1-geometry-data"
_PDB_SCRIPT_ID = "gb1-pdb-model"


# --------------------------------------------------------------------------- #
# Safe serialization
# --------------------------------------------------------------------------- #


def _json_for_script(obj) -> str:
    """Serialize ``obj`` as JSON safe to embed inside an HTML ``<script>`` block.

    Uses ``json.dumps`` and neutralizes the characters that could end the script
    element or confuse the HTML parser (``<``, ``>``, ``&``) plus the JS line
    separators U+2028/U+2029, via ``\\uXXXX`` escapes that ``JSON.parse`` decodes
    back to the original characters. Deterministic for identical input.
    """
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    return (raw.replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def _text_for_script(text: str) -> str:
    """Make arbitrary text safe inside a non-executed ``<script type=text/plain>``
    block: only ``<`` and ``&`` can matter there (a stray ``</script>``)."""
    return text.replace("&", "&amp;").replace("<", "&lt;")


# --------------------------------------------------------------------------- #
# Geometry -> serializable data
# --------------------------------------------------------------------------- #


def _build_geometry_data(
    distance_matrix: CADistanceMatrix,
    contact_map: CAContactMap,
    neighborhoods,
    targets: list[int],
    chain_id: str,
    source: str,
) -> dict:
    """Assemble the plain-data structure handed to the page's JavaScript.

    Every residue carries its actual ``ResidueId`` fields (chain/resi/icode) and
    its parser-selected Cα coordinates (or ``None``); distances are the
    unrounded engine values; per-cell classes come from the existing
    :func:`_cell_class`. Nothing is recomputed here.
    """
    residues = []
    for rc in distance_matrix.residues:
        rid = rc.residue_id
        coords = rc.coordinates
        residues.append({
            "p": rc.sequence_position,
            "rid": str(rid),
            "aa": rc.amino_acid,
            "chain": rid.chain_id,
            "resi": rid.seq_num,
            "icode": rid.icode_clean,
            "hasCa": coords is not None,
            "x": coords[0] if coords else None,
            "y": coords[1] if coords else None,
            "z": coords[2] if coords else None,
        })

    n = distance_matrix.n_positions
    dist = [[distance_matrix.values[i][j] for j in range(n)] for i in range(n)]
    cls = [[_cell_class(contact_map, i, j) for j in range(n)] for i in range(n)]

    neighbor_ids = neighbor_union(neighborhoods)
    neighbor_id_set = {str(r) for r in neighbor_ids}
    neighbor_positions = [rc.sequence_position for rc in distance_matrix.residues
                          if str(rc.residue_id) in neighbor_id_set]

    return {
        "chainId": chain_id,
        "source": source,
        "polymerLength": n,
        "cutoff": contact_map.cutoff,
        "minSeparation": contact_map.min_separation,
        "targets": list(targets),
        "neighborPositions": neighbor_positions,
        "residues": residues,
        "dist": dist,
        "cls": cls,
        "colors": {
            "target": _TARGET_COLOR,
            "neighbor": _NEIGHBOR_COLOR,
            "selected": _SELECTED_COLOR,
        },
    }


# --------------------------------------------------------------------------- #
# Interactive 2D contact-map SVG (inline, event-delegated)
# --------------------------------------------------------------------------- #


def _interactive_matrix_svg(
    contact_map: CAContactMap,
    targets: list[int],
    cell: int,
    tick_interval: int,
) -> str:
    """Inline, interactive SVG for the contact map.

    Reuses the Phase 4B cell semantics/palette (:func:`_cell_class`,
    ``_CLASS_FILL``). Each cell carries ``data-i``/``data-j`` (1-based) so the
    page's delegated handlers can drive selection; the matrix is keyboard
    reachable. Axis orientation matches the standalone SVG: position 1 at the
    top-left, symmetric about the main diagonal.
    """
    n = contact_map.n_positions
    margin_left = 42
    margin_top = 30
    margin_right = 12
    matrix = n * cell
    width = margin_left + matrix + margin_right
    height = margin_top + matrix + 12
    x0, y0 = margin_left, margin_top

    def X(c):
        return x0 + c * cell

    def Y(r):
        return y0 + r * cell

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" id="gb1-matrix-svg" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'role="grid" aria-label="C-alpha contact map; select a cell to '
        f'inspect a residue pair" font-family="sans-serif">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="white"/>',
    ]
    # Cells (interactive). Event handling is delegated to the container in JS
    # (no inline event attributes), so no executable strings are interpolated.
    for i in range(n):
        for j in range(n):
            cls = _cell_class(contact_map, i, j)
            fill = _CLASS_FILL[cls]
            parts.append(
                f'<rect class="cmcell cm-{cls}" data-i="{i + 1}" '
                f'data-j="{j + 1}" x="{X(j)}" y="{Y(i)}" width="{cell}" '
                f'height="{cell}" fill="{fill}" stroke="{_SVG_GRID}" '
                f'stroke-width="0.25" tabindex="0" role="gridcell" '
                f'aria-label="positions {i + 1} and {j + 1}"></rect>'
            )
    parts.append(f'<rect x="{x0}" y="{y0}" width="{matrix}" height="{matrix}" '
                 f'fill="none" stroke="#888" stroke-width="1" '
                 f'pointer-events="none"/>')

    # Axis ticks/labels (non-interactive).
    label_positions = {1, n}
    for p in range(1, n + 1):
        if p % tick_interval == 0:
            label_positions.add(p)
    for p in sorted(label_positions):
        idx = p - 1
        cx = X(idx) + cell / 2
        cy = Y(idx) + cell / 2
        parts.append(f'<text x="{cx:.1f}" y="{y0 - 3}" font-size="7" '
                     f'text-anchor="middle" fill="#333" '
                     f'pointer-events="none">{p}</text>')
        parts.append(f'<text x="{x0 - 4}" y="{cy + 2.5:.1f}" font-size="7" '
                     f'text-anchor="end" fill="#333" '
                     f'pointer-events="none">{p}</text>')

    # Target guide markers on both axes.
    for t in sorted(set(targets)):
        if t < 1 or t > n:
            continue
        idx = t - 1
        cx = X(idx) + cell / 2
        cy = Y(idx) + cell / 2
        parts.append(f'<polygon points="{cx:.1f},{y0 - 1} {cx - 3:.1f},{y0 - 6} '
                     f'{cx + 3:.1f},{y0 - 6}" fill="{_SVG_TARGET}" '
                     f'pointer-events="none"/>')
        parts.append(f'<polygon points="{x0 - 1},{cy:.1f} {x0 - 6},{cy - 3:.1f} '
                     f'{x0 - 6},{cy + 3:.1f}" fill="{_SVG_TARGET}" '
                     f'pointer-events="none"/>')

    parts.append('</svg>')
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# Page JS/CSS (static; all dynamic data arrives via the JSON script block)
# --------------------------------------------------------------------------- #

_PAGE_CSS = """
* { box-sizing: border-box; }
body { margin: 0; font-family: system-ui, sans-serif; color: #1a1a1a;
       background: #fafafa; }
header { padding: 10px 16px; background: #fff; border-bottom: 1px solid #ddd; }
header h1 { font-size: 16px; margin: 0 0 2px; }
header p { font-size: 11px; margin: 0; color: #555; }
.layout { display: flex; flex-wrap: wrap; gap: 12px; padding: 12px; }
.panel { background: #fff; border: 1px solid #ddd; border-radius: 6px;
         padding: 8px; }
#panel3d { flex: 1 1 420px; min-width: 320px; }
#panel2d { flex: 1 1 420px; min-width: 320px; overflow: auto; }
#gb1-viewer3d { position: relative; width: 100%; height: 460px; }
.panel h2 { font-size: 13px; margin: 0 0 6px; }
#detail { flex: 1 1 100%; }
#detail table { border-collapse: collapse; font-size: 12px; }
#detail th, #detail td { text-align: left; padding: 2px 10px 2px 0;
                         vertical-align: top; }
#detail th { color: #555; font-weight: 600; white-space: nowrap; }
.controls { margin-bottom: 6px; }
button { font-size: 12px; padding: 4px 10px; cursor: pointer;
         border: 1px solid #bbb; border-radius: 4px; background: #f3f3f3; }
button:focus-visible, .cmcell:focus-visible { outline: 2px solid #000;
         outline-offset: 1px; }
.cmcell { cursor: pointer; }
.cmcell:hover { stroke: #000; stroke-width: 0.8; }
.cmcell.sel { stroke: #000; stroke-width: 1.4; }
#tooltip { position: fixed; pointer-events: none; background: #222;
           color: #fff; font-size: 11px; padding: 4px 7px; border-radius: 4px;
           max-width: 240px; display: none; z-index: 10; white-space: pre-line; }
.legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 11px;
          margin-top: 6px; color: #333; }
.legend span { display: inline-flex; align-items: center; gap: 4px; }
.sw { width: 11px; height: 11px; display: inline-block; border: 1px solid #ccc; }
.note { font-size: 10px; color: #777; padding: 0 12px 12px; }
"""

# The interaction logic. It reads precomputed data from the JSON block and never
# computes geometry. DOM updates use textContent (no innerHTML of dynamic data).
_PAGE_JS = r"""
(function () {
  "use strict";
  var DATA = JSON.parse(document.getElementById("gb1-geometry-data").textContent);
  var PDB = document.getElementById("gb1-pdb-model").textContent;
  var C = DATA.colors;
  var selected = null; // {i, j}

  function resSel(p) {
    var r = DATA.residues[p - 1];
    var s = { chain: r.chain, resi: r.resi };
    if (r.icode) { s.icode = r.icode; }
    return s;
  }

  var viewer = $3Dmol.createViewer(
    document.getElementById("gb1-viewer3d"), { backgroundColor: "white" });
  viewer.addModel(PDB, "pdb");

  function applyBaseStyles() {
    viewer.setStyle({ chain: DATA.chainId }, { cartoon: { color: "spectrum" } });
    DATA.neighborPositions.forEach(function (p) {
      viewer.addStyle(resSel(p), { cartoon: { color: C.neighbor } });
      viewer.addStyle(resSel(p), { stick: { color: C.neighbor } });
    });
    DATA.targets.forEach(function (p) {
      viewer.addStyle(resSel(p), { cartoon: { color: C.target } });
      viewer.addStyle(resSel(p), { stick: { color: C.target } });
    });
  }

  function drawBaseMarkers() {
    viewer.removeAllShapes();
    viewer.removeAllLabels();
    DATA.neighborPositions.forEach(function (p) {
      var r = DATA.residues[p - 1];
      if (r.hasCa) {
        viewer.addSphere({ center: { x: r.x, y: r.y, z: r.z },
          radius: 0.7, color: C.neighbor, opacity: 0.9 });
      }
    });
    DATA.targets.forEach(function (p) {
      var r = DATA.residues[p - 1];
      if (r.hasCa) {
        viewer.addSphere({ center: { x: r.x, y: r.y, z: r.z },
          radius: 1.1, color: C.target, opacity: 1.0 });
        viewer.addLabel(r.rid, { position: { x: r.x, y: r.y, z: r.z },
          fontSize: 11, backgroundColor: C.target, fontColor: "white" });
      }
    });
  }

  function selectPair(i, j) {
    selected = { i: i, j: j };
    drawBaseMarkers();
    var seen = {};
    [i, j].forEach(function (p) {
      if (seen[p]) { return; } // same-residue diagonal: one marker only
      seen[p] = true;
      var r = DATA.residues[p - 1];
      if (r.hasCa) {
        viewer.addSphere({ center: { x: r.x, y: r.y, z: r.z },
          radius: 1.4, color: C.selected, opacity: 1.0 });
      }
    });
    viewer.render();
    updateDetail(i, j);
    markCells(i, j);
  }

  function resetSelection() {
    selected = null;
    drawBaseMarkers();
    viewer.render();
    clearDetail();
    clearCells();
  }
  window.gb1ResetSelection = resetSelection;

  function setText(id, value) {
    document.getElementById(id).textContent = value;
  }

  function classLabel(cls) {
    if (cls === "contact") { return "Contact (Ca <= cutoff)"; }
    if (cls === "noncontact") { return "Valid non-contact"; }
    if (cls === "missing") { return "Missing Ca (distance unavailable)"; }
    if (cls === "excluded") {
      return "Excluded by minimum sequence separation";
    }
    return cls;
  }

  function updateDetail(i, j) {
    var ri = DATA.residues[i - 1], rj = DATA.residues[j - 1];
    var d = DATA.dist[i - 1][j - 1];
    var cls = DATA.cls[i - 1][j - 1];
    var excluded = Math.abs(i - j) < DATA.minSeparation;
    var missing = !ri.hasCa || !rj.hasCa;
    setText("d-pos", i + ", " + j + (i === j ? " (same residue)" : ""));
    setText("d-rid", ri.rid + "  /  " + rj.rid);
    setText("d-aa", ri.aa + "  /  " + rj.aa);
    setText("d-dist", (d === null || d === undefined) ? "N/A"
                      : (Math.round(d * 1000) / 1000).toFixed(3) + " A");
    setText("d-cls", classLabel(cls));
    setText("d-excluded", excluded ? "yes (|i-j| < " + DATA.minSeparation + ")"
                                   : "no");
    var missTxt = "no";
    if (missing) {
      var which = [];
      if (!ri.hasCa) { which.push(ri.rid); }
      if (!rj.hasCa) { which.push(rj.rid); }
      missTxt = "yes (" + which.join(", ") + ")";
    }
    setText("d-missing", missTxt);
  }

  function clearDetail() {
    ["d-pos", "d-rid", "d-aa", "d-dist", "d-cls", "d-excluded",
      "d-missing"].forEach(function (id) { setText(id, "-"); });
  }

  var cellIndex = {};
  function cellKey(i, j) { return i + ":" + j; }
  function markCells(i, j) {
    clearCells();
    [cellKey(i, j), cellKey(j, i)].forEach(function (k) {
      var el = cellIndex[k];
      if (el) { el.classList.add("sel"); }
    });
  }
  function clearCells() {
    var els = document.querySelectorAll(".cmcell.sel");
    for (var k = 0; k < els.length; k++) { els[k].classList.remove("sel"); }
  }

  var tooltip = document.getElementById("tooltip");
  function showTooltip(evt, i, j) {
    var ri = DATA.residues[i - 1], rj = DATA.residues[j - 1];
    var d = DATA.dist[i - 1][j - 1];
    var cls = DATA.cls[i - 1][j - 1];
    var dtxt = (d === null || d === undefined) ? "N/A"
               : (Math.round(d * 1000) / 1000).toFixed(3) + " A";
    tooltip.textContent =
      "(" + i + ", " + j + ")\n" +
      ri.rid + " " + ri.aa + "  /  " + rj.rid + " " + rj.aa + "\n" +
      "distance: " + dtxt + "\n" + classLabel(cls);
    tooltip.style.display = "block";
    tooltip.style.left = (evt.clientX + 12) + "px";
    tooltip.style.top = (evt.clientY + 12) + "px";
  }
  function hideTooltip() { tooltip.style.display = "none"; }

  // Build the cell index and attach delegated handlers.
  var svg = document.getElementById("gb1-matrix-svg");
  var cells = svg.querySelectorAll(".cmcell");
  for (var c = 0; c < cells.length; c++) {
    var el = cells[c];
    cellIndex[cellKey(+el.getAttribute("data-i"),
                      +el.getAttribute("data-j"))] = el;
  }
  function cellFrom(target) {
    if (!target || !target.getAttribute) { return null; }
    var di = target.getAttribute("data-i");
    var dj = target.getAttribute("data-j");
    if (di === null || dj === null) { return null; }
    return { i: +di, j: +dj };
  }
  svg.addEventListener("click", function (evt) {
    var c = cellFrom(evt.target);
    if (c) { selectPair(c.i, c.j); }
  });
  svg.addEventListener("keydown", function (evt) {
    if (evt.key !== "Enter" && evt.key !== " " && evt.key !== "Spacebar") {
      return;
    }
    var c = cellFrom(evt.target);
    if (c) { evt.preventDefault(); selectPair(c.i, c.j); }
  });
  svg.addEventListener("mouseover", function (evt) {
    var c = cellFrom(evt.target);
    if (c) { showTooltip(evt, c.i, c.j); }
  });
  svg.addEventListener("mousemove", function (evt) {
    var c = cellFrom(evt.target);
    if (c) { showTooltip(evt, c.i, c.j); }
  });
  svg.addEventListener("mouseout", hideTooltip);

  document.getElementById("reset-btn").addEventListener("click", resetSelection);

  // Initial render: base structure + target/neighbor highlighting (Phase 4B).
  applyBaseStyles();
  drawBaseMarkers();
  viewer.zoomTo({ chain: DATA.chainId });
  viewer.render();
  clearDetail();

  // Stable, tested public handle for the 3D viewer and selection API.
  window.gb1Explorer = {
    viewer: viewer,
    data: DATA,
    selectPair: selectPair,
    resetSelection: resetSelection
  };
})();
"""


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def render_geometry_explorer(
    structure: Structure,
    chain: str,
    distance_matrix: CADistanceMatrix,
    contact_map: CAContactMap,
    neighborhoods,
    target_positions=DEFAULT_TARGET_POSITIONS,
    output_path: Union[str, Path] = "outputs/geometry_explorer/gb1_explorer.html",
    cell: int = 11,
    tick_interval: Optional[int] = None,
    title: Optional[str] = None,
) -> dict:
    """Render the combined interactive explorer HTML from precomputed geometry.

    All geometry (``distance_matrix``, ``contact_map``, ``neighborhoods``) is
    supplied already computed; this function performs **no** geometry
    recomputation. It validates its inputs (reusing the Phase 4B.1 rules) before
    writing anything, assembles a safely serialized data block, and writes one
    self-contained HTML document with a 3D panel (3Dmol.js client API), an
    interactive 2D contact map, and a pair-detail panel.

    Returns a report dict. Raises :class:`GeometryVisualizationError` on invalid
    input; no output directory or file is created in that case.
    """
    if not isinstance(structure, Structure):
        raise GeometryVisualizationError(
            "structure must be a parsed Structure instance")

    # --- validation (before any filesystem work) ---------------------------- #
    _validate_contact_map_shape(contact_map)
    _require_positive_int(cell, "cell")
    if tick_interval is not None:
        _require_positive_int(tick_interval, "tick_interval")

    n = contact_map.n_positions
    if distance_matrix.n_positions != n:
        raise GeometryVisualizationError(
            f"distance matrix has {distance_matrix.n_positions} positions but "
            f"contact map has {n}")
    if contact_map.chain_id != chain or distance_matrix.chain_id != chain:
        raise GeometryVisualizationError(
            f"chain mismatch: requested {chain!r}, distance matrix is "
            f"{distance_matrix.chain_id!r}, contact map is "
            f"{contact_map.chain_id!r}")

    targets = _validate_target_positions(target_positions, n)
    # Confirm the supplied neighborhoods cover exactly the requested targets.
    nbh_positions = sorted({nr.target_position for nr in neighborhoods})
    if nbh_positions != targets:
        raise GeometryVisualizationError(
            f"neighborhoods cover positions {nbh_positions}, but target "
            f"positions are {targets}; pass neighborhoods for the same targets")

    if tick_interval is None:
        tick_interval = 5 if n <= 60 else 10

    source = structure.source_path
    data = _build_geometry_data(distance_matrix, contact_map, neighborhoods,
                                targets, chain, source)
    matrix_svg = _interactive_matrix_svg(contact_map, targets, cell,
                                         tick_interval)
    pdb_text = structure_to_pdb(structure)

    page_title = title or (f"GB1 geometry explorer — chain {chain} — "
                           f"cutoff {contact_map.cutoff} Å, min separation "
                           f"{contact_map.min_separation}")
    html = _assemble_html(page_title, matrix_svg, data, pdb_text, contact_map)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")

    return {
        "source": source,
        "chain_id": chain,
        "polymer_length": n,
        "target_positions": targets,
        "target_residue_ids": [str(nr.target_residue_id)
                               for nr in neighborhoods],
        "contact_cutoff": contact_map.cutoff,
        "min_separation": contact_map.min_separation,
        "n_contacts": contact_map.n_contacts,
        "neighbor_positions": data["neighborPositions"],
        "output_html": str(out),
        "note": ("Selecting a residue pair shows only Cα spatial geometry in "
                 "the supplied structure; it is not evidence of interaction, "
                 "binding, or function."),
    }


def _assemble_html(page_title: str, matrix_svg: str, data: dict,
                   pdb_text: str, contact_map: CAContactMap) -> str:
    """Assemble the one-document explorer. Dynamic data lives only in the JSON /
    text ``<script>`` blocks; nothing dynamic is interpolated into executable JS
    or into element markup beyond XML-escaped static labels."""
    legend = [
        (_CLASS_FILL["contact"], f"Contact (Cα ≤ {contact_map.cutoff} Å)"),
        (_CLASS_FILL["noncontact"], "Valid non-contact"),
        (_CLASS_FILL["missing"], "Missing Cα"),
        (_CLASS_FILL["excluded"],
         f"Excluded (|i−j| < {contact_map.min_separation})"),
        (_SELECTED_COLOR, "Selected pair"),
    ]
    legend_html = "".join(
        f'<span><span class="sw" style="background:{escape(c)}"></span>'
        f'{escape(t)}</span>' for c, t in legend
    )
    detail_rows = [
        ("Positions (i, j)", "d-pos"),
        ("Residue IDs", "d-rid"),
        ("Amino acids", "d-aa"),
        ("Cα distance", "d-dist"),
        ("Classification", "d-cls"),
        ("Excluded by min separation", "d-excluded"),
        ("Missing Cα", "d-missing"),
    ]
    detail_html = "".join(
        f'<tr><th>{escape(label)}</th><td id="{rid}">-</td></tr>'
        for label, rid in detail_rows
    )

    data_json = _json_for_script(data)
    pdb_safe = _text_for_script(pdb_text)

    disclaimer = ("Selecting two nearby Cα atoms shows only their spatial "
                  "geometry in the supplied reference structure. It does not "
                  "establish a chemical interaction, binding, affinity, "
                  "molecular recognition, stability, folding, function, or "
                  "therapeutic relevance.")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(page_title)}</title>
<style>{_PAGE_CSS}</style>
</head>
<body>
<header>
<h1>{escape(page_title)}</h1>
<p>{escape(disclaimer)}</p>
</header>
<div class="layout">
  <section class="panel" id="panel3d">
    <h2>3D structure (chain {escape(data['chainId'])})</h2>
    <div class="controls">
      <button id="reset-btn" type="button">Reset pair selection</button>
    </div>
    <div id="{_VIEWER_DIV_ID}"></div>
  </section>
  <section class="panel" id="panel2d">
    <h2>Cα contact map</h2>
    {matrix_svg}
    <div class="legend">{legend_html}</div>
  </section>
  <section class="panel" id="detail">
    <h2>Selected pair</h2>
    <table><tbody>{detail_html}</tbody></table>
  </section>
</div>
<div id="tooltip" role="status" aria-live="polite"></div>
<p class="note">{escape(disclaimer)} Geometry is computed in Python; the 3D
panel renders via the 3Dmol.js CDN and is not fully offline.</p>
<script type="application/json" id="{_DATA_SCRIPT_ID}">{data_json}</script>
<script type="text/plain" id="{_PDB_SCRIPT_ID}">{pdb_safe}</script>
<script src="{_THREEDMOL_CDN}"></script>
<script>{_PAGE_JS}</script>
</body>
</html>
"""
