"""Interactive 3D viewer built on py3Dmol, exported to HTML.

Wraps py3Dmol (requirements pin ``>=3.0.0,<4``; tested with 3.0.0, which provides the
``write_html`` export API) to render a cartoon/ribbon view with chain-aware
coloring, a configurable background, a sensible initial camera (fit-to-view),
and residue highlighting either by explicit structure ``ResidueId`` or by
reference-sequence position (via a ``MappingResult``). Rotation and zoom are
provided interactively by the 3Dmol.js viewer in the generated HTML.

All chain/residue references are validated against the parsed structure, so a
request for a chain or residue that does not exist raises a clear ``ViewerError``
rather than silently producing an empty highlight. For a multi-chain structure,
sequence mapping requires an explicit chain -- the viewer never guesses.

Alternate-location policy: the high-level ``visualize_structure`` feeds 3Dmol a
*normalized* model built from the parser's selected atoms
(``structure_loader.structure_to_pdb``), i.e. the single highest-occupancy atom
per name after the loader's deterministic collapse. It does not hand 3Dmol the
raw file and rely on 3Dmol.js's own alternate-location handling, so the rendered
conformer is exactly the one the parser chose.

Offline behavior: ``write_html`` embeds the molecular model inline, but the
generated page loads the 3Dmol.js library from a CDN
(``cdn.jsdelivr.net``). The HTML is therefore self-contained in *data* but
requires an internet connection to render; it is not fully offline.

Rendering a structure is a visualization act only: it does not validate folding,
stability, binding, or function, and no such claim should be made from a view.
"""

from __future__ import annotations

import math
from pathlib import Path

import py3Dmol  # requirements.txt pins >=3.0.0,<4; tested with 3.0.0 (write_html API)

from .structure_loader import (
    Structure,
    ResidueId,
    load_structure,
    structure_to_pdb,
)
from .residue_mapping import MappingResult, map_sequence_to_structure

# The viewer depends on py3Dmol's ``view.write_html(file_object, fullpage=...)``
# export API. Only versions at or above the pinned minimum are claimed to work;
# the minimum equals the lowest version actually verified here (via a real
# export smoke test), rather than an untested lower bound.
TESTED_PY3DMOL_VERSION = "3.0.0"
MIN_PY3DMOL_VERSION = "3.0.0"

# Cache for the one-time real-export smoke test (None = not yet run).
_WRITE_HTML_VERIFIED: bool = False


def _smoke_test_write_html() -> None:
    """Prove, once, that the installed py3Dmol actually supports the required
    ``write_html(file_object, fullpage=...)`` calling convention.

    A plain ``hasattr`` check only proves the attribute exists, not that it
    accepts a file object and the ``fullpage`` keyword. This performs a real
    minimal export to an in-memory buffer and converts any failure into a clear
    ``ViewerError``. The result is cached so the probe runs at most once.
    """
    global _WRITE_HTML_VERIFIED
    if _WRITE_HTML_VERIFIED:
        return
    import io
    try:
        probe = py3Dmol.view(width=10, height=10)
        buf = io.StringIO()
        probe.write_html(buf, fullpage=True)  # the exact signature we rely on
        if not buf.getvalue():
            raise ValueError("write_html produced no output")
    except ViewerError:
        raise
    except Exception as exc:  # unsupported signature / broken export
        installed = getattr(py3Dmol, "__version__", "unknown")
        raise ViewerError(
            f"the installed py3Dmol (version {installed}) does not support the "
            "required write_html(file_object, fullpage=...) export convention: "
            f"{exc}; install py3Dmol>={MIN_PY3DMOL_VERSION} (tested with "
            f"{TESTED_PY3DMOL_VERSION})"
        ) from exc
    _WRITE_HTML_VERIFIED = True


def _ensure_write_html(view: "py3Dmol.view") -> None:
    """Fail clearly if the installed py3Dmol lacks a usable HTML-export API.

    Verifies that ``write_html`` exists and is callable on this view, then runs a
    cached real-export smoke test confirming the file-object/``fullpage``
    signature actually works.
    """
    fn = getattr(view, "write_html", None)
    if not callable(fn):
        installed = getattr(py3Dmol, "__version__", "unknown")
        raise ViewerError(
            f"the installed py3Dmol (version {installed}) does not provide a "
            f"callable 'write_html' export API; install "
            f"py3Dmol>={MIN_PY3DMOL_VERSION} (tested with "
            f"{TESTED_PY3DMOL_VERSION})"
        )
    _smoke_test_write_html()

# A readable, colorblind-friendly-ish qualitative palette for per-chain coloring.
_CHAIN_PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
    "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD",
]
_DEFAULT_HIGHLIGHT = "#E8000B"


class ViewerError(ValueError):
    """Raised for an invalid viewer request (unknown chain/residue, etc.)."""


def _fmt_for_3dmol(fmt: str) -> str:
    return {"pdb": "pdb", "mmcif": "cif", "cif": "cif"}.get(fmt.lower(), "pdb")


class StructureViewer:
    """Build and export an interactive 3D view of a parsed structure."""

    def __init__(
        self,
        structure: Structure,
        raw_text: str,
        fmt: str,
        width: int = 900,
        height: int = 650,
        background: str = "white",
    ):
        self.structure = structure
        self.raw_text = raw_text
        self.fmt = fmt
        self.width = width
        self.height = height
        self.background = background
        self._view = py3Dmol.view(width=width, height=height)
        self._view.addModel(raw_text, _fmt_for_3dmol(fmt))
        self._view.setBackgroundColor(background)
        self._shown_chains: list[str] = list(structure.chain_ids())

    # -- base representation -------------------------------------------------- #

    def set_base_style(
        self,
        chain: str | None = None,
        representation: str = "cartoon",
        single_chain_color: str = "spectrum",
    ) -> "StructureViewer":
        """Cartoon/ribbon base style with chain-aware coloring.

        If ``chain`` is given it must exist; only that chain is shown (colored
        N->C by ``single_chain_color``). Otherwise every chain is shown, each in
        its own palette color.
        """
        if representation not in ("cartoon", "ribbon"):
            raise ViewerError("representation must be 'cartoon' or 'ribbon'")
        rep = "cartoon"  # 3Dmol draws ribbons via the cartoon style
        style_kind = {"ribbon": {"style": "ribbon"}, "cartoon": {}}[representation]

        self._view.setStyle({}, {})  # clear
        if chain is not None:
            self.structure.get_chain(chain)  # validates existence
            self._shown_chains = [chain]
            self._view.setStyle(
                {"chain": chain},
                {rep: {"color": single_chain_color, **style_kind}},
            )
        else:
            self._shown_chains = list(self.structure.chain_ids())
            for k, cid in enumerate(self._shown_chains):
                color = _CHAIN_PALETTE[k % len(_CHAIN_PALETTE)]
                self._view.setStyle(
                    {"chain": cid}, {rep: {"color": color, **style_kind}}
                )
        return self

    # -- highlighting --------------------------------------------------------- #

    def _residue_selector(self, res_id: ResidueId) -> dict:
        sel: dict = {"chain": res_id.chain_id, "resi": res_id.seq_num}
        if res_id.icode_clean:
            sel["icode"] = res_id.icode_clean
        return sel

    def highlight_residues(
        self,
        residue_ids: list[ResidueId],
        color: str = _DEFAULT_HIGHLIGHT,
        add_sticks: bool = True,
        label: bool = False,
    ) -> "StructureViewer":
        """Emphasize explicit structure residues (validated to exist)."""
        for rid in residue_ids:
            chain = self.structure.get_chain(rid.chain_id)  # validates chain
            exists = any(r.res_id == rid for r in chain.residues)
            if not exists:
                raise ViewerError(
                    f"residue {rid} does not exist in the structure "
                    f"(chain {rid.chain_id} has "
                    f"{len(chain.residues)} residues)"
                )
            sel = self._residue_selector(rid)
            self._view.addStyle(sel, {"cartoon": {"color": color}})
            if add_sticks:
                self._view.addStyle(sel, {"stick": {"color": color}})
            if label:
                res = next(r for r in chain.residues if r.res_id == rid)
                self._view.addResLabels(
                    sel, {"fontSize": 11, "showBackground": True,
                          "backgroundColor": color, "fontColor": "white"}
                )
        return self

    def highlight_sequence_positions(
        self,
        positions: list[int],
        mapping: MappingResult,
        color: str = _DEFAULT_HIGHLIGHT,
        add_sticks: bool = True,
        label: bool = False,
    ) -> tuple["StructureViewer", list[int]]:
        """Highlight residues by 1-based reference-sequence position.

        Returns (self, unmapped_positions). Positions with no mapped residue are
        reported, not silently dropped onto a wrong residue.
        """
        resolved: list[ResidueId] = []
        unmapped: list[int] = []
        for p in positions:
            if p in mapping.pairs:
                resolved.append(mapping.pairs[p])
            else:
                unmapped.append(p)
        if resolved:
            self.highlight_residues(resolved, color=color,
                                    add_sticks=add_sticks, label=label)
        return self, unmapped

    # -- Cα markers ----------------------------------------------------------- #

    def _resolve_ca(self, res_id: ResidueId):
        """The parser-selected Cα atom for ``res_id``.

        Resolves through the parsed structure (never guessed PDB numbering): the
        chain must exist (else ``StructureParseError``), the residue must exist
        and carry a Cα atom (else ``ViewerError``).
        """
        chain = self.structure.get_chain(res_id.chain_id)  # validates chain
        residue = next((r for r in chain.residues if r.res_id == res_id), None)
        if residue is None:
            raise ViewerError(
                f"residue {res_id} does not exist in the structure "
                f"(chain {res_id.chain_id} has {len(chain.residues)} residues)"
            )
        ca = residue.atom("CA")
        if ca is None:
            raise ViewerError(
                f"residue {res_id} has no Cα atom; cannot place a Cα marker"
            )
        return ca

    def add_ca_spheres(
        self,
        residue_ids: list[ResidueId],
        radius: float = 0.8,
        color: str = _DEFAULT_HIGHLIGHT,
        opacity: float = 1.0,
        label: bool = False,
    ) -> "StructureViewer":
        """Draw a sphere marker at each residue's parser-selected Cα atom.

        Coordinates are resolved from the parsed structure by ``ResidueId`` (not
        from guessed numbering). A missing chain raises ``StructureParseError``;
        a missing residue or missing Cα raises ``ViewerError`` -- a marker is
        never drawn at a fabricated or missing coordinate. ``radius`` must be
        finite and positive; ``opacity`` must be finite in [0, 1]; ``color``
        must be a non-empty string.
        """
        if not isinstance(radius, (int, float)) or isinstance(radius, bool) \
                or not math.isfinite(radius) or radius <= 0:
            raise ViewerError(f"sphere radius must be finite and positive, "
                              f"got {radius!r}")
        if not isinstance(opacity, (int, float)) or isinstance(opacity, bool) \
                or not math.isfinite(opacity) or not (0.0 <= opacity <= 1.0):
            raise ViewerError(f"sphere opacity must be finite in [0, 1], got "
                              f"{opacity!r}")
        if not isinstance(color, str) or not color:
            raise ViewerError(f"sphere color must be a non-empty string, got "
                              f"{color!r}")
        for rid in residue_ids:
            ca = self._resolve_ca(rid)
            self._view.addSphere({
                "center": {"x": ca.x, "y": ca.y, "z": ca.z},
                "radius": float(radius),
                "color": color,
                "opacity": float(opacity),
            })
            if label:
                self._view.addLabel(str(rid), {
                    "position": {"x": ca.x, "y": ca.y, "z": ca.z},
                    "fontSize": 11, "showBackground": True,
                    "backgroundColor": color, "fontColor": "white",
                })
        return self

    # -- camera / export ------------------------------------------------------ #

    def set_initial_orientation(self) -> "StructureViewer":
        """A useful initial camera: fit the shown structure to the view."""
        if len(self._shown_chains) == 1:
            self._view.zoomTo({"chain": self._shown_chains[0]})
        else:
            self._view.zoomTo()
        return self

    def to_html(self, out_path: str | Path, fullpage: bool = True) -> Path:
        """Write a standalone, browser-openable HTML file; returns its path."""
        out_path = Path(out_path)
        _ensure_write_html(self._view)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # py3Dmol's write_html accepts a writable file object (per its docstring);
        # we open it ourselves so the handle is closed deterministically (passing
        # a path string leaves py3Dmol's own handle open).
        with open(out_path, "w") as fh:
            self._view.write_html(fh, fullpage=fullpage)
        return out_path

    @property
    def view(self) -> "py3Dmol.view":
        return self._view


# --------------------------------------------------------------------------- #
# High-level convenience
# --------------------------------------------------------------------------- #


def visualize_structure(
    path: str | Path,
    out_html: str | Path,
    chain: str | None = None,
    sequence: str | None = None,
    highlight_positions: list[int] | None = None,
    highlight_residues: list[ResidueId] | None = None,
    representation: str = "cartoon",
    background: str = "white",
    width: int = 900,
    height: int = 650,
    label_highlights: bool = True,
    fullpage: bool = True,
) -> dict:
    """Load, (optionally) map, render, and export a structure view.

    Returns a report dict with the chain shown, mapping coverage (if a sequence
    was given), highlighted residues, unmapped highlight positions, and the
    output path. Raises ``StructureParseError``/``ViewerError`` on bad input.
    """
    structure = load_structure(path)
    # Render the parser's selected atoms (post altloc-collapse), not the raw
    # file, so the viewer and the parser agree on which atoms exist.
    model_text = structure_to_pdb(structure)

    viewer = StructureViewer(
        structure, model_text, "pdb",
        width=width, height=height, background=background,
    )
    viewer.set_base_style(chain=chain, representation=representation)

    report: dict = {
        "structure_path": str(path),
        "format": structure.fmt,
        "chains_in_file": structure.chain_ids(),
        "chain_shown": chain or "all",
        "highlighted_residues": [],
        "unmapped_highlight_positions": [],
        "mapping": None,
        "output_html": None,
    }

    mapping: MappingResult | None = None
    if sequence is not None:
        if chain is None:
            # Auto-selection is acceptable only for a single-chain structure.
            # For a multi-chain structure, refuse to guess which chain the
            # sequence belongs to (a silent wrong-chain mapping is worse than an
            # error).
            chain_ids = structure.chain_ids()
            if len(chain_ids) != 1:
                raise ViewerError(
                    f"structure has multiple chains ({chain_ids}); an explicit "
                    "chain is required for sequence mapping (no chain is chosen "
                    "automatically for a multi-chain structure)"
                )
            target_chain = structure.get_chain(chain_ids[0])
        else:
            target_chain = structure.get_chain(chain)  # validates existence
        mapping = map_sequence_to_structure(sequence, target_chain)
        report["mapping"] = {
            "chain_id": mapping.chain_id,
            "coverage": mapping.coverage,
            "n_mapped": mapping.n_mapped,
            "n_positions": len(sequence),
            "unmapped": mapping.unmapped,
            "mismatches": mapping.mismatches,
            "n_structure_uncovered": len(mapping.structure_only),
            # Alignment ambiguity (phase 3.2): positions not uniquely placed
            # across equally optimal alignments. Distinct from unmapped and
            # mismatched.
            "ambiguous_positions": mapping.ambiguous_positions,
            "n_ambiguous": mapping.n_ambiguous,
            "ambiguous_gap_positions": mapping.ambiguous_gap_positions,
            "alternative_residues_by_position": {
                p: [str(r) for r in residues]
                for p, residues in mapping.alternative_residues_by_position.items()
            },
        }

    if highlight_positions:
        if mapping is None:
            raise ViewerError(
                "highlight_positions requires a 'sequence' to map positions to "
                "structure residues"
            )
        _, unmapped = viewer.highlight_sequence_positions(
            highlight_positions, mapping, label=label_highlights
        )
        report["unmapped_highlight_positions"] = unmapped
        report["highlighted_residues"] = [
            str(mapping.pairs[p]) for p in highlight_positions if p in mapping.pairs
        ]

    if highlight_residues:
        viewer.highlight_residues(highlight_residues, label=label_highlights)
        report["highlighted_residues"].extend(str(r) for r in highlight_residues)

    viewer.set_initial_orientation()
    out = viewer.to_html(out_html, fullpage=fullpage)
    report["output_html"] = str(out)
    return report
