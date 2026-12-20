"""From-scratch PDB / mmCIF structure loader.

Parses experimental (or predicted) macromolecular structures into a small,
explicit object model that preserves the details residue mapping and a viewer
need: chain identifiers, author residue numbering, insertion codes, alternate
locations, and the per-residue atom list. No third-party parser is used
(consistent with the repo's from-scratch ethos and its dependency list).

Only the first model of a multi-model file is parsed (NMR ensembles and the
``pdbx_PDB_model_num`` column), which is the conventional default for a single
static view. Alternate locations are collapsed to one representative atom per
atom name (highest occupancy, ties broken by altloc order), and the set of
altloc identifiers seen in each residue is retained for reporting.

Nothing here interprets the structure biologically; it only reads coordinates
and identifiers as written in the file.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

# Standard three-letter -> one-letter amino-acid table (plus common modified
# residues mapped to their parent). This is a standard biochemistry constant,
# not model logic.
THREE_TO_ONE: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "C", "PYL": "K",
}

_UNKNOWN_ONE = "X"


class StructureParseError(ValueError):
    """Raised when a structure file is missing, empty, or cannot be parsed."""


@dataclass(frozen=True)
class ResidueId:
    """A residue's identity within a structure: chain + author number + icode.

    ``insertion_code`` is a single character; a space (" ") means none, matching
    the PDB convention. ResidueIds are hashable so they can key mappings.
    """

    chain_id: str
    seq_num: int
    insertion_code: str = " "

    def __str__(self) -> str:
        ic = self.insertion_code.strip()
        return f"{self.chain_id}/{self.seq_num}{ic}"

    @property
    def icode_clean(self) -> str:
        return self.insertion_code.strip()


@dataclass
class Atom:
    name: str
    element: str
    alt_loc: str
    x: float
    y: float
    z: float
    occupancy: float
    b_factor: float
    is_hetatm: bool
    serial: int | None = None


@dataclass
class Residue:
    res_id: ResidueId
    res_name: str  # three-letter (or whatever the file uses)
    atoms: list[Atom] = field(default_factory=list)
    is_hetero: bool = False
    alt_locs: set[str] = field(default_factory=set)

    @property
    def one_letter(self) -> str:
        return THREE_TO_ONE.get(self.res_name.upper(), _UNKNOWN_ONE)

    @property
    def is_standard_amino_acid(self) -> bool:
        return self.res_name.upper() in THREE_TO_ONE and not self.is_hetero

    def atom(self, name: str) -> Atom | None:
        for a in self.atoms:
            if a.name == name:
                return a
        return None


@dataclass
class Chain:
    chain_id: str
    residues: list[Residue] = field(default_factory=list)

    def residue_ids(self) -> list[ResidueId]:
        return [r.res_id for r in self.residues]

    def polymer_residues(self) -> list[Residue]:
        """Standard amino-acid residues, in file order (drops waters/ligands)."""
        return [r for r in self.residues if r.is_standard_amino_acid]

    def sequence_one_letter(self, standard_only: bool = True) -> str:
        residues = self.polymer_residues() if standard_only else self.residues
        return "".join(r.one_letter for r in residues)

    def __len__(self) -> int:
        return len(self.residues)


@dataclass
class Structure:
    chains: dict[str, Chain]
    source_path: str
    fmt: str  # "pdb" or "mmcif"

    def chain_ids(self) -> list[str]:
        return list(self.chains.keys())

    def get_chain(self, chain_id: str) -> Chain:
        if chain_id not in self.chains:
            raise StructureParseError(
                f"chain {chain_id!r} not found; available chains: "
                f"{self.chain_ids()}"
            )
        return self.chains[chain_id]

    def n_residues(self) -> int:
        return sum(len(c) for c in self.chains.values())


# --------------------------------------------------------------------------- #
# Shared assembly: ordered atoms -> chains/residues, altloc collapse
# --------------------------------------------------------------------------- #


def _assemble(records: list[dict], source: str, fmt: str) -> Structure:
    """Build a Structure from a flat list of parsed atom records (file order)."""
    chains: dict[str, Chain] = {}
    # residue lookup keyed by (chain, seq_num, icode, res_name, hetflag)
    res_index: dict[tuple, Residue] = {}

    for rec in records:
        cid = rec["chain_id"]
        chain = chains.get(cid)
        if chain is None:
            chain = Chain(chain_id=cid)
            chains[cid] = chain

        rid = ResidueId(cid, rec["seq_num"], rec["icode"])
        key = (cid, rec["seq_num"], rec["icode"], rec["res_name"], rec["is_hetatm"])
        residue = res_index.get(key)
        if residue is None:
            residue = Residue(
                res_id=rid, res_name=rec["res_name"],
                is_hetero=rec["is_hetatm"],
            )
            res_index[key] = residue
            chain.residues.append(residue)

        alt = rec["alt_loc"]
        if alt.strip():
            residue.alt_locs.add(alt)

        # Collapse alternate locations: keep the highest-occupancy atom per
        # atom name. Deterministic: later equal-occupancy altlocs do not replace.
        existing = residue.atom(rec["name"])
        new_atom = Atom(
            name=rec["name"], element=rec["element"], alt_loc=alt,
            x=rec["x"], y=rec["y"], z=rec["z"],
            occupancy=rec["occupancy"], b_factor=rec["b_factor"],
            is_hetatm=rec["is_hetatm"], serial=rec.get("serial"),
        )
        if existing is None:
            residue.atoms.append(new_atom)
        elif new_atom.occupancy > existing.occupancy:
            residue.atoms[residue.atoms.index(existing)] = new_atom

    if not chains or all(len(c) == 0 for c in chains.values()):
        raise StructureParseError(
            f"no residues parsed from {source!r}; the file contains no usable "
            f"ATOM/HETATM records (is it empty or not a structure file?)"
        )
    return Structure(chains=chains, source_path=source, fmt=fmt)


# --------------------------------------------------------------------------- #
# PDB parsing
# --------------------------------------------------------------------------- #


def _parse_coord(s: str, axis: str, source: str, context: str) -> float:
    """Strictly parse a mandatory atomic coordinate.

    A blank, non-numeric, or non-finite (NaN/inf) value is rejected with a
    ``StructureParseError`` naming the source and atom/residue. A malformed
    coordinate is never silently turned into 0.0 (an atom at the origin).
    """
    raw = s.strip()
    if not raw:
        raise StructureParseError(
            f"{source}: missing mandatory {axis} coordinate for {context}"
        )
    try:
        value = float(raw)
    except ValueError:
        raise StructureParseError(
            f"{source}: non-numeric {axis} coordinate {raw!r} for {context}"
        ) from None
    if not math.isfinite(value):
        raise StructureParseError(
            f"{source}: non-finite {axis} coordinate {raw!r} for {context}"
        )
    return value


def _parse_optional_float(
    s: str, default: float, field_name: str, source: str, context: str
) -> float:
    """Parse an optional numeric field (occupancy / B-factor).

    Policy: a blank field takes the documented ``default``; a *non-blank* but
    unparseable or non-finite value is rejected with a ``StructureParseError``
    (it is not silently defaulted).
    """
    raw = s.strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise StructureParseError(
            f"{source}: invalid {field_name} value {raw!r} for {context}"
        ) from None
    if not math.isfinite(value):
        raise StructureParseError(
            f"{source}: non-finite {field_name} value {raw!r} for {context}"
        )
    return value


def parse_pdb(text: str, source: str = "<pdb>") -> Structure:
    """Parse PDB-format text. First model only (stops at first ENDMDL)."""
    records: list[dict] = []
    for line in text.splitlines():
        rec_type = line[0:6].strip()
        if rec_type == "ENDMDL":
            break  # only the first model
        if rec_type not in ("ATOM", "HETATM"):
            continue
        # Columns per the PDB format spec (1-indexed in the spec; 0-indexed here).
        name = line[12:16].strip()
        if not name:
            continue
        res_name = line[17:20].strip()
        chain_id = line[21].strip() or " "
        seq_field = line[22:26].strip()
        try:
            seq_num = int(seq_field)
        except ValueError:
            continue  # cannot place a residue without a number
        icode = line[26:27]
        if icode == "":
            icode = " "
        element = line[76:78].strip() if len(line) >= 78 else ""
        if not element:
            # Fall back to the atom-name heuristic (first alpha char(s)).
            element = "".join(ch for ch in name if ch.isalpha())[:2]
        try:
            serial = int(line[6:11])
        except ValueError:
            serial = None
        context = (
            f"atom {name} of {res_name} {chain_id}/{seq_num}{icode.strip()}"
        )
        records.append({
            "name": name,
            "res_name": res_name,
            "chain_id": chain_id,
            "seq_num": seq_num,
            "icode": icode,
            "alt_loc": line[16:17],
            "element": element,
            "x": _parse_coord(line[30:38], "X", source, context),
            "y": _parse_coord(line[38:46], "Y", source, context),
            "z": _parse_coord(line[46:54], "Z", source, context),
            "occupancy": _parse_optional_float(
                line[54:60], 1.0, "occupancy", source, context),
            "b_factor": _parse_optional_float(
                line[60:66], 0.0, "B-factor", source, context),
            "is_hetatm": rec_type == "HETATM",
            "serial": serial,
        })
    if not records:
        raise StructureParseError(
            f"no ATOM/HETATM records found in {source!r}; not a valid PDB file?"
        )
    return _assemble(records, source, "pdb")


# --------------------------------------------------------------------------- #
# mmCIF parsing (the _atom_site loop)
# --------------------------------------------------------------------------- #


def _tokenize_cif_line(line: str) -> list[str]:
    """Split a CIF data line into tokens, honoring single/double quotes."""
    tokens: list[str] = []
    i, n = 0, len(line)
    while i < n:
        ch = line[i]
        if ch in " \t":
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            start = i
            while i < n and line[i] != quote:
                i += 1
            tokens.append(line[start:i])
            i += 1  # skip closing quote
        else:
            start = i
            while i < n and line[i] not in " \t":
                i += 1
            tokens.append(line[start:i])
    return tokens


def parse_mmcif(text: str, source: str = "<mmcif>") -> Structure:
    """Parse the ``_atom_site`` loop of an mmCIF file. First model only.

    Supports the standard single-row-per-atom ``loop_`` layout. Multi-line
    (semicolon) text fields are not expected inside ``_atom_site`` and are not
    specially handled.
    """
    lines = text.splitlines()
    i, n = 0, len(lines)
    records: list[dict] = []

    while i < n:
        line = lines[i]
        if line.strip() == "loop_":
            # Collect the column names that follow.
            j = i + 1
            columns: list[str] = []
            while j < n and lines[j].strip().startswith("_"):
                columns.append(lines[j].strip())
                j += 1
            if not any(c.startswith("_atom_site.") for c in columns):
                i = j
                continue
            col_index = {c: k for k, c in enumerate(columns)}

            def idx(*names: str) -> int | None:
                for nm in names:
                    if nm in col_index:
                        return col_index[nm]
                return None

            ci = {
                "group": idx("_atom_site.group_PDB"),
                "atom_auth": idx("_atom_site.auth_atom_id"),
                "atom_label": idx("_atom_site.label_atom_id"),
                "alt": idx("_atom_site.label_alt_id"),
                "comp_auth": idx("_atom_site.auth_comp_id"),
                "comp_label": idx("_atom_site.label_comp_id"),
                "chain_auth": idx("_atom_site.auth_asym_id"),
                "chain_label": idx("_atom_site.label_asym_id"),
                "seq_auth": idx("_atom_site.auth_seq_id"),
                "seq_label": idx("_atom_site.label_seq_id"),
                "icode": idx("_atom_site.pdbx_PDB_ins_code"),
                "x": idx("_atom_site.Cartn_x"),
                "y": idx("_atom_site.Cartn_y"),
                "z": idx("_atom_site.Cartn_z"),
                "occ": idx("_atom_site.occupancy"),
                "b": idx("_atom_site.B_iso_or_equiv"),
                "elem": idx("_atom_site.type_symbol"),
                "model": idx("_atom_site.pdbx_PDB_model_num"),
                "serial": idx("_atom_site.id"),
            }
            # Each required field needs at least one of its author/label columns.
            _required = {
                "atom identifier": (ci["atom_auth"], ci["atom_label"]),
                "component name": (ci["comp_auth"], ci["comp_label"]),
                "chain identifier": (ci["chain_auth"], ci["chain_label"]),
                "residue sequence number": (ci["seq_auth"], ci["seq_label"]),
            }
            missing = [nm for nm, (a, lab) in _required.items()
                       if a is None and lab is None]
            if missing or None in (ci["x"], ci["y"], ci["z"]):
                raise StructureParseError(
                    f"{source!r}: _atom_site loop is missing required columns: "
                    f"{missing or ['coordinates']}"
                )

            def _tok(toks: list[str], pos: int | None) -> str | None:
                """A token's value, or None if absent/'.'/'?'/empty."""
                if pos is None:
                    return None
                v = toks[pos]
                return None if v in (".", "?", "") else v

            def _resolve(toks: list[str], auth_pos: int | None,
                         label_pos: int | None) -> str | None:
                """Row-level author/label fallback for a string field: author
                value when present and valid, otherwise the label value (else
                None). Used for atom name, component name and chain id -- any
                non-empty, non-'.'/'?' token is accepted."""
                v = _tok(toks, auth_pos)
                return v if v is not None else _tok(toks, label_pos)

            def _resolve_int(toks: list[str], auth_pos: int | None,
                             label_pos: int | None) -> int | None:
                """Row-level author/label fallback for an INTEGER field (the
                residue sequence number). The author value is preferred only when
                it actually parses as an integer; a non-empty but non-numeric
                author value (e.g. 'abc') does not block fallback to a valid
                label value. Returns None if neither yields an integer."""
                for pos in (auth_pos, label_pos):
                    v = _tok(toks, pos)
                    if v is None:
                        continue
                    try:
                        return int(v)
                    except ValueError:
                        continue
                return None

            first_model: str | None = None
            k = j
            while k < n:
                row = lines[k]
                stripped = row.strip()
                if stripped == "" or stripped.startswith("#") or \
                        stripped.startswith("loop_") or stripped.startswith("_") or \
                        stripped.startswith("data_"):
                    break
                toks = _tokenize_cif_line(row)
                k += 1
                if len(toks) < len(columns):
                    continue
                if ci["model"] is not None:
                    model = toks[ci["model"]]
                    if first_model is None:
                        first_model = model
                    elif model != first_model:
                        break  # only the first model

                # Required fields, with per-row author/label resolution. The
                # sequence number is resolved with integer-specific validation so
                # a non-numeric author value falls back to a valid label value.
                atom_name = _resolve(toks, ci["atom_auth"], ci["atom_label"])
                comp = _resolve(toks, ci["comp_auth"], ci["comp_label"])
                chain_val = _resolve(toks, ci["chain_auth"], ci["chain_label"])
                seq_num = _resolve_int(toks, ci["seq_auth"], ci["seq_label"])
                # If neither author nor label supplies a valid required value, the
                # row is malformed -> skip it (documented policy); never fabricate
                # a residue number.
                if None in (atom_name, comp, chain_val) or seq_num is None:
                    continue

                grp = _tok(toks, ci["group"]) or "ATOM"
                icode = _tok(toks, ci["icode"]) or " "
                alt = _tok(toks, ci["alt"]) or " "
                element = _tok(toks, ci["elem"]) or ""
                context = f"atom {atom_name} of {comp} {chain_val}/{seq_num}"
                occ_raw = _tok(toks, ci["occ"])
                b_raw = _tok(toks, ci["b"])
                records.append({
                    "name": atom_name,
                    "res_name": comp,
                    "chain_id": chain_val,
                    "seq_num": seq_num,
                    "icode": icode,
                    "alt_loc": alt,
                    "element": element,
                    "x": _parse_coord(toks[ci["x"]], "X", source, context),
                    "y": _parse_coord(toks[ci["y"]], "Y", source, context),
                    "z": _parse_coord(toks[ci["z"]], "Z", source, context),
                    "occupancy": _parse_optional_float(
                        occ_raw or "", 1.0, "occupancy", source, context),
                    "b_factor": _parse_optional_float(
                        b_raw or "", 0.0, "B-factor", source, context),
                    "is_hetatm": grp == "HETATM",
                    "serial": None,
                })
            i = k
            continue
        i += 1

    if not records:
        raise StructureParseError(
            f"no _atom_site records found in {source!r}; not a valid mmCIF file?"
        )
    return _assemble(records, source, "mmcif")


# --------------------------------------------------------------------------- #
# Normalized model serialization (for a consistent viewer input)
# --------------------------------------------------------------------------- #


def _fmt_fixed(value: float, spec: str, width: int, field: str,
               context: str) -> str:
    """Format ``value`` with ``spec`` and require it to fit ``width`` columns.

    Raises ``StructureParseError`` (naming the field and atom/residue) instead of
    truncating, so a value is never silently altered to fit a PDB field. A
    non-finite value (NaN / +inf / -inf) is rejected up front: Python formats
    these as "nan"/"inf"/"-inf", some of which fit a PDB field width, so the
    width check alone would let an invalid number through. This is the single
    shared boundary for every serialized numeric field (X/Y/Z, occupancy,
    B-factor), so the guard applies to all of them consistently.
    """
    if not math.isfinite(value):
        raise StructureParseError(
            f"cannot render {field} {value!r} for {context}: value is not finite "
            f"(NaN/inf are not valid PDB numeric fields)"
        )
    s = format(value, spec)
    if len(s) > width:
        raise StructureParseError(
            f"cannot render {field} {value!r} for {context}: formatted value "
            f"{s!r} exceeds the {width}-character PDB field"
        )
    return s


def structure_to_pdb(structure: Structure) -> str:
    """Serialize the parser's *selected* atoms back to minimal PDB text.

    This is how the viewer gets a model whose atoms are exactly the ones the
    parser kept (one representative atom per name after the deterministic
    highest-occupancy alternate-location collapse). Feeding this to 3Dmol.js --
    instead of the original raw file -- guarantees that what is rendered matches
    what the parser selected, rather than relying on 3Dmol.js's own (version-
    dependent, undocumented-here) alternate-location handling.

    The collapse has already removed alternate locations, so every atom is
    written with a blank altLoc. Atom serials are renumbered 1..N.

    Every field is **validated, never truncated or wrapped**. The classic PDB
    format is fixed-width, so a value that cannot be written faithfully raises a
    ``StructureParseError`` naming the atom/residue and the field:

      * X/Y/Z must each format (``%.3f``) within the 8-character coordinate field
        (so roughly -999.999 .. 9999.999);
      * occupancy and B-factor must format (``%.2f``) within their 6-character
        fields;
      * there must be at most 99999 atoms (the 5-character serial field; no wrap
        or duplication);
      * an insertion code must be at most one character;
      * an atom name must fit 4 characters, a residue name 3, an element 2;
      * a chain ID must be exactly one character.

    The loader itself still parses structures outside these bounds (e.g. mmCIF
    numbering); only this normalized render path rejects what it cannot
    serialize. (The GB1 reference and all shipped fixtures are within range.)
    """
    lines: list[str] = []
    serial = 0
    for cid, chain in structure.chains.items():
        if len(cid) != 1:
            raise StructureParseError(
                f"cannot render chain id {cid!r}: the normalized PDB model "
                f"supports single-character chain IDs only"
            )
        wrote_polymer = False
        for residue in chain.residues:
            rid = residue.res_id
            icode = rid.icode_clean
            base_ctx = f"{residue.res_name} {cid}/{rid.seq_num}{icode}"
            if not (0 <= rid.seq_num <= 9999):
                raise StructureParseError(
                    f"cannot render residue number {rid.seq_num} in chain {cid}: "
                    f"outside the PDB 0..9999 residue-sequence field"
                )
            if len(icode) > 1:
                raise StructureParseError(
                    f"cannot render insertion code {icode!r} for {base_ctx}: "
                    f"the PDB insertion-code field is a single column"
                )
            if len(residue.res_name) > 3:
                raise StructureParseError(
                    f"cannot render residue name {residue.res_name!r} for "
                    f"{base_ctx}: exceeds the 3-character PDB residue-name field"
                )
            for atom in residue.atoms:
                serial += 1
                ctx = f"atom {atom.name} of {base_ctx}"
                if serial > 99999:
                    raise StructureParseError(
                        f"cannot render structure: more than 99999 atoms exceed "
                        f"the 5-character PDB serial field (reached {ctx})"
                    )
                name = atom.name
                if len(name) > 4:
                    raise StructureParseError(
                        f"cannot render atom name {name!r} for {ctx}: exceeds the "
                        f"4-character PDB atom-name field"
                    )
                elem = (atom.element or "").strip()
                if len(elem) > 2:
                    raise StructureParseError(
                        f"cannot render element {elem!r} for {ctx}: exceeds the "
                        f"2-character PDB element field"
                    )
                xs = _fmt_fixed(atom.x, ".3f", 8, "X coordinate", ctx)
                ys = _fmt_fixed(atom.y, ".3f", 8, "Y coordinate", ctx)
                zs = _fmt_fixed(atom.z, ".3f", 8, "Z coordinate", ctx)
                occs = _fmt_fixed(atom.occupancy, ".2f", 6, "occupancy", ctx)
                bs = _fmt_fixed(atom.b_factor, ".2f", 6, "B-factor", ctx)
                # Atom name convention: a name of <=3 chars is shifted one column
                # right; a 4-char name fills the field.
                name_field = name.ljust(4) if len(name) == 4 else (" " + name).ljust(4)
                rec = "HETATM" if atom.is_hetatm else "ATOM  "
                line = list(" " * 80)
                line[0:6] = list(rec)
                line[6:11] = list(f"{serial:>5}")
                line[12:16] = list(name_field)
                line[16] = " "  # altLoc (collapsed)
                line[17:20] = list(f"{residue.res_name:>3}")
                line[21] = cid
                line[22:26] = list(f"{rid.seq_num:>4}")
                line[26] = icode if icode else " "
                line[30:38] = list(f"{xs:>8}")
                line[38:46] = list(f"{ys:>8}")
                line[46:54] = list(f"{zs:>8}")
                line[54:60] = list(f"{occs:>6}")
                line[60:66] = list(f"{bs:>6}")
                line[76:78] = list(f"{elem:>2}")
                lines.append("".join(line).rstrip())
                if not atom.is_hetatm:
                    wrote_polymer = True
        if wrote_polymer:
            lines.append("TER")
    lines.append("END")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


_PDB_EXTS = {".pdb", ".ent"}
_CIF_EXTS = {".cif", ".mmcif"}


def _detect_format(path: Path, text: str) -> str:
    ext = path.suffix.lower()
    if ext in _PDB_EXTS:
        return "pdb"
    if ext in _CIF_EXTS:
        return "mmcif"
    # Content sniff: mmCIF files begin with a data_ block / contain _atom_site.
    head = text.lstrip()[:4096]
    if head.startswith("data_") or "_atom_site." in head or "loop_" in head:
        return "mmcif"
    if head[:6] in ("HEADER", "ATOM  ", "HETATM", "REMARK", "TITLE ", "COMPND") or \
            head.startswith(("ATOM", "HETATM", "MODEL", "CRYST1")):
        return "pdb"
    raise StructureParseError(
        f"cannot determine structure format of {path} from extension or content; "
        f"use a .pdb/.ent or .cif/.mmcif file"
    )


def load_structure(path: str | Path, fmt: str | None = None) -> Structure:
    """Load a structure from a PDB or mmCIF file.

    ``fmt`` forces "pdb" or "mmcif"; otherwise it is inferred from the extension
    and then the content. Raises ``StructureParseError`` for a missing path, a
    non-file, an empty file, an unknown format, or a file with no parseable
    atom records.
    """
    path = Path(path)
    if not path.exists():
        raise StructureParseError(f"structure file does not exist: {path}")
    if not path.is_file():
        raise StructureParseError(f"not a file: {path}")
    try:
        text = path.read_text()
    except (OSError, UnicodeDecodeError) as e:
        raise StructureParseError(f"could not read {path}: {e}") from e
    if not text.strip():
        raise StructureParseError(f"structure file is empty: {path}")

    fmt = (fmt or _detect_format(path, text)).lower()
    if fmt == "pdb":
        return parse_pdb(text, source=str(path))
    if fmt in ("mmcif", "cif"):
        return parse_mmcif(text, source=str(path))
    raise StructureParseError(f"unsupported format: {fmt!r} (use 'pdb' or 'mmcif')")
