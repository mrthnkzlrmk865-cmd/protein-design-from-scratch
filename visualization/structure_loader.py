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


def _parse_float(s: str, default: float = 0.0) -> float:
    s = s.strip()
    if not s:
        return default
    try:
        return float(s)
    except ValueError:
        return default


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
        records.append({
            "name": name,
            "res_name": res_name,
            "chain_id": chain_id,
            "seq_num": seq_num,
            "icode": icode,
            "alt_loc": line[16:17],
            "element": element,
            "x": _parse_float(line[30:38]),
            "y": _parse_float(line[38:46]),
            "z": _parse_float(line[46:54]),
            "occupancy": _parse_float(line[54:60], 1.0),
            "b_factor": _parse_float(line[60:66], 0.0),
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
                "atom": idx("_atom_site.auth_atom_id", "_atom_site.label_atom_id"),
                "alt": idx("_atom_site.label_alt_id"),
                "comp": idx("_atom_site.auth_comp_id", "_atom_site.label_comp_id"),
                "chain": idx("_atom_site.auth_asym_id", "_atom_site.label_asym_id"),
                "seq": idx("_atom_site.auth_seq_id", "_atom_site.label_seq_id"),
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
            if None in (ci["atom"], ci["comp"], ci["chain"], ci["seq"],
                        ci["x"], ci["y"], ci["z"]):
                raise StructureParseError(
                    f"{source!r}: _atom_site loop is missing required columns"
                )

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
                group = toks[ci["group"]] if ci["group"] is not None else "ATOM"

                def _cif_val(key: str, default: str = "") -> str:
                    pos = ci[key]
                    if pos is None:
                        return default
                    v = toks[pos]
                    return default if v in (".", "?") else v

                seq_raw = _cif_val("seq")
                try:
                    seq_num = int(seq_raw)
                except ValueError:
                    continue
                icode = _cif_val("icode", " ") or " "
                records.append({
                    "name": toks[ci["atom"]],
                    "res_name": toks[ci["comp"]],
                    "chain_id": toks[ci["chain"]] or " ",
                    "seq_num": seq_num,
                    "icode": icode,
                    "alt_loc": _cif_val("alt", " ") or " ",
                    "element": _cif_val("elem"),
                    "x": _parse_float(toks[ci["x"]]),
                    "y": _parse_float(toks[ci["y"]]),
                    "z": _parse_float(toks[ci["z"]]),
                    "occupancy": _parse_float(_cif_val("occ", "1.0"), 1.0),
                    "b_factor": _parse_float(_cif_val("b", "0.0"), 0.0),
                    "is_hetatm": group == "HETATM",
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
