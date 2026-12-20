# 3D Protein Structure Visualization (Phase 3)

A small, reusable package (`visualization/`) for loading an experimental protein
structure, mapping a reference sequence onto its observed residues, highlighting
positions of interest, and rendering an **interactive 3D view** to a standalone
HTML file openable in any browser.

> **Scope and interpretation disclaimer.** This milestone is strictly a
> reproducible *visualization and structure-data infrastructure* milestone.
> **A correct 3D visualization does not validate folding, stability, binding
> affinity, or biological function. Do not make structural or functional claims
> based on the appearance of a rendered structure.** Nothing in this package
> performs structure prediction, folding optimization, docking, binding-affinity
> estimation, sequence design, or mutation/escape analysis.

---

## 1. Reference structure: source and provenance

| Property | Value |
|---|---|
| File | `data/pdb_cache/1PGB.pdb` (shipped in the repo) |
| PDB accession | **1PGB** |
| Experimental vs predicted | **Experimental** (X-ray crystallography) |
| Molecule | B1 immunoglobulin-binding domain of streptococcal protein G ("GB1") |
| Chain used | **A** (the single polymer chain) |
| Modeled residues | **56 residues, numbered 1–56, contiguous** |
| Gaps / missing residues | none |
| Insertion codes | none |
| Alternate locations (altlocs) | none |
| HETATM / ligands | none |
| UniProt cross-reference | P06654 (`SPG1_STRSG`), residues 228–282 per the file's `DBREF` |

Provenance was verified directly from the file:

- `HEADER` = "IMMUNOGLOBULIN BINDING PROTEIN"; `TITLE` references the
  "B1 IMMUNOGLOBULIN-BINDING DOMAIN OF STREPTOCOCCAL PROTEIN G" → experimental
  X-ray structure, not a prediction.
- Parsing the `ATOM` records confirms a single chain `A` with 56 Cα residues
  numbered 1–56, no gaps, no insertion codes, no altlocs, no `HETATM`.
- This matches the GB1 reference already used elsewhere in the project
  (`scripts/run_gb1_benchmark.py`), which is the canonical source of the
  wild-type sequence and variable positions (see §3).

GB1 is a well-characterised, **non-pathogen** model domain; it was chosen as the
reference target because its identity, chain, and residue numbering could all be
verified from the shipped file without inventing an accession or downloading
anything. Two other structures in `data/pdb_cache/` (`1SHG`, an SH3 domain, and
`2NAD`) are **not** GB1 and were rejected.

---

## 2. Sequence used for mapping

The reference wild-type sequence (56 aa), mirrored from
`scripts/run_gb1_benchmark.py` (`GB1_WT_SEQUENCE`):

```
MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE
```

A test (`TestCliProvenance`) asserts the CLI's copy of this sequence and the
variable positions stay in sync with the benchmark module, so the two can never
drift silently.

## 3. Numbering conventions and the GB1 quartet

For 1PGB chain A the structure numbering is an **identity** map to the reference
sequence position (position *i* ↔ residue number *i*), because the chain is
modeled contiguously as residues 1–56. This is a property of *this* file, not a
general assumption — see §4.

The four variable positions from the Wu et al. (2016) GB1 deep-mutational-
scanning dataset (`GB1_VARIABLE_POSITIONS_1INDEXED`) are:

| Sequence position | Residue (wild type) |
|---|---|
| 39 | Val (V) |
| 40 | Asp (D) |
| 41 | Gly (G) |
| 54 | Val (V) |

These are the default highlighted positions when the CLI is run on the GB1
reference.

---

## 4. Sequence → structure residue mapping

**Position 1 of a sequence is not assumed to be PDB residue 1.** Mapping is done
by a global (Needleman–Wunsch) alignment between the reference one-letter
sequence and the chain's *observed* one-letter sequence, so it is robust to:

- **Offset numbering** — a chain whose first modeled residue is, e.g., number 10.
- **Missing residues** — a gap in the structure is reported as an *unmapped*
  sequence position; the mapping is **not** silently shifted to a neighbouring
  residue.
- **Insertion codes** — residues such as `52` and `52A` are preserved as
  distinct `ResidueId`s and can both receive mapped positions.
- **Sequence/structure mismatches** — a differing residue at an aligned position
  is recorded in `mismatches` (and, with `allow_mismatch=False`, treated as
  unmapped rather than mapped to the wrong residue).
- **Chain selection** — mapping is always against one chosen chain. For a
  **multi-chain** structure, an explicit chain is **required**: if a sequence is
  given without a chain and the structure has more than one chain,
  `visualize_structure` raises a `ViewerError` (and the CLI exits non-zero with
  a clear message) rather than silently mapping to the first chain. Automatic
  chain selection is allowed only when the structure has exactly one chain.
- **Alignment ambiguity in repetitive regions** — the mapping comes from a
  global (Needleman–Wunsch) alignment with deterministic tie-breaking, so it is
  reproducible run-to-run. In a highly repetitive region, though, several
  equal-scoring alignments can exist and the chosen one-to-one correspondence is
  only *one* such alignment. Mismatches, unmapped positions, and uncovered
  structure residues are reported so the correspondence is auditable, but the
  package does not claim a unique biologically-correct alignment where the
  sequence evidence is genuinely ambiguous. Prefer an explicit, trusted
  numbering (as for the GB1 reference) when exactness matters.

The result is a `MappingResult` with: `pairs` (sequence position → `ResidueId`),
`unmapped`, `mismatches`, `structure_only` (observed residues not covered by the
sequence), plus `coverage`/`n_mapped` and `residue_for_position()`.

For 1PGB chain A the coverage is **56/56 (1.000)** with no unmapped or
mismatched positions.

---

## 5. Package layout and API

```
visualization/
├── __init__.py            # public exports
├── structure_loader.py    # from-scratch PDB + mmCIF parser
├── residue_mapping.py      # sequence -> structure residue mapping
├── py3dmol_viewer.py       # interactive viewer -> standalone HTML
└── tests/                  # local, network-free tests + fixtures
scripts/view_gb1_structure.py   # CLI
```

Parsing is **from scratch** — no Biopython or gemmi. The only external
dependency is **py3Dmol** (already in `requirements.txt`). The project's research
core is untouched by this package.

### Loading — `structure_loader`

- `load_structure(path, fmt=None) -> Structure` — validates the path (exists, is
  a file, non-empty), detects the format from extension then content, and parses
  it. Raises `StructureParseError` on any invalid/empty/unsupported input.
- Supported formats: **PDB** (`.pdb`, `.ent`) and **mmCIF** (`.cif`, `.mmcif`).
- First model only for multi-model files; altlocs collapsed deterministically to
  the highest-occupancy atom per atom name (the set of altloc identifiers is
  still recorded on the residue).
- **mmCIF row-level author/label fallback.** For the atom identifier, component
  (residue) name, chain identifier, and residue sequence number, each *row* uses
  its `auth_*` value when present and valid, otherwise falls back to the
  corresponding `label_*` value. Author numbering is preserved whenever it is
  available. If a row supplies neither a valid author nor a valid label value
  for a required field (both `.`/`?`/absent), that row is **skipped** (a
  documented policy) — a residue number is never fabricated.
- **Strict coordinate validation.** The mandatory X/Y/Z coordinates are parsed
  strictly: a blank, non-numeric, or non-finite (NaN/inf) coordinate is rejected
  with a `StructureParseError` naming the source and the atom/residue. A
  malformed coordinate is **never** silently turned into `0.0` (an atom at the
  origin). Optional occupancy/B-factor default to `1.0`/`0.0` when blank; a
  non-blank but unparseable/non-finite value is rejected (explicit policy).
- `structure_to_pdb(structure) -> str` — serialize the parser's selected atoms
  to minimal PDB text (used by the viewer; see the altLoc policy in §5).
- Data model: `Structure` → `Chain` → `Residue` → `Atom`, with
  `ResidueId(chain_id, seq_num, insertion_code)` (hashable; `str` form like
  `A/39`). `Chain.sequence_one_letter()`, `Chain.polymer_residues()`,
  `Structure.get_chain()` (raises with the list of available chains).

### Mapping — `residue_mapping`

- `map_sequence_to_structure(sequence, chain, allow_mismatch=True,
  standard_only=True) -> MappingResult` (see §4).

### Viewer — `py3dmol_viewer`

- `StructureViewer(structure, raw_text, fmt, width, height, background)` with:
  - `set_base_style(chain=None, representation="cartoon"|"ribbon")` — cartoon/
    ribbon, chain-aware colouring (single chain ⇒ spectrum; multiple ⇒ palette).
  - `highlight_residues([ResidueId, …], color, add_sticks, label)` — validates
    that each chain/residue exists, raising `ViewerError`/`StructureParseError`
    otherwise (never a silent empty highlight).
  - `highlight_sequence_positions(positions, mapping, …)` — returns
    `(self, unmapped_positions)`; positions with no mapped residue are reported.
  - `set_initial_orientation()` — fit-to-view camera.
  - `to_html(out_path, fullpage=True)` — writes a standalone HTML file.
- `visualize_structure(path, out_html, chain=None, sequence=None,
  highlight_positions=None, highlight_residues=None, …) -> report dict` — the
  high-level convenience wrapper used by the CLI. The report dict contains the
  chains in the file, the chain shown, mapping coverage (if a sequence was
  given), highlighted residues, unmapped highlight positions, and the output
  path.

**py3Dmol version / HTML API.** Minimum supported: **py3Dmol >= 2.0**
(requirements pin `py3Dmol>=2.0,<4`); **tested with 3.0.0**. HTML export uses
`view.write_html(file_object, fullpage=…)`, a documented public method; the
package opens the file handle itself (via `with open(...)`), so the handle is
closed deterministically. A runtime check
(`py3dmol_viewer._ensure_write_html`) raises a clear `ViewerError` if the
installed build lacks the `write_html` export API, so the dependency
declaration never promises an API the code cannot use.

**Offline behavior (tested).** The exported HTML embeds the molecular model
inline, **but loads the 3Dmol.js library from a CDN**
(`https://cdn.jsdelivr.net/npm/3dmol@3.0.0/build/3Dmol-min.js`). The page is
therefore **self-contained in data but requires an internet connection to
render** — it is *not* fully offline. (Verified by inspecting the generated
HTML.) It supports interactive rotation and zoom once the library has loaded.

**Alternate-location rendering policy.** The parser collapses alternate
locations to one representative atom per name (highest occupancy). To guarantee
that the viewer renders *exactly those* atoms — rather than depending on
3Dmol.js's own (version-dependent, not relied upon here) altLoc handling of the
raw file — `visualize_structure` feeds 3Dmol a **normalized PDB model generated
from the parser's selected atoms** (`structure_loader.structure_to_pdb`), with a
blank altLoc on every atom. A viewer-level test with two conformers at different
occupancies confirms the embedded/rendered model carries only the
higher-occupancy conformer. (The normalized-PDB render path supports
single-character chain IDs and residue numbers 0–9999; the *loader* still parses
structures outside those bounds, but the render path raises a clear error rather
than truncating them.)

---

## 6. CLI — `scripts/view_gb1_structure.py`

```
python scripts/view_gb1_structure.py --help
```

Options:

- `--structure PATH` — input PDB/mmCIF (default: the verified GB1 reference
  `data/pdb_cache/1PGB.pdb`).
- `--format {pdb,mmcif}` — override format detection.
- `--chain ID` — chain to focus/colour (default `A` only when using the GB1
  reference; otherwise all chains are shown).
- `--out PATH` — output HTML (default: `outputs/structure_views/…`, a
  git-ignored directory).
- `--highlight POS …` — 1-indexed sequence positions to highlight (default: the
  GB1 quartet `39 40 41 54` when using the GB1 reference). Pass `--highlight`
  with no values to disable.
- `--no-sequence` — do not map a reference sequence; interpret `--highlight` as
  raw structure residue numbers in the selected chain instead (requires
  `--chain`).
- `--sequence SEQ` — reference sequence to map (default: the GB1 wild-type
  sequence when using the GB1 reference).
- `--representation {cartoon,ribbon}`, `--background`, `--width`, `--height`,
  `--no-labels`.

The default invocation (`python scripts/view_gb1_structure.py`) loads 1PGB
chain A, maps the 56-residue GB1 sequence (56/56 coverage), highlights the
quartet (`A/39 A/40 A/41 A/54`), and writes
`outputs/structure_views/gb1_1PGB_chainA.html`.

Validation errors are reported with a clear message and a non-zero exit code
(missing file, unknown chain, highlight positions without a sequence, etc.).

### Output location

Generated HTML goes to `outputs/`, which is listed in `.gitignore`. The views
are fully reproducible from the CLI, so they are **not** committed.

---

## 7. Tests

`visualization/tests/test_visualization.py` (run with
`PYTHONPATH=. python visualization/tests/test_visualization.py`) covers PDB
loading, mmCIF loading, invalid input, chain selection, residue mapping (offset
numbering, missing residues, insertion codes, mismatches), alternate-location
handling, residue highlighting (including invalid chain/residue requests),
viewer HTML generation, determinism, and CLI constant provenance.

Phase 3.1 added regression tests for: single-chain auto-mapping vs multi-chain
mapping requiring an explicit chain (and an explicitly missing chain); mmCIF
row-level author/label fallback and malformed-row skipping; strict coordinate
validation (valid / blank / non-numeric / NaN / inf, and optional
occupancy/B-factor defaults and rejection); the normalized-model altLoc
rendering policy (parser-selected conformer only); the py3Dmol `write_html`
capability check and the CDN/not-offline nature of the HTML; and alignment
behavior on repeat-rich sequences and indels near repeats.

All fixtures are small and **local**; no test touches the network. (The one test
that asserts the exported HTML references the 3Dmol.js CDN inspects the HTML
text only; it does not fetch the CDN.)

---

## 8. Known limitations

- Parsing is intentionally minimal (ATOM/HETATM records, first model, standard
  amino acids for the polymer sequence). It is sufficient for the shipped GB1
  reference and the test fixtures; exotic records or unusual mmCIF dialects may
  not be handled. This is **not** a general-purpose mmCIF parser.
- The normalized-model render path supports single-character chain IDs and
  residue numbers 0–9999 (a PDB-format constraint); it raises a clear error for
  anything outside that, rather than truncating. The loader itself is not so
  constrained.
- Altlocs are collapsed to a single atom per name; the viewer renders only the
  parser-selected conformer and does not display alternate conformations
  separately.
- The viewer renders one model/conformer; NMR ensembles show only the first
  model.
- Exported HTML needs an internet connection to load 3Dmol.js from a CDN (see
  §5); it is not fully offline.
- Global-alignment mapping can be genuinely ambiguous in highly repetitive
  regions (see §4); the reported one-to-one mapping is deterministic but not a
  claim of unique biological correctness there.
- As stated at the top: a rendered structure is **not** evidence of folding,
  stability, binding, or function.
