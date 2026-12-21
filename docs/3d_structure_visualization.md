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
  global (Needleman–Wunsch) alignment with deterministic tie-breaking, so the
  primary mapping is reproducible run-to-run. In a highly repetitive region,
  though, several equal-scoring alignments can exist and the chosen one-to-one
  correspondence is only *one* such alignment. **This is now exposed in the
  API** rather than only documented — see below. Prefer an explicit, trusted
  numbering (as for the GB1 reference) when exactness matters.

The result is a `MappingResult` with: `pairs` (sequence position → `ResidueId`),
`unmapped`, `mismatches`, `structure_only` (observed residues not covered by the
sequence), plus `coverage`/`n_mapped` and `residue_for_position()`.

**Ambiguity fields (phase 3.2).** The `pairs`/`unmapped`/`mismatches` above are
the single *deterministic primary* mapping (unchanged, backward-compatible).
Alongside them, `MappingResult` reports which positions are *not uniquely
placed* across the set of equally optimal alignments:

- `ambiguous_positions: list[int]` — 1-based positions that, across equally
  optimal alignments, could align to more than one structure residue and/or to a
  residue in some optimal alignments but to a gap (unmapped) in others.
- `alternative_residues_by_position: dict[int, list[ResidueId]]` — for each
  ambiguous position, the distinct structure residues it could be assigned to
  under some optimal alignment.
- `ambiguous_gap_positions: list[int]` — the subset of ambiguous positions that
  could additionally be a gap (unmapped) in some optimal alignment (i.e. "mapped
  in one optimal path, unmapped in another").
- `n_ambiguous`, `is_ambiguous(position)` convenience accessors.

Ambiguity is **distinct** from *unmapped* (a position with no residue in the
primary mapping) and *mismatched* (a position mapped to a residue of a different
type). It is computed by a forward/backward dynamic program over optimal
alignment paths — an edge is flagged when the best prefix score, its own
contribution, and the best suffix score sum to the global optimum — so it never
enumerates the exponentially many complete alignments and never labels a mere
deterministic tie-break as a unique mapping. These fields are surfaced in the
high-level `visualize_structure` report (`mapping.ambiguous_positions`, …) and
printed by the CLI.

For 1PGB chain A the coverage is **56/56 (1.000)** with no unmapped, mismatched,
or ambiguous positions.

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
- **mmCIF row-level, field-specific author/label fallback.** For the atom
  identifier, component (residue) name, chain identifier, and residue sequence
  number, each *row* uses its `auth_*` value when present and valid, otherwise
  falls back to the corresponding `label_*` value. Validity is **field-typed**:
  the residue sequence number requires an *integer*, so a non-empty but
  non-numeric author value (e.g. `auth_seq_id="abc"`) does **not** block fallback
  to a valid `label_seq_id`; the author number is still preferred whenever it is
  a valid integer. The string fields (atom/component/chain) accept any non-empty,
  non-`.`/`?` token. If a row supplies neither a valid author nor a valid label
  value for a required field, that row is **skipped** (a documented policy) — a
  residue number is never fabricated.
- **Strict coordinate validation.** The mandatory X/Y/Z coordinates are parsed
  strictly: a blank, non-numeric, or non-finite (NaN/inf) coordinate is rejected
  with a `StructureParseError` naming the source and the atom/residue. A
  malformed coordinate is **never** silently turned into `0.0` (an atom at the
  origin). Optional occupancy/B-factor default to `1.0`/`0.0` when blank; a
  non-blank but unparseable/non-finite value is rejected (explicit policy).
- `structure_to_pdb(structure) -> str` — serialize the parser's selected atoms
  to minimal PDB text (used by the viewer; see the altLoc policy in §5). Every
  field is **validated, never truncated or wrapped**: X/Y/Z must each format
  (`%.3f`) within the 8-char coordinate field (≈ −999.999 … 9999.999); occupancy
  and B-factor within their 6-char fields (`%.2f`); at most 99 999 atoms (the
  5-char serial field, no wrap/duplication); an insertion code ≤ 1 char; an atom
  name ≤ 4, a residue name ≤ 3, an element ≤ 2 chars; a chain ID exactly 1 char.
  A value that cannot be written faithfully raises a `StructureParseError`
  naming the atom/residue and the field. In addition, every serialized numeric
  field (X/Y/Z, occupancy, B-factor) is checked at the shared formatting
  boundary and a **non-finite** value (NaN / +inf / −inf) is rejected before
  formatting — Python renders these as short strings (`"nan"`, `"inf"`) that
  could otherwise slip through the width check. (The loader itself still parses
  structures outside these PDB-field bounds, e.g. mmCIF numbering; only this
  render path rejects what it cannot serialize.)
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

**py3Dmol version / HTML API.** Minimum supported = the lowest version actually
verified here: **py3Dmol >= 3.0.0** (requirements pin `py3Dmol>=3.0.0,<4`);
**tested with 3.0.0**. We do not claim compatibility with untested 2.x builds.
HTML export uses `view.write_html(file_object, fullpage=…)`, a documented public
method; the package opens the file handle itself (via `with open(...)`), so the
handle is closed deterministically. Compatibility is checked at runtime
(`py3dmol_viewer._ensure_write_html`): it verifies `write_html` exists and is
**callable**, then runs a cached **real-export smoke test**
(`_smoke_test_write_html`) that actually calls
`write_html(file_object, fullpage=True)` on a throwaway view. A missing,
non-callable, or signature-incompatible export API is converted to a clear
`ViewerError` — a bare `hasattr` check is not treated as proof of compatibility.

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

Phase 3.2 added regression tests for: field-specific mmCIF author/label fallback
(non-numeric author sequence number → valid label); strict serializer field
widths (coordinate/occupancy/B-factor overflow, serial overflow, insertion-code
and atom/residue-name lengths, and a GB1 round-trip proving meaning is
unchanged); the alignment-ambiguity API (unique identity, repeat-rich multiple
optima, indel-near-repeat, different-residue and mapped-or-unmapped positions,
deterministic primary mapping, report/CLI exposure); and the py3Dmol callable +
real-export smoke check.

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
  regions; the reported primary one-to-one mapping is deterministic but not a
  claim of unique biological correctness there. The ambiguity is now surfaced
  explicitly via the `MappingResult` ambiguity fields and the report/CLI (§4),
  rather than only documented.
- As stated at the top: a rendered structure is **not** evidence of folding,
  stability, binding, or function.

---

## 9. Cα structural geometry (phase 4A)

`visualization/structure_geometry.py` is a small, dependency-free layer (stdlib
`math` only; no py3Dmol, NumPy, SciPy, Biopython or gemmi) that measures Cα
geometry of an existing structure. It is independent of the 3D viewer. The
reference target is experimental GB1 (PDB 1PGB, chain A).

> **Interpretation.** A Cα distance or contact map describes spatial geometry in
> the supplied structure. It does **not** establish binding, affinity, molecular
> recognition, stability, function, or therapeutic relevance. This is not a
> protein-folding predictor or a binding predictor. The target positions
> 39/40/41/54 are reference points for a geometric neighborhood query only — no
> binding partners, interaction energies, functional importance, or mutation
> effects are inferred.

### Sequence-position indexing (mandatory distinction)

Every reported position is a **1-based index into `chain.polymer_residues()`
order**, *not* a raw PDB residue sequence number. PDB numbering may have gaps,
insertion codes, and non-contiguous author identifiers, so each result keeps
three things together: the 1-based polymer `sequence_position`, the actual
`ResidueId` (chain/author-number/icode), and the one-letter `amino_acid`.

### Cα coordinate extraction

`extract_ca_coordinates(chain) -> list[ResidueCoordinate]` returns one
`ResidueCoordinate(sequence_position, residue_id, amino_acid, coordinates)` per
polymer residue, in parser order. A residue with no Cα atom is **kept** with
`coordinates=None` (never dropped, never fabricated). A **non-finite** Cα
coordinate (NaN/±inf) is rejected with a `GeometryError` naming the chain,
polymer position, and residue. Chain selection is explicit (pass a `Chain`).

### Cα distance matrix

`compute_ca_distance_matrix(chain) -> CADistanceMatrix` computes pairwise
Euclidean distances `d(i,j) = sqrt((xi−xj)²+(yi−yj)²+(zi−zj)²)` in **ångströms**.
Properties: rows/columns follow 1-based polymer order and span the **full**
sequence (missing-Cα positions included as `None` rows/columns); the diagonal is
exactly `0.0` for residues with a Cα; the matrix is symmetric; values are **not
rounded** (rounding happens only in CSV export). `missing_ca_positions` lists
positions lacking a Cα.

### Cα contact map

`compute_ca_contact_map(distance_matrix, cutoff=8.0, min_separation=4) ->
CAContactMap`. A pair `(i, j)` is a contact (`True`) iff both Cα are available,
`|i − j| >= min_separation` (1-based polymer positions), and the Cα distance is
`<= cutoff` (the cutoff boundary is **inclusive**). A missing-Cα pair is `None`;
a valid pair excluded by the diagonal/minimum-separation rule or beyond the
cutoff is `False` (so `None` is distinct from `False`). The diagonal is excluded.
`cutoff` must be finite and positive; `min_separation` must be an integer `>= 1`;
invalid values raise `GeometryError` (never silently substituted).
`n_contacts`/`contact_pairs()` count each unordered pair once.

### Neighborhood queries

`ca_neighborhoods(distance_matrix, positions=(39,40,41,54), cutoff=8.0,
min_separation=4) -> list[NeighborhoodResult]` reports Cα neighbors within
`cutoff` Å of each 1-based target polymer position. The target itself and any
residue within `min_separation` of it are excluded. Each `Neighbor` carries the
neighbor's polymer `sequence_position`, actual `ResidueId`, `amino_acid`, and Cα
`distance` (Å); neighbors are sorted by (distance, sequence position). A target
with a missing Cα is reported with `target_ca_missing=True` and no neighbors; a
target outside the polymer range raises `GeometryError`.

### CLI and CSV export

`scripts/analyze_gb1_geometry.py` (default input `data/pdb_cache/1PGB.pdb`, chain
`A`). Arguments: `--structure`, `--chain`, `--contact-cutoff`,
`--min-separation`, `--neighborhood-cutoff`, `--positions`, `--out-dir`. Output
goes to a git-ignored directory (default `outputs/geometry/`). Four deterministic
CSVs are written with stdlib `csv`:

- `ca_coordinates.csv` — `sequence_position, residue_id, amino_acid, x/y/z`
  (Å; `NA` for a missing Cα).
- `ca_distance_matrix.csv` — labeled by `sequence_position` and `residue_id`,
  one column per position; distances in Å, `NA` for missing.
- `ca_contact_map.csv` — same labeling; `1` contact / `0` non-contact / `NA`
  missing.
- `ca_neighborhoods.csv` — one row per neighbor with a `status` column
  (`ok` / `target_ca_missing` / `no_neighbors`); distance in Å.

Exported distances use a fixed, documented precision (**3 decimal places**);
the underlying calculated values are never rounded. Missing Cα values are
represented explicitly as `NA` — never as a misleading `0`.

Example:

```
python scripts/analyze_gb1_geometry.py
```

For GB1 1PGB chain A this reports: polymer length 56, 56 residues with Cα, 0
missing, a 56×56 matrix, and **116 unique contacts** at cutoff 8.0 Å with
minimum separation 4. Neighbor counts within 8.0 Å (min separation 4) are 6, 6,
4, and 10 for polymer positions 39, 40, 41, and 54 respectively (which here map
to `ResidueId`s A/39, A/40, A/41, A/54). These numbers are computed from the
reference structure, not hard-coded assumptions.

### Limitations

- Geometry uses the Cα atom only; side-chain and all-atom contacts are out of
  scope for this phase.
- A contact/neighbor is a distance threshold, not a chemical or biological
  interaction (see the interpretation note above).
- The geometry engine itself does not touch py3Dmol. Geometry-aware 3D overlays
  and 2D contact-map rendering are provided separately in phase 4B
  (section 10), which consumes these models without recomputing them.

## 10. Geometry-aware 3D viewer and 2D contact map (phase 4B)

Phase 4B renders the phase 4A geometry: an interactive 3D view that highlights
target residues and their Cα neighborhoods, and a standalone 2D Cα contact-map
SVG. The geometry engine (section 9) remains the single source of truth —
nothing here recomputes distances, contacts, or neighborhoods. The module
`visualization/geometry_visualization.py` adds only rendering (the existing
py3Dmol viewer, the Python standard library, and hand-written SVG); it adds no
new dependency and makes no network call.

> **Interpretation (unchanged, and binding on this section).** A contact map
> represents Cα distance thresholds in a supplied structure. It does not
> establish a chemical interaction, binding, affinity, molecular recognition,
> stability, folding, function, or therapeutic relevance. The 3D overlays and
> the contact-map SVG are geometric views of one reference structure, not a
> protein-design, docking, or binding-prediction tool.

### Polymer position → ResidueId resolution (mandatory)

Target positions are **1-based indices into `chain.polymer_residues()`**, never
raw PDB residue numbers. Every target and every neighbor is resolved through the
phase 4A `ResidueCoordinate` / `Neighbor` objects, and the viewer places markers
at those residues' actual parser-selected Cα coordinates. The raw PDB number and
the 1-based polymer position can differ (gaps, insertion codes, author
numbering); the code never assumes they coincide. For GB1 1PGB chain A the
default targets 39/40/41/54 resolve to `ResidueId`s A/39, A/40, A/41, A/54 — a
coincidence of that structure's numbering, confirmed at run time, not assumed.

### 3D geometry view — `visualize_geometry(...)`

```python
from visualization import load_structure, visualize_geometry

report = visualize_geometry(
    load_structure("data/pdb_cache/1PGB.pdb"),   # Structure or a path
    out_html="outputs/geometry_view/gb1_geometry_view.html",
    chain="A",
    positions=(39, 40, 41, 54),
    neighborhood_cutoff=8.0,
    min_separation=4,
)
```

Appearance:

- The selected chain is drawn as a cartoon/ribbon (N→C spectrum).
- **Target residues** get one distinct color (warm red `#D6604D`), a residue
  label, and larger Cα sphere markers (radius 1.1).
- The **de-duplicated union of the targets' Cα neighborhoods** gets a second
  color (cool blue `#4393C3`) and smaller Cα spheres (radius 0.7). A residue
  that is itself a target keeps target styling and never appears in the neighbor
  union, even when it is within another target's neighborhood.
- Markers are placed at the parser-selected Cα coordinates via the viewer's
  public `StructureViewer.add_ca_spheres(...)`. A target or neighbor whose Cα is
  missing is reported and simply gets no sphere — no marker is ever drawn at a
  fabricated coordinate. No connectors are drawn between residues (nothing that
  could imply a bond or interaction).

`add_ca_spheres` validates its parameters (`radius` finite and positive,
`opacity` finite in [0, 1], `color` a non-empty string) and raises
`ViewerError` otherwise; a missing residue or missing Cα also raises
`ViewerError`. The HTML is exported through the existing `to_html()`, which runs
a real py3Dmol export smoke test. **The page loads the 3Dmol.js library from a
CDN (`cdn.jsdelivr.net`), so it is self-contained in data but requires an
internet connection to render — it is not fully offline.**

`visualize_geometry` returns a report dict: structure source, chain, polymer
length, target positions and their actual `ResidueId`s, cutoff, min-separation,
per-target neighbor positions/`ResidueId`s/distances, any missing-Cα positions
(and missing-Cα targets), the neighbor-union size, and the output HTML path.

### 2D contact-map SVG — `render_contact_map_svg(...)`

```python
from visualization import (
    load_structure, compute_ca_distance_matrix,
    compute_ca_contact_map, render_contact_map_svg,
)

chain = load_structure("data/pdb_cache/1PGB.pdb").get_chain("A")
cm = compute_ca_contact_map(compute_ca_distance_matrix(chain),
                            cutoff=8.0, min_separation=4)
render_contact_map_svg(cm, "outputs/geometry_view/ca_contact_map.svg",
                       target_positions=(39, 40, 41, 54))
```

The SVG consumes a phase 4A `CAContactMap` directly (no recomputation). It is a
square grid of equal cells, one per `(i, j)` polymer-position pair.

**Matrix semantics and legend.** The contact map stores `True` (contact),
`False`, or `None` (missing Cα). Because the engine stores `False` for *both* a
valid non-contact *and* the excluded near-diagonal separation band, the renderer
recovers the band from the stored `min_separation` and shows four visually and
textually distinguishable classes (color is never the only cue — each has a
named legend entry):

| Class | Meaning |
| --- | --- |
| Contact | Cα distance ≤ cutoff (and `|i − j| ≥ min_separation`) |
| Valid non-contact | both Cα present, beyond cutoff |
| Missing Cα | no measurement (never shown as a non-contact) |
| Excluded | `|i − j| < min_separation` (near-diagonal band) |

**Axis orientation.** Both axes are 1-based polymer-sequence positions; position
1 is at the top-left, rows increase downward and columns rightward, so the map
is symmetric about the main (top-left→bottom-right) diagonal. Tick labels appear
at readable intervals (and always at 1 and N). The title states the chain,
cutoff, and min-separation; a footer states that a contact is a geometric
distance threshold only. Target positions (39/40/41/54 by default) are marked
with triangles on both axes plus faint guide lines. The file is self-contained
(no JavaScript, no external assets) and is valid XML parseable by the stdlib
`xml.etree.ElementTree`; all text is XML-escaped. Output is deterministic.

### Input validation

Both renderers validate their arguments before performing geometry or touching
the filesystem, raising `GeometryVisualizationError` (a `ValueError` subclass)
on a bad request — so an invalid call never leaves a directory or a partial
file behind:

- **Renderer dimensions.** `cell`, and `tick_interval` when it is given, must be
  strict positive integers. Booleans, floats, strings, zero, and negatives are
  rejected (a zero tick interval can never reach a modulo-by-zero). Passing
  `tick_interval=None` preserves the automatic default (5 for ≤ 60 positions,
  else 10).
- **Target positions.** Each target must be an actual integer in the 1-based
  range `1..n_positions`. A float such as `2.8` is rejected, never truncated to
  `2`; an out-of-range target is an error, never silently dropped. Repeated
  valid targets are de-duplicated deterministically, so each unique position is
  marked exactly once per axis.
- **Contact-map shape.** The supplied `CAContactMap` must be internally
  consistent (`n_positions` residues and an `n_positions × n_positions` value
  grid); an inconsistent map raises a clear error instead of leaking an
  `IndexError`. Contacts and distances are never recomputed.

The CLI validates all inputs — chain, contact cutoff, minimum separation,
neighborhood cutoff, and target positions — **before** creating the output
directory. On any invalid input it prints an error, exits non-zero, and creates
no output directory and no partial HTML or SVG file.

### CLI — `scripts/view_gb1_geometry.py`

```
python scripts/view_gb1_geometry.py
```

Defaults: load `data/pdb_cache/1PGB.pdb`, chain `A`, targets 39/40/41/54,
neighborhood and contact cutoffs 8.0 Å, minimum separation 4. It writes one 3D
HTML file and one contact-map SVG to a git-ignored directory
(default `outputs/geometry_view/`):

- `gb1_geometry_view.html` — the interactive 3D view.
- `ca_contact_map.svg` — the 2D contact map.

Arguments: `--structure`, `--chain`, `--positions`, `--neighborhood-cutoff`,
`--contact-cutoff`, `--min-separation`, `--out-dir`. The CLI prints a summary
(chain and polymer length, targets with their actual `ResidueId`s, unique
contact count and cutoff, per-target neighbor counts, missing-Cα positions, and
both output paths). Invalid input (unknown chain, out-of-range target,
non-positive cutoff, bad separation, missing file) exits with a non-zero status
and a useful message, writing no output.

For GB1 1PGB chain A the defaults produce polymer length 56, targets
A/39, A/40, A/41, A/54, **116 unique contacts** at 8.0 Å / min-separation 4, and
neighbor counts 6, 6, 4, 10 for positions 39, 40, 41, 54.

### Tests

`visualization/tests/test_geometry_visualization.py` covers: polymer-position →
`ResidueId` resolution; 3D Cα sphere markers (target/neighbor coordinates,
distinct styling, de-duplication, targets keeping their styling, missing-Cα →
no sphere, parameter validation, and a real py3Dmol export smoke test — no test
claims browser rendering); the contact-map SVG (valid XML, cell count, cell
classes, symmetry, target markers on both axes, cutoff/min-separation in the
title, missing never rendered as non-contact, no external assets, determinism);
a GB1 integration test (length 56; targets A/39–A/54; 116 contacts; neighbor
counts 6/6/4/10; both outputs created and valid); and the CLI (default run,
custom output dir, and non-zero exit on invalid input). The phase 4A
robust-distance behavior (`math.dist`, large-but-finite vs non-representable
separations) is tested in `test_structure_geometry.py`.

### Limitations

- As in phase 4A: Cα-only geometry; a contact/neighbor is a distance threshold,
  not a chemical or biological interaction.
- The 3D HTML requires a CDN for the 3Dmol.js library, so it is not fully
  offline.
- The views describe one supplied reference structure (GB1 1PGB only in this
  project); they perform no design, docking, mutation ranking, or binding
  prediction.

## 11. Interactive geometry explorer (phase 4C)

Phase 4C joins the 2D contact map and the 3D structure in **one interactive
HTML document**. Selecting a residue pair `(i, j)` in the 2D matrix highlights
those two residues in the 3D view and shows their identifiers and Cα distance.
The module is `visualization/geometry_explorer.py`
(`render_geometry_explorer(...)`), and the CLI is `scripts/open_gb1_explorer.py`.

> **Scientific interpretation (binding on this section).** Selecting two nearby
> Cα atoms in this explorer shows only their spatial geometry in the supplied
> reference structure. It does not establish a chemical interaction, binding,
> affinity, molecular recognition, stability, folding, function, or therapeutic
> relevance. The explorer is a visualization and data-inspection tool — not a
> protein-design or binding-prediction system.

### Single-calculation architecture

Geometry is computed **exactly once** and then rendered. The CLI (and
`render_geometry_explorer`) load the structure once, select the chain once, and
compute the Cα distance matrix, the contact map, and the target neighborhoods
once each; those exact objects are handed to the renderers. The Phase 4B
viewer was refactored so `visualize_geometry()` delegates to an internal
`_build_geometry_view(structure, chain, distance_matrix, neighborhoods, ...)`
that consumes precomputed results — the public `visualize_geometry()` API is
unchanged and still computes its geometry once. Nothing is recomputed in the
rendering layer, and **no distances or contacts are recomputed in JavaScript**;
a call-counter regression test asserts one distance-matrix, one contact-map, and
one neighborhood calculation per successful run.

### Combined explorer architecture

One responsive page (it reflows on smaller screens) with:

- a **left 3D panel** built with the documented 3Dmol.js client API
  (`$3Dmol.createViewer`), fed the parser's normalized PDB
  (`structure_to_pdb`), exposing a stable `window.gb1Explorer` handle
  (`{ viewer, data, selectPair, resetSelection }`) that the tests assert;
- a **right interactive 2D contact map** (inline SVG);
- a **pair-detail panel** below.

The standalone Phase 4B SVG (`render_contact_map_svg`) and 3D viewer
(`visualize_geometry`) continue to work unchanged.

### 2D → 3D pair selection

Every valid matrix cell is selectable by mouse or keyboard. On click, the cell,
the detail panel, and (when available) the 3D selection update together; the
symmetric cell `(j, i)` is kept in sync and both carry `aria-selected="true"`.
On hover a supplementary mouse tooltip shows the position pair, both amino
acids, both `ResidueId`s, the Cα distance (or “N/A”), and the contact
classification. Contact-map cell semantics are exactly Phase 4B's — `True`
contact, `False` valid non-contact, `None` missing Cα — with the excluded
near-diagonal band recovered from `min_separation`; a missing measurement is
never shown as a non-contact.

### Keyboard navigation and accessibility (phase 4C.1)

The grid uses a **roving-tabindex** pattern: exactly one cell is in the tab
order at a time (the rest are `tabindex="-1"`), so the 3,136-cell matrix is a
single tab stop rather than thousands. Arrow keys move focus between adjacent
cells (clamped to the matrix boundaries). **Home** and **End** move to the
first/last cell of the *current row*; **Ctrl+Home** and **Ctrl+End** jump to the
first/last cell of the *whole grid* (phase 4C.2). Enter or Space selects the
focused pair. Mouse selection is unchanged. Keyboard users do not depend on the
mouse tooltip: focus and selection announce the focused pair — positions,
`ResidueId`s, amino acids, distance availability, and classification — through a
polite `aria-live` region, and selected cells expose `aria-selected`. Resetting
clears the pair selection and both symmetric `aria-selected` flags while keeping
exactly one roving tab stop. Visible focus styling is retained.

### Graceful degradation when 3Dmol.js is unavailable (phase 4C.1)

The 2D interface is wired **before** the 3D viewer is initialized, and the
viewer init is isolated in a `try/catch`. If `$3Dmol` is missing or
`createViewer` fails (e.g. the CDN is blocked), the 2D contact map stays fully
interactive (mouse + keyboard selection, symmetric highlighting, detail panel,
reset), the 3D panel shows a clear, visible “3D viewer unavailable” message (the
failure is never silently swallowed), and no uncaught exception stops the page.
The stable `window.gb1Explorer` handle still exists in fallback mode — its
`viewer` field is `null` and `viewerAvailable` is `false`, but `selectPair()`
and `resetSelection()` remain usable. When 3Dmol.js loads normally, the full 3D
rendering, pair highlighting, baseline styling, missing-Cα behavior, and
diagonal-marker de-duplication are preserved.

### Geometry-object consistency validation (phase 4C.1)

`render_geometry_explorer()` is a public API that accepts a `Structure`, a
`CADistanceMatrix`, a `CAContactMap`, neighborhood results, and an explicit
chain. Before any filesystem work it runs a deep **consistency check** (a pure
comparison — it recomputes no distances and calls no geometry-engine function):
the requested chain must exist; the structure's polymer residues must match the
distance-matrix records position-by-position in `ResidueId`, amino acid, and Cα
presence/coordinates; the distance matrix must be a symmetric N×N grid of
finite, non-negative values whose missing mask agrees with the coordinate
records; the contact map must share the chain, residue order, identities, and
missing mask, and its classifications must agree with the supplied distances,
cutoff, and minimum-separation; and the neighborhoods must have unique, in-range
targets with identities, missing-Cα flags, neighbor identities, distances,
cutoffs, and separations all consistent with the matrix. Any mismatch raises
`GeometryVisualizationError` (never a leaked `IndexError`/`AttributeError`) and
writes nothing.

### Strict parameter and object-type validation (phase 4C.2)

The consistency check validates every supplied object's type and every scalar
parameter *before* it reads an attribute or indexes a matrix, so malformed input
raises a clear `GeometryVisualizationError` rather than a leaked
`TypeError`/`AttributeError`/`IndexError`/`KeyError`, and no broad handler hides
a programming error:

- **Booleans are not numeric substitutes.** A `cutoff` must be a finite positive
  real number and a `min_separation` a positive real `int`; `True`/`False` are
  rejected even though `bool` is a subclass of `int`. Likewise a
  `target_position` and a neighbor `sequence_position` must be genuine `int`s
  (not `bool`, not `float`), a `target_ca_missing` must be a genuine `bool`, and
  a neighbor distance must be a finite non-negative real number.
- **Contact cells are exactly `True`/`False`/`None`.** Cell identity is checked
  with `is`, so integer `0`/`1` are *not* accepted as boolean stand-ins.
- **Missing-coordinate lists** must be lists/tuples of genuine ints, free of
  duplicates, equal as a set to the positions whose Cα coordinate is `None`.
- **Per-request consistency.** All neighborhood results in one request must share
  one cutoff and one minimum separation, their targets must be unique and match
  the requested target positions exactly, and no neighbor position may repeat
  within a target. Malformed records are rejected, never silently filtered.

If the public API is handed an *iterable* of neighborhoods (including a
generator), it is materialized once into a stable sequence and reused, so the
multi-pass validation never consumes a generator twice.

### Neighborhood completeness (phase 4C.2)

Correctness is not only per-neighbor: the **expected** neighbor set for each
target is derived purely from the supplied `CADistanceMatrix.values` — every
position whose distance to the target is present (not `None`), satisfies the
neighborhood's minimum separation, and is within that neighborhood's cutoff, the
target excluded from its own set. The supplied neighbors are compared to this
expected set, and **both a missing expected neighbor and an unexpected extra
neighbor are rejected**. A target whose Cα is missing must carry an empty
neighbor set — a fabricated neighbor is rejected. This derivation uses only the
already-supplied matrix; it never recomputes a Euclidean distance or calls a
geometry-engine function.

### Full ARIA grid semantics (phase 4C.2)

The matrix exposes a complete grid structure to assistive technology: the root
SVG carries `role="grid"` with accurate `aria-rowcount`/`aria-colcount`; each
matrix row is a `role="row"` group with the correct 1-based `aria-rowindex`; and
each cell is a `role="gridcell"` with the correct 1-based `aria-colindex`. Event
handling stays delegated to the `<svg>` container (events bubble through the row
groups), so the row grouping does not break mouse or keyboard handlers, and the
symmetric `(i, j)` / `(j, i)` selection and `aria-selected` synchronization are
preserved.

### Public-API input contract (phase 4C.3)

`render_geometry_explorer()` validates caller-supplied objects in a deliberate
order, so a malformed input always raises `GeometryVisualizationError` and never
leaks a native `TypeError`/`AttributeError`/`IndexError`/`KeyError`/`OverflowError`,
and never creates an output directory or a partial file:

1. **Top-level object types.** `structure` must be a `Structure`,
   `distance_matrix` a `CADistanceMatrix`, and `contact_map` a `CAContactMap` —
   checked before any attribute access, so `None`, a dict, an unrelated object,
   or the wrong model class is rejected cleanly.
2. **Chain argument** — a non-empty string.
3. **Nested containers and records.** `residues` must be a supported sequence
   (list/tuple, not a string/bytes/dict) of `ResidueCoordinate`s; each record's
   `sequence_position` a genuine int, `residue_id` a `ResidueId`, `amino_acid` a
   one-letter code, and `coordinates` either `None` or a length-3 sequence of
   finite numbers. `values` must be an N×N sequence of row sequences, and the
   missing-coordinate lists duplicate-free integer sequences. A `None` row, a
   missing residues collection, or a non-`ResidueCoordinate` entry is rejected
   rather than leaking a native exception. Each `ResidueId`'s internal fields
   are validated too (phase 4C.4): `chain_id` a string, `seq_num` a genuine int
   (not bool/float/str/`None`), `insertion_code` a string obeying the
   one-character PDB-field contract — so a class-valid but field-malformed
   identifier cannot later crash in `icode_clean`/`__str__` (`None.strip()`) or
   PDB serialization.
4. **Neighborhoods and target-positions iterables.** A valid iterable (including
   a generator) is materialized exactly once and reused for validation,
   rendering, and the report; `None`, a non-iterable, a string, or bytes is
   rejected (only the expected iteration `TypeError` is caught, never arbitrary
   errors). Inside each `NeighborhoodResult`, the `neighbors` collection itself
   must be a list/tuple — `None`, a string, or a dict is rejected, never silently
   coerced to an empty list. `target_positions` is hardened the same way (phase
   4C.4) and still rejects boolean/float/out-of-range entries, de-duplicates, and
   sorts deterministically.
5. A **missing requested chain** (`Structure.get_chain` raising
   `StructureParseError`) is normalized to `GeometryVisualizationError` at the
   boundary, preserving the original exception as its cause. No broad
   `except` swallows unrelated programming errors.

**Overflow-safe numeric policy.** All numeric fields (contact-map cutoff,
neighborhood cutoff, distance-matrix values, neighbor distances, and Cα
coordinates) share one contract: a value must be a genuine real number (never a
`bool`), finite, and representable as a `float`. Python `float`s are checked with
`math.isfinite`; Python `int`s are arbitrary precision and can never be NaN/inf,
but one too large to convert to a `float` would raise `OverflowError` in that
check, so such a non-representable integer is rejected deterministically as a
`GeometryVisualizationError` instead of letting the `OverflowError` escape.

### Position → ResidueId resolution

Selection resolves polymer position `i` through the supplied
`CADistanceMatrix.residues[i-1]` to its actual `ResidueId` and parser-selected
Cα coordinates. The explorer never infers an identifier by arithmetic and never
assumes `sequence_position == raw PDB residue number`.

### 3D viewer synchronization

The initial view preserves Phase 4B styling: cartoon/ribbon base, target
residues in warm red with labels and larger Cα spheres, the neighborhood union
in cool blue with smaller spheres. A selected pair adds two markers in a third,
distinct color (green). Reset restores the baseline target/neighborhood styling
without removing the base structure. Selecting an excluded or non-contact pair
is allowed when both coordinates exist; highlighting a pair does not imply a
biological interaction.

### Pair detail panel

Shows the selected polymer positions, actual residue identifiers, one-letter
amino acids, the Cα distance (the unrounded Python value is the source of truth;
only the display is rounded), the contact classification, whether the pair is
excluded by the minimum sequence separation, and whether either Cα is missing.

### Missing-coordinate behavior

If one or both Cα atoms are missing, the panel shows the available residue
details, identifies which coordinate is missing, and displays the distance as
`N/A` — never zero or a fabricated value — and no sphere is drawn at a
fabricated location. A same-residue diagonal selection `(i, i)` draws a single
marker (no duplicates).

### Safe serialization

All geometry is serialized with `json.dumps` into a non-executed
`<script type="application/json">` block (with `<`, `>`, `&` escaped to `\uXXXX`
so no markup can break out), and the normalized PDB into a
`<script type="text/plain">` block. The page reads them with `JSON.parse` /
`textContent`, updates the DOM with `textContent` (never `innerHTML` of dynamic
data), and XML-escapes SVG text. Output is deterministic for identical input.

### CLI usage and outputs

```
python scripts/open_gb1_explorer.py
```

Defaults: `data/pdb_cache/1PGB.pdb`, chain A, targets 39/40/41/54, contact and
neighborhood cutoffs 8.0 Å, minimum separation 4. Writes
`outputs/geometry_explorer/gb1_explorer.html` (git-ignored). Arguments:
`--structure`, `--chain`, `--positions`, `--contact-cutoff`,
`--neighborhood-cutoff`, `--min-separation`, `--out-dir`. The CLI loads the
structure and computes the geometry once, validates every input, and then calls
`render_geometry_explorer()`, which owns output-directory creation **after** its
own validation passes. The CLI no longer pre-creates the output directory, so a
rejected structure, mismatched geometry object, invalid target/cutoff, or a
serialization/preflight failure leaves no directory and no partial file; invalid
input exits non-zero with a message.

### CDN / offline and browser-testing

The 3D panel loads 3Dmol.js from `cdn.jsdelivr.net`, so the page is
self-contained in data but **requires an internet connection to render the 3D
structure — it is not fully offline. The 2D contact map and the pair-detail
panel remain fully usable without the CDN** (see graceful degradation above).

The explorer's HTML/JS wiring and data block are verified by structural
inspection and by parsing the embedded JSON. In addition, where a pre-installed
headless Chromium with Node Playwright is available (no dependency is added for
this), a real-browser smoke test runs with the 3Dmol CDN blocked and confirms
the 2D map stays interactive — mouse click selection, roving-tabindex keyboard
navigation (including Ctrl+End and row-relative Home), the ARIA grid structure
(`aria-rowcount`/`aria-colcount`, row groups, a single tab stop), symmetric
highlighting, reset (clearing `aria-selected` and leaving one tab stop), and the
live region all work, with no uncaught page error.

**Failure classification (phase 4C.2).** Browser *availability* is established by
an explicit runtime probe — Node Playwright must import *and* a Chromium must
actually launch and close — which runs **before** the application test. The test
skips only when that probe shows the runtime is genuinely unavailable. Once
availability is established, a nonzero application-test exit, a page error, a
missing element, a selection or accessibility failure, or an assertion failure
is a real **test failure, not a skip**. The CDN-blocked fallback is what this
test verifies; no test claims that normal (CDN-loaded) *3D* in-browser rendering
was exercised, because that would require a separate, successful CDN-loaded
browser run.

### Limitations

- Visualization and data inspection only; Cα-only geometry; a contact or a
  selected pair is a spatial distance threshold, not a chemical or biological
  interaction.
- The 3D panel requires the 3Dmol.js CDN (not fully offline); the 2D map and
  detail panel work without it.
- GB1 1PGB reference only; no design, docking, mutation ranking, or binding
  prediction.
