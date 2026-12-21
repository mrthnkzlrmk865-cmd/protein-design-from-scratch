"""Interactive 3D protein-structure visualization (phase 3).

A small, self-contained package for loading experimental protein structures
(PDB / mmCIF), mapping a sequence onto a structure's residues, and rendering an
interactive 3D view to a standalone HTML file via py3Dmol.

Scope: visualization and structure/data integrity only. A correct 3D rendering
does NOT validate folding, stability, binding affinity, or biological function,
and nothing here performs structure prediction, docking, or design.

Parsing is done from scratch (no Biopython/gemmi); the only external dependency
is py3Dmol, which is already declared in requirements.txt.
"""

from .structure_loader import (
    Atom,
    Residue,
    ResidueId,
    Chain,
    Structure,
    load_structure,
    structure_to_pdb,
    StructureParseError,
    THREE_TO_ONE,
)
from .residue_mapping import (
    MappingResult,
    map_sequence_to_structure,
)
from .py3dmol_viewer import (
    StructureViewer,
    ViewerError,
    visualize_structure,
)
from .structure_geometry import (
    GeometryError,
    ResidueCoordinate,
    Neighbor,
    NeighborhoodResult,
    CADistanceMatrix,
    CAContactMap,
    extract_ca_coordinates,
    compute_ca_distance_matrix,
    compute_ca_contact_map,
    ca_neighborhoods,
)
from .geometry_visualization import (
    visualize_geometry,
    render_contact_map_svg,
    neighbor_union,
    GeometryVisualizationError,
)
from .geometry_explorer import render_geometry_explorer

__all__ = [
    "Atom",
    "Residue",
    "ResidueId",
    "Chain",
    "Structure",
    "load_structure",
    "structure_to_pdb",
    "StructureParseError",
    "THREE_TO_ONE",
    "MappingResult",
    "map_sequence_to_structure",
    "StructureViewer",
    "ViewerError",
    "visualize_structure",
    "GeometryError",
    "ResidueCoordinate",
    "Neighbor",
    "NeighborhoodResult",
    "CADistanceMatrix",
    "CAContactMap",
    "extract_ca_coordinates",
    "compute_ca_distance_matrix",
    "compute_ca_contact_map",
    "ca_neighborhoods",
    "visualize_geometry",
    "render_contact_map_svg",
    "neighbor_union",
    "GeometryVisualizationError",
    "render_geometry_explorer",
]
