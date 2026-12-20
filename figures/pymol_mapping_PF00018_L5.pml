load /home/claude/neural-augmented-potts/data/pdb_cache/1SHG.pdb, potts_target
bg_color white
hide everything
show cartoon, chain A
color grey80, chain A
set cartoon_transparency, 0.1
set dash_gap, 0.3
set dash_radius, 0.15
set dash_length, 0.4
distance coupling_pair_001, chain A and resi 31 and name CA, chain A and resi 51 and name CA
color red, coupling_pair_001
distance coupling_pair_002, chain A and resi 17 and name CA, chain A and resi 24 and name CA
color green, coupling_pair_002
distance coupling_pair_003, chain A and resi 25 and name CA, chain A and resi 31 and name CA
color red, coupling_pair_003
distance coupling_pair_004, chain A and resi 32 and name CA, chain A and resi 56 and name CA
color red, coupling_pair_004
distance coupling_pair_005, chain A and resi 25 and name CA, chain A and resi 51 and name CA
color red, coupling_pair_005
distance coupling_pair_006, chain A and resi 14 and name CA, chain A and resi 26 and name CA
color green, coupling_pair_006
distance coupling_pair_007, chain A and resi 11 and name CA, chain A and resi 25 and name CA
color green, coupling_pair_007
distance coupling_pair_008, chain A and resi 36 and name CA, chain A and resi 43 and name CA
color green, coupling_pair_008
hide labels
zoom chain A
set ray_opaque_background, 1
png /home/claude/neural-augmented-potts/figures/pymol_mapping_PF00018_L5.png, width=1600, height=1200, dpi=150, ray=1
