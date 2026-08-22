load /home/claude/neural-augmented-potts/data/pdb_cache/2NAD.pdb, potts_target
bg_color white
hide everything
show cartoon, chain A
color grey80, chain A
set cartoon_transparency, 0.1
set dash_gap, 0.3
set dash_radius, 0.15
set dash_length, 0.4
distance coupling_pair_001, chain A and resi 289 and name CA, chain A and resi 292 and name CA
color green, coupling_pair_001
distance coupling_pair_002, chain A and resi 266 and name CA, chain A and resi 269 and name CA
color green, coupling_pair_002
distance coupling_pair_003, chain A and resi 116 and name CA, chain A and resi 138 and name CA
color green, coupling_pair_003
distance coupling_pair_004, chain A and resi 116 and name CA, chain A and resi 148 and name CA
color red, coupling_pair_004
distance coupling_pair_005, chain A and resi 263 and name CA, chain A and resi 313 and name CA
color red, coupling_pair_005
distance coupling_pair_006, chain A and resi 267 and name CA, chain A and resi 295 and name CA
color red, coupling_pair_006
distance coupling_pair_007, chain A and resi 214 and name CA, chain A and resi 232 and name CA
color red, coupling_pair_007
distance coupling_pair_008, chain A and resi 275 and name CA, chain A and resi 301 and name CA
color green, coupling_pair_008
distance coupling_pair_009, chain A and resi 221 and name CA, chain A and resi 272 and name CA
color red, coupling_pair_009
distance coupling_pair_010, chain A and resi 138 and name CA, chain A and resi 148 and name CA
color red, coupling_pair_010
distance coupling_pair_011, chain A and resi 265 and name CA, chain A and resi 270 and name CA
color green, coupling_pair_011
distance coupling_pair_012, chain A and resi 113 and name CA, chain A and resi 151 and name CA
color red, coupling_pair_012
distance coupling_pair_013, chain A and resi 279 and name CA, chain A and resi 288 and name CA
color red, coupling_pair_013
distance coupling_pair_014, chain A and resi 20 and name CA, chain A and resi 245 and name CA
color red, coupling_pair_014
distance coupling_pair_015, chain A and resi 270 and name CA, chain A and resi 279 and name CA
color red, coupling_pair_015
distance coupling_pair_016, chain A and resi 118 and name CA, chain A and resi 128 and name CA
color red, coupling_pair_016
distance coupling_pair_017, chain A and resi 117 and name CA, chain A and resi 242 and name CA
color red, coupling_pair_017
distance coupling_pair_018, chain A and resi 248 and name CA, chain A and resi 282 and name CA
color red, coupling_pair_018
distance coupling_pair_019, chain A and resi 298 and name CA, chain A and resi 352 and name CA
color red, coupling_pair_019
distance coupling_pair_020, chain A and resi 257 and name CA, chain A and resi 286 and name CA
color green, coupling_pair_020
distance coupling_pair_021, chain A and resi 235 and name CA, chain A and resi 265 and name CA
color red, coupling_pair_021
distance coupling_pair_022, chain A and resi 113 and name CA, chain A and resi 149 and name CA
color red, coupling_pair_022
distance coupling_pair_023, chain A and resi 277 and name CA, chain A and resi 302 and name CA
color green, coupling_pair_023
distance coupling_pair_024, chain A and resi 252 and name CA, chain A and resi 282 and name CA
color red, coupling_pair_024
distance coupling_pair_025, chain A and resi 293 and name CA, chain A and resi 305 and name CA
color green, coupling_pair_025
distance coupling_pair_026, chain A and resi 247 and name CA, chain A and resi 273 and name CA
color green, coupling_pair_026
distance coupling_pair_027, chain A and resi 251 and name CA, chain A and resi 287 and name CA
color red, coupling_pair_027
distance coupling_pair_028, chain A and resi 3 and name CA, chain A and resi 27 and name CA
color red, coupling_pair_028
distance coupling_pair_029, chain A and resi 1 and name CA, chain A and resi 138 and name CA
color red, coupling_pair_029
distance coupling_pair_030, chain A and resi 122 and name CA, chain A and resi 153 and name CA
color red, coupling_pair_030
distance coupling_pair_031, chain A and resi 267 and name CA, chain A and resi 271 and name CA
color green, coupling_pair_031
distance coupling_pair_032, chain A and resi 117 and name CA, chain A and resi 233 and name CA
color red, coupling_pair_032
distance coupling_pair_033, chain A and resi 12 and name CA, chain A and resi 304 and name CA
color red, coupling_pair_033
distance coupling_pair_034, chain A and resi 276 and name CA, chain A and resi 302 and name CA
color green, coupling_pair_034
distance coupling_pair_035, chain A and resi 278 and name CA, chain A and resi 304 and name CA
color green, coupling_pair_035
hide labels
zoom chain A
set ray_opaque_background, 1
png /home/claude/neural-augmented-potts/figures/pymol_mapping_PF02826_L5.png, width=1600, height=1200, dpi=150, ray=1
