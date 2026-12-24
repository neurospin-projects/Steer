| comparison, mean of 5 and 10 % labels | shape | deformation | texture | mean | origin of the difference |
|---|---|---|---|---|---|
| adapters and routing: A1 - P | +0.0 (+0.0, +0.0) [+0.0] | +1.0 (+0.3, +1.8) [-0.2] | +4.7 (+4.0, +5.5) [+5.2] * | +1.9 (+1.6, +2.3) [+1.7] * | shape 0 %, deformation 18 %, texture 82 % |
| encoder variance removal: 54E - A1 | +0.0 (+0.0, +0.0) [+0.0] | +2.0 (+1.3, +2.8) [+0.9] * | +6.5 (+5.8, +7.2) [+6.9] * | +2.9 (+2.5, +3.2) [+2.6] * | shape 0 %, deformation 24 %, texture 76 % |
| encoder instead of head removal: 54E - C1 | +0.0 (+0.0, +0.0) [+0.0] | +3.6 (+2.8, +4.4) [+1.6] * | +5.0 (+4.4, +5.7) [+3.9] * | +2.9 (+2.6, +3.2) [+1.8] * | shape 0 %, deformation 42 %, texture 58 % |
| adding head removal: 54B - 54E | -0.2 (-0.2, -0.1) [-0.1] | -1.7 (-2.3, -1.2) [+1.4] | -0.8 (-1.3, -0.3) [-0.4] | -0.9 (-1.1, -0.6) [+0.3] | shape 6 %, deformation 65 %, texture 30 % |
| 54E: intended vertex - centroid | +0.2 (+0.1, +0.3) [+0.0] | +3.6 (+2.8, +4.4) [+0.6] * | +9.5 (+8.7, +10.3) [+8.4] * | +4.4 (+4.1, +4.8) [+3.0] * | shape 1 %, deformation 27 %, texture 71 % |
| 54E: selected - intended | +0.0 (+0.0, +0.0) [+0.0] | +0.0 (+0.0, +0.0) [+0.0] | -0.7 (-0.9, -0.5) [-0.4] | -0.2 (-0.3, -0.2) [-0.1] | - |
| A1: intended vertex - centroid | +0.0 (+0.0, +0.0) [+0.0] | +0.2 (-0.1, +0.6) [+0.6] | +1.3 (+0.9, +1.8) [+1.7] * | +0.5 (+0.3, +0.7) [+0.8] | shape 0 %, deformation 14 %, texture 86 % |
| 54E - P, both at the centroid | -0.2 (-0.3, -0.1) [+0.0] | -0.5 (-1.5, +0.4) [+0.2] | +2.5 (+1.7, +3.2) [+4.1] * | +0.6 (+0.2, +1.0) [+1.4] | shape -11 %, deformation -31 %, texture 142 % |
| total: 54E - P | +0.0 (+0.0, +0.0) [+0.0] | +3.1 (+2.2, +4.0) [+0.8] * | +11.3 (+10.4, +12.1) [+12.1] * | +4.8 (+4.4, +5.2) [+4.3] * | shape 0 %, deformation 21 %, texture 79 % |
| P: concatenated - best single | -0.0 (-0.1, -0.0) [+0.0] | -11.3 (-12.0, -10.5) [-10.9] | -6.9 (-7.6, -6.2) [-5.1] | -6.1 (-6.4, -5.7) [-5.3] | shape 0 %, deformation 62 %, texture 38 % |
| A1: concatenated - best single | -0.0 (-0.0, +0.0) [+0.0] | -9.7 (-10.3, -9.0) [-7.3] | -7.6 (-8.2, -6.9) [-7.3] | -5.7 (-6.1, -5.4) [-4.9] | shape 0 %, deformation 56 %, texture 44 % |
| C1: concatenated - best single | -0.1 (-0.2, -0.1) [-0.2] | -9.3 (-10.0, -8.7) [-8.2] | -7.1 (-7.9, -6.4) [-8.8] | -5.5 (-5.9, -5.2) [-5.7] | shape 1 %, deformation 56 %, texture 43 % |
| 54E: concatenated - best single | +0.0 (+0.0, +0.0) [+0.0] | -7.9 (-8.6, -7.3) [-6.2] | -7.5 (-8.2, -6.8) [-4.7] | -5.2 (-5.5, -4.8) [-3.6] | shape -0 %, deformation 51 %, texture 49 % |
| concatenated: 54E - P | +0.0 (+0.0, +0.1) [+0.0] | +6.4 (+5.6, +7.2) [+5.5] * | +10.6 (+9.7, +11.5) [+12.6] * | +5.7 (+5.3, +6.1) [+6.0] * | shape 0 %, deformation 38 %, texture 62 % |
