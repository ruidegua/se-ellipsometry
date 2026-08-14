"""Debug: time the 3-layer Cauchy fit."""
import time
import numpy as np
from se_ellipsometry.core.dispersion import build_dispersion
from se_ellipsometry.core.layer import DispersionModel, layer_substrate, layer_air, layer_model
from se_ellipsometry.core.structure import Structure
from se_ellipsometry.optics.se_forward import generate
from se_ellipsometry.fitting import fit

print('[1] build 3-layer truth (air | 100A SiO2 | Si-Cauchy)...', flush=True)
sub = layer_substrate(source='model')
sub_dm = DispersionModel('Cauchy')
sub_dm.param_dict['A'].value = 3.5
sub.dispersion_models = [sub_dm]
film = layer_model(build_dispersion('Cauchy'), thickness_ang=100.0, name='SiO2')
film.dispersion_models[0].param_dict['A'].value = 1.46
s = Structure([sub, film, layer_air()])

print('[2] generate...', flush=True)
t0 = time.perf_counter()
wl, psi, delta = generate(s, 70.0, (400, 800))
print(f'    gen took {time.perf_counter()-t0:.3f}s, npts={len(wl)}', flush=True)

print('[3] fit n_starts=1 (6 vars: A_sub, B, C, A_film, B, C)...', flush=True)
t0 = time.perf_counter()
result = fit(s, wl, psi, delta, aoi=70.0, n_starts=1)
print(f'    fit took {time.perf_counter()-t0:.3f}s', flush=True)
print(result.summary(), flush=True)