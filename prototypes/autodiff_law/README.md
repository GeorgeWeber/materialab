# Prototype: gradients for any constitutive law

A crystal plasticity law is written as the equations of its update, `r(...) = 0`.
Autodiff supplies the local Newton Jacobian, the consistent tangent and the
parameter derivatives. `Sensitivity` adds the implicit step through equilibrium,
so changing the law means changing `r` and nothing else.

This is a prototype, not part of the materialite package. It needs jax:

```
pip install jax
python fit.py fits.json            # fit laws to noisy synthetic curves
python checks.py fits.json checks.json
```

- `autodiff_law.py`: turns a residual into a SmallStrainFFT constitutive model
- `laws.py`: three laws (Voce hardening, backstress, dislocation density)
- `fit.py`, `checks.py`: the experiments

Known limits: small strain, one phase, laws local to a point. A single very large
strain increment that the built-in model handles can fail here.
