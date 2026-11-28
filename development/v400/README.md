# MeteoOST v4.0.0 – Advanced Weather

Approved scope: 79 base products, not all verified. Production stays on v3.5.0 until acceptance. No synthetic fields in production.

## Architecture gates
- Probe actual DWD GRIB inventory, levels, units, grid, validity and accumulation metadata for each model before enabling products.
- Shared decoded field cache keyed by model, cycle, field, level and lead; derive products before rendering. Never mix runs. Missing inputs remain missing.
- Stage complete model outputs separately; validate manifests and file sizes before publication. Retain previous verified model on failure.
- Measure actual map size and runtime; enforce conservative 850 MB total static site budget including GEFS. Do not silently reduce HD quality or forecast coverage. Evaluate alternate storage/rendering if budget fails.
- Use categorical nearest-neighbor interpolation; interpolate wind components before direction; mask below-ground pressure levels.
- Preserve approved palette selections and Signature design, subtle actual terrain, collision avoidance, German-only state boundaries.
- Local calendar days Europe/Berlin, complete intervals only; extrema prefer interval fields; snow 10:1 labeled. UTCI only with adequate inputs. Experimental hazard diagnostics not warnings or probabilities.
- UI category/parameter/interval, search, favorites, persisted settings, model freshness, methods, HD and animation.

## Development sequence
1. Inventory and capacity measurement.
2. Shared data and rendering engine.
3. Classical fields.
4. Validated diagnostics and combinations.
5. UI and end-to-end tests.
6. Release after acceptance.

This branch is not deployed. Product catalog is a scope registry, not an availability claim.
