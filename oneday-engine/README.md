# oneday-engine

Motor propio de video voxel 3D en primera persona para @oneday.inside (1080x1920, 30 fps, solo SFX).
Render por software (ModernGL + Mesa llvmpipe, sin GPU), una escena por job en GitHub Actions.

## Estructura
- `e3.py` renderer (cajas biseladas, sombras, luces, quads emisivos, post: DOF/bloom/viñeta/grano)
- `world.py` ambientes (bedroom, kitchen, park), personajes y manos
- `render.py` tomas (`shot()`), HUD, subtítulos, overlays, render por escena
- `audio.py` SFX procedurales  |  `join.py` une escenas + audio
- `scripts/NN_nombre.json` un guion por video (datos, no código)
- `.github/workflows/render.yml` render en paralelo (una escena = un job)

## Usar
Actions > render > Run workflow (campo `script`), o subir un JSON nuevo a `scripts/`.
El MP4 final queda como artefacto del run (14 días).
Local: `SCRIPT=scripts/01_type1_diabetes.json OUT=out python render.py render` ; `python audio.py` ; `python join.py`.
Vista previa: `python render.py preview 0:3.7 3:2.0` (escena:segundo) -> out/prev.png
