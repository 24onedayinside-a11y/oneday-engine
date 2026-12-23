# oneday-engine (guía corta para Claude)
- Un video = un JSON en `scripts/` con `scenes[]`: text (usa *acento* y `|` para saltos en el título), env (bed_m, bed_n, kit_m, kit_e, park, park_low), place, time, g0/g1 (glucosa inicial/final; el HUD la muestra), shot (clave definida en `render.shot()`), overlay (inset_pancreas, inset_immune, target1, target2, bar70, bar24, count, end, null), npc (línea de un personaje).
- Para tomas nuevas: añadir un `elif key==...` en `shot()` de render.py. Evita reescribir módulos; edita solo lo necesario.
- Verifica con `python render.py preview 3:2.0` antes de disparar el workflow.
- Reglas del canal: inglés, sin voz ni música, 65-90 s, datos médicos verificados (CDC/NIDDK/ADA/NIH), sin mostrar adultos fumando, sin sustos.
- Tiempo: ~0.5 s por fotograma por núcleo a 810x1440 (se reescala a 1080x1920).
