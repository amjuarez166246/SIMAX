# Retomar aquí — Auditoría A03 (6 de diciembre de 2026)

Archivo de memoria para continuar el trabajo en otra sesión, con Claude o con Antigravity.

## Estado del repositorio al corte

- Carpeta: `C:\Users\unam1\OneDrive\Desktop\Simav 3D`.
- `HEAD = 152ceb9`: Fase E1, LXCat v1.
- Etiquetas existentes:
  - `v1.1-audit-fixes`;
  - `v1.2-rename`;
  - `v1.2-es-docs`;
  - `v1.3-reaudit-fixes` (= `998a1df`).
- Sin commit:
  - `shared/verification.py`: solo cambio de finales de línea (CRLF);
  - `docs/RESUME_HERE_2026-12-04_REAUDITORIA.md`;
  - la presentación reparada y su fuente;
  - `ajuste_datos_experimentales/`;
  - los archivos de A03.
- Archivos sueltos en la raíz (decide el usuario):
  - `README-1.md`;
  - `ANTIGRAVITY_TASKS_REAUDITORIA.md`;
  - `RESUME_HERE_2026-12-04_REAUDITORIA.md`;
  - `Reauditoria_...md`;
  - `Presentacion_..._5_DIc_2026.pptx`;
  - `SIMAV_AXISIMETRICO_Respaldo_Sesion_2026-12-06.zip` (respaldo que generó Antigravity, con un git bundle).

## Lo que se hizo en A03

1. **Se verificaron R1–R8 de la Fase D con corridas propias**, en Numba y TF-XLA, sobre una copia limpia de `152ceb9`.
   - Cumplen: R2, R3, R4, R5, R6 (ambas condiciones del ánodo), R7 y R8.
   - R1 cumple lo pedido, pero aparece el hallazgo F1.
   - En R8 la guarda depende de que se pase un argumento opcional (F5, menor).
2. **Carga espacial fuerte** (N₀ hasta 10¹⁰, ΔE/E₀ hasta 20): estable en ambos motores.
   - Convergencia en Δt: 0.2–0.4 % RMS con coeficientes fijos y 1.3–1.8 % con tabla.
3. **Hallazgos nuevos:**
   - F1: procedencia de los instaladores;
   - F2: lector LXCat por subcadenas; en un caso, α/N × 1.17 × 10⁵ y D = 0 sin aviso;
   - F3: `--gas-table` y el manifiesto;
   - F4: aviso de validez de los coeficientes fijos;
   - F5: guarda del extractor;
   - F6: Docker.
4. **Se especificaron** LXCat v2 (E1.1) y SIMAV-Fit (E2), con 10 criterios de aceptación.

## Entregables (en la carpeta del proyecto)

- `docs/es/Auditoria_A03_Fase_D_LXCat_v1_y_Hoja_Ruta_E_2026-12-06.md`: reporte.
- `docs/ANTIGRAVITY_TASKS_A03_FASE_E.md`: prompt para Antigravity (F0–F6, E1.1 y E2).
- `docs/es/Presentacion_SIMAV_AXISIMETRICO_ICF_UNAM_A03.pptx` y su fuente en `docs/es/presentacion_fuente_A03/`.
- `verification_results/audit_A03/`: guiones y CSV.

## Versionado acordado

1. Etiquetar `152ceb9` como `v1.3.1-lxcat-v1`.
2. Trabajar en la rama `fase-e-a03`.
3. Publicar `v1.4.0-a03` (F0–F6), `v1.4.1-lxcat-v2` (E1.1) y `v1.5.0-simav-fit` (E2).
4. No mover ninguna etiqueta anterior; los instaladores viejos van a `dist/archive/<versión>/`.

## Siguiente paso

1. Pasar `docs/ANTIGRAVITY_TASKS_A03_FASE_E.md` a Antigravity en modo Planning.
2. Mientras tanto, el grupo prepara:
   - un archivo real por formato (LXCat UNAM, BOLSIG+, LoKI-B) para SF₆ y N₂;
   - 3–5 formas de onda del ICF con disparo en blanco, τ_RC medido, d, p y T.
3. Después de `v1.4.0-a03`, pedir la **auditoría A04**: verificar F1–F6 y los lectores de E1.1 con archivos reales.

## Prompt sugerido para reanudar con Claude

> Retoma el proyecto SIMAV_AXISIMETRICO en la carpeta "Simav 3D". Lee `docs/RESUME_HERE_2026-12-06_A03.md` y `docs/es/Auditoria_A03_Fase_D_LXCat_v1_y_Hoja_Ruta_E_2026-12-06.md`. Revisa `git log --oneline -20` y `git tag`, y haz la auditoría A04 de lo que Antigravity haya implementado de `docs/ANTIGRAVITY_TASKS_A03_FASE_E.md`, con números propios y en los dos motores. Usa nombres incrementales (A04) y no sobrescribas entregables anteriores.

## Restricciones permanentes

- No tocar `electrodeless explanation/`.
- No borrar archivos del usuario: moverlos a `_to_delete/`.
- No editar `dist/*.exe` a mano.
- Conservar los originales en inglés.
- Solo recomendaciones sustantivas.
- Español formal y amable.
