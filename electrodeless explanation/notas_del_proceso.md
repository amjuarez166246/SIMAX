# Notas del proceso: generación volumétrica de electrones semilla a 355 nm

Fecha: 4 de diciembre de 2026. Archivo de memoria para retomar el trabajo.

## Productos en esta carpeta
- `informe_mecanismos_volumetricos_355nm.tex/.pdf`, `references.bib`, `estimates.json`: informe técnico en español (LaTeX).
- `Physica Scripta 1.1 (marked).docx/.pdf`: manuscrito revisado; azul = nuevo, gris = sustituido.
- `Physica Scripta 1.1 (clean).docx/.pdf`: versión limpia; las consultas a los autores van resaltadas en amarillo.

## Conclusión física principal
- Mecanismo más probable: REMPI (1+1, 1+1+1, 2+1) de impurezas traza (HAP de aceites y elastómeros; NO en mezclas con N2/O2).
- Excluidos con haz sin enfocar: MPI del gas (Xe y O2 requieren 4 fotones, N2 5), calentamiento de electrones preexistentes (~1e-7 electrones libres; ~1e-5 eV por bremsstrahlung inverso), fotodesprendimiento con campo DC, metaestables (energía insuficiente con un fotón), polvo.
- Exponentes 1.06–1.60 en Xe: consistentes con saturación de escalones resonantes en un haz gaussiano (F pico 1.3e16–8.8e16 cm^-2 para 3–20 mJ).
- Desviaciones de alpha/N: iones positivos semilla, alpha_app ≈ 2(d − z*)/(z* d), escala con 1/N.
- Desviaciones de ND_L: ancho de la fuente, ND_L,app ≈ ND_L + N σz² W/(2 z*), escala con N.
- Haz enfocado (f = 30 cm): MPI de 4 fotones del Xe cerca de la cintura (1e5 a >1e9 pares de iones según energía y M²).

## Supuestos de cálculo
Haz de 6 mm FWHM (w0 = 5.1 mm, A_ef = 0.408 cm²), τ = 4.5 ns, L = 120 mm, σ^(4) ~ 1e-113, σ^(5) ~ 1e-145 (cgs), σ resonantes 1e-17–3e-16 cm².

## Pendientes para los autores (consultas en el manuscrito)
1. Confirmar si 6 mm es FWHM o diámetro 1/e².
2. Indicar si la alta tensión es DC continua, la frecuencia de repetición y si se enmascaró el haz fuera del campo uniforme.
3. Explicar cómo se extrajo (α−η)/N de los transitorios L2.
4. Indicar la energía de pulso usada con el haz enfocado.
5. Citas no verificadas: JDU2024, GERSON2025, REFSIMAV, Brambring 1964, Ruíz-Vargas/Vargas-Ruiz 2014, Omiri 2014, Herzberg, Smith y Španěl 1995, Šašić et al 2025.
6. Considerar citar el póster GEC 2020 (266 nm en O2) del mismo grupo.

## Experimentos sugeridos (orden de prioridad)
Barrido de altura z0 con la platina (W de la pendiente), exponente a baja energía (0.1–3 mJ), prueba de área N ∝ A^(1−n), trampas frías a 195 K y 77 K, dopaje con NO o tolueno, componente iónica semilla, enmascarar el haz fuera del campo uniforme.

## Versión 1.2 con SIMAV Cylindric (4 dic 2026)
- Código revisado: carpeta "Simav 3D" (es SIMAV Cylindric, 2D axisimétrico r–z; extensión del código 1D de de Urquijo et al. 2007). Ya incluye modos `transverse_volume` e `hybrid_volume_cathode`, corriente de Shockley–Ramo y Poisson opcional.
- Resultados clave (O2, 110 Td, 13 Torr): T_e = 156.9 ns (cátodo) y T_e* = 67.9 ns con haz a 17 mm del cátodo (z* = 13 mm al ánodo). El "z* = 17 mm" de la Fig. 4 parece medido desde el cátodo.
- Barrido de altura simulado: W recuperado con 0.75 % de error.
- Partición de carga semilla: Q_e/Q_tot = z*/d con error < 0.1 %.
- ND_L aparente en exceso: 3.5e22 (3.1 Torr) a 1.5e23 cm^-1 s^-1 (13 Torr), 70–85 % del analítico, ∝ N y ∝ 1/n.
- Espacio de carga (Xe, 8.13 Torr): 2 % de distorsión con ~1e6 pares (fuente de 0.5 mm) y ~3e7 (haz sin enfocar).
- Pendiente: los parámetros de Xe usados son representativos; sustituir por los PTT medidos. Falta el procedimiento de extracción de (α−η)/N de los autores para cuantificar el sesgo directamente.
- Archivos en `electrodeless explanation/simav_verification/`.
