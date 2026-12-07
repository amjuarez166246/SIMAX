// Presentación: El método axisimétrico de SIMAV_AXISIMETRICO v1.5.0 (explicacion/, Auditoría A04, 2026-12-07)
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const fs = require("fs");
const path = require("path");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");
const DATA = JSON.parse(fs.readFileSync(path.join(__dirname, "data.json"), "utf8"));
const IMG = (f) => path.join(__dirname, "img", f);
const imsize = (f) => DATA.img_sizes[f];

const THEME = {
  name: "SIMAV Metodo ICF-UNAM",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1A1A1A", lt1: "FFFFFF", dk2: "14323A", lt2: "EEF4F4",
    accent1: "1B7F79", accent2: "6C3FC5", accent3: "E8862A",
    accent4: "2E9E5B", accent5: "D9A400", accent6: "C0392B",
    hlink: "1B7F79", folHlink: "6C3FC5",
  },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "El método axisimétrico de SIMAV_AXISIMETRICO v1.5.0";
pres.author = "Grupo de Física de Enjambres, ICF-UNAM";
pres.company = "ICF-UNAM";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.333, MX = 0.6;

async function icon(Comp, hex, px = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + hex, size: px }));
  const buf = await sharp(Buffer.from(svg)).resize(px, px).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}
pres.defineSlideMaster({
  title: "PORTADA", background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 1.9, w: 11.6, h: 1.7, fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: MX, y: 3.8, w: 11.0, h: 1.6, fontSize: 20, color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECCION", background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 2.3, y: 2.6, w: 10.2, h: 1.2, fontSize: 38, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 2.3, y: 3.85, w: 10.2, h: 1.0, fontSize: 19, color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENIDO", background: { color: HEX.lt1 }, margin: [0.4, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.35, w: W - 2 * MX, h: 0.85, fontSize: 30, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "SIMAV_AXISIMETRICO v1.5.0 · Método axisimétrico · ICF-UNAM", options: { x: MX, y: 7.05, w: 8, h: 0.3, fontSize: 10, color: "6B7C80", margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.05, w: 0.6, h: 0.3, fontSize: 10, color: "6B7C80", align: "right" },
});
let secIdx = 0;
function section(title, subtitle, sec) {
  pres.addSection({ title: sec });
}
function content(title, sec) {
  const s = pres.addSlide({ masterName: "CONTENIDO", sectionTitle: sec });
  s.addText(title, { placeholder: "title" });
  return s;
}
function card(s, x, y, w, h, name, fill = C.background2) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: name });
}
async function iconCircle(s, Comp, x, y, d, bg, name) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: bg }, line: { color: bg }, objectName: name + " (fondo)" });
  const pad = d * 0.24;
  s.addImage({ data: await icon(Comp, HEX.lt1), x: x + pad, y: y + pad, w: d - 2 * pad, h: d - 2 * pad, objectName: name, altText: name });
}
function img(s, f, x, y, w, alt) {
  const [pw, ph] = imsize(f);
  s.addImage({ path: IMG(f), x, y, w, h: w * ph / pw, objectName: alt, altText: alt });
  return w * ph / pw;
}
const tcell = (t, o = {}) => ({ text: t, options: { fontSize: 13, color: C.text1, valign: "middle", ...o } });
const thead = (t, o = {}) => ({ text: t, options: { fontSize: 13, bold: true, color: C.background1, fill: { color: C.text2 }, valign: "middle", ...o } });
const code = (s, txt, x, y, w, h, fs = 12) => {
  card(s, x, y, w, h, "Seudocódigo", "F4F7F7");
  s.addText(txt, { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: h - 0.3, fontFace: "Courier New", fontSize: fs, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
};
const note = (s, t, y = 6.35, color = C.accent1) => s.addText(t, { x: MX, y, w: 12.1, h: 0.6, fontSize: 14, italic: true, color, isTextBox: true, margin: 0 });

(async () => {
  // 1 Portada
  pres.addSection({ title: "Inicio" });
  let s = pres.addSlide({ masterName: "PORTADA", sectionTitle: "Inicio" });
  s.addText("El método axisimétrico de SIMAV", { placeholder: "title" });
  s.addText([
    { text: "Del experimento de Townsend pulsado del ICF-UNAM a un modelo 2D (r, z) verificado y a su inversión con SIMAV-Fit", options: { breakLine: true } },
    { text: "Versión 1.5.0 · Grupo de Física de Enjambres, ICF-UNAM · diciembre de 2026", options: { fontSize: 15, color: "9FC3C0" } },
  ], { placeholder: "body" });
  s.addShape(pres.shapes.OVAL, { x: 10.2, y: 0.7, w: 2.3, h: 2.3, fill: { color: C.accent2, transparency: 55 }, line: { color: C.accent2, transparency: 55 }, objectName: "Motivo" });
  s.addShape(pres.shapes.OVAL, { x: 10.85, y: 1.35, w: 1.0, h: 1.0, fill: { color: C.accent3 }, line: { color: C.accent3 }, objectName: "Motivo núcleo" });
  s.addNotes("Presentación didáctica que acompaña a explicacion/01, 02 y 03. Todas las cifras vienen de corridas guardadas en verification_results/ o de la Auditoría A04.");

  // 2 Motivación
  const S1 = "1. Del experimento al modelo";
  section("Del experimento al modelo", "Qué se mide en el laboratorio y por qué hace falta la geometría (r, z)", S1);
  s = content("El experimento TRT del ICF-UNAM", S1);
  img(s, "fig01_esquema_camara.png", MX, 1.35, 7.6, "Esquema de la cámara en (r, z)");
  const pts = DATA.experimento;
  for (let i = 0; i < pts.length; i++) {
    const y = 1.4 + i * 1.15;
    card(s, 8.6, y, 4.13, 1.0, "Dato " + i);
    s.addText([{ text: pts[i][0], options: { bold: true, fontSize: 15, color: C.text2, breakLine: true } }, { text: pts[i][1], options: { fontSize: 12.5, color: C.text1 } }], { x: 8.8, y: y + 0.08, w: 3.8, h: 0.86, valign: "middle", isTextBox: true, margin: 0 });
  }
  note(s, "Un pulso láser libera electrones; su movimiento induce corriente en el colector. La forma de onda contiene v_e, α−η, D_L y las reacciones de los iones.", 5.55);

  // 3 Método axisimétrico
  const S2 = "2. El método axisimétrico";
  section("El método axisimétrico (r, z)", "Geometría, reducción exacta 3D→2D, fronteras y circuito", S2);
  s = content("Reducción exacta de 3D a 2D", S2);
  const red = [
    [fa.FaBullseye, "Láser axial", "Fuente en el cátodo S_r(r) = 8/(πD²)·exp(−8r²/D²): axisimétrica por construcción, integrada exactamente por celda."],
    [fa.FaArrowsAltH, "Láser transversal", "Haz horizontal a altura z₀. Su promedio azimutal es exacto: exp(−4mr²/D²)·I₀(4mr²/D²), con cuadratura de Gauss–Legendre de 4 puntos."],
    [fa.FaBalanceScale, "Por qué es exacto", "Sin carga espacial la ecuación es lineal y el campo de ponderación del colector no depende de θ: la corriente 3D es igual a la 2D."],
    [fa.FaExclamationTriangle, "Cuándo deja de serlo", "Con carga espacial ⟨n·E⟩ ≠ n̄·Ē. El código avisa si la distorsión de campo supera 2 % en modo transversal o híbrido."],
  ];
  for (let i = 0; i < 4; i++) {
    const col = i % 2, row = Math.floor(i / 2), x = MX + col * 6.15, y = 1.45 + row * 2.45;
    card(s, x, y, 5.95, 2.25, red[i][1]);
    await iconCircle(s, red[i][0], x + 0.25, y + 0.25, 0.7, i === 3 ? HEX.accent3 : HEX.accent1, red[i][1]);
    s.addText(red[i][1], { x: x + 1.1, y: y + 0.25, w: 4.6, h: 0.7, fontSize: 18, bold: true, color: C.text2, valign: "middle", isTextBox: true, margin: 0 });
    s.addText(red[i][2], { x: x + 0.25, y: y + 1.05, w: 5.45, h: 1.1, fontSize: 14, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
  }
  note(s, "Fronteras: cátodo con fotoemisión y retrodifusión (ideal, Thomson–Loeb o Robin); ánodo absorbente o de flujo cero para iones +; eje con simetría; pared con flujo cero.", 6.4, C.text1);

  // 4 EDP
  s = content("Sistema de ecuaciones: 4 especies + Poisson", S2);
  const eqs = [
    ["Continuidad", "∂ₜn_k + (1/r)∂ᵣ(rΓ_{k,r}) + ∂_zΓ_{k,z} = S_k,   Γ_k = v_k n_k − D_k ∇n_k"],
    ["Tensor de difusión", "D = D_T I + (D_L − D_T) ê êᵀ,   ê = E/|E|   (D_rz ≠ 0 solo con carga espacial)"],
    ["Reacciones (flux_coupled_2007)", "S_e = (α−η)Γ_e∥ + δΓ_ν∥;  S_ν = ηΓ_e∥ − (δ+σ)Γ_ν∥;  S_ns = σΓ_ν∥;  S_p = αΓ_e∥"],
    ["Poisson 2D", "(1/r)∂ᵣ(r∂ᵣφ) + ∂²_zφ = −(e/ε₀)(n_p − n_e − n_ν − n_ns);  φ(z=0)=0, φ(z=d)=V"],
    ["Corriente y circuito", "I_Sato = (e/d) Σ A_i Δz_j Γ_z (r ≤ R_elec);   τ_RC dI_meas/dt + I_meas = I_Sato"],
  ];
  const et = [[thead("Bloque"), thead("Ecuación (forma implementada)")]].concat(eqs.map(r => [tcell(r[0], { bold: true }), tcell(r[1], { fontFace: "Cambria", fontSize: 13 })]));
  s.addTable(et, { x: MX, y: 1.45, w: 12.1, colW: [3.0, 9.1], rowH: 0.78, border: { type: "solid", pt: 0.75, color: "C9D6D6" } });
  note(s, "Modo standard_drift: Γ_k∥ se sustituye por |v_k| n_k. Con tablas de gas, α, η, v, D y las movilidades iónicas siguen el E/N local.", 6.25, C.text1);

  // 5 Discretización
  const S3 = "3. Discretización y algoritmo";
  section("Discretización y algoritmo", "Volúmenes finitos, paso adaptativo y seudocódigo", S3);
  s = content("Volúmenes finitos conservativos", S3);
  const disc = [
    ["Malla", "r: núcleo fino en r ≤ 1.2D (45 % de las celdas) + estiramiento senh (β = 2.5). z: uniforme, o refinada en z₀ (40 %, β = 1.8)."],
    ["Flujo en caras", "SG–MUSCL: Scharfetter–Gummel si |Pe| ≤ 2; MUSCL-Koren + difusión centrada si |Pe| > 2 o D → 0."],
    ["Tiempo", "SSPRK2/3 con Δt = min(CFL/(v/Δz), 0.22/Σ D/Δ², 0.35/tasa de reacción)."],
    ["Fase iónica", "Conmutación automática tras el tránsito si δ = 0; paso multitasa M:1 si δ > 0 sin carga espacial."],
    ["Poisson", "DST en z + Thomas en r (O(N_r N_z log N_z)); modos propios radiales si z está refinada."],
  ];
  for (let i = 0; i < disc.length; i++) {
    const y = 1.4 + i * 0.98;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y, w: 2.6, h: 0.82, rectRadius: 0.08, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "Etiqueta " + disc[i][0] });
    s.addText(disc[i][0], { x: MX + 0.12, y, w: 2.4, h: 0.82, fontSize: 16, bold: true, color: C.background1, valign: "middle", isTextBox: true, margin: 0 });
    s.addText(disc[i][1], { x: MX + 2.8, y, w: 9.3, h: 0.82, fontSize: 14, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
  }
  note(s, DATA.nota_sg, 6.35, C.accent6);

  // 6 Seudocódigo directo
  s = content("Seudocódigo: simulación directa", S3);
  code(s, DATA.pseudo_directo, MX, 1.35, 12.1, 5.45, 12);

  // 7 Seudocódigo SIMAV-Fit
  s = content("Seudocódigo: SIMAV-Fit en dos fidelidades", S3);
  code(s, DATA.pseudo_fit, MX, 1.35, 7.9, 5.45, 11.5);
  const fx = [["Fijos (medidos)", "d, p, T, τ_RC, FWHM del láser, geometría, D_T"], ["Ajustados (ns)", "v_e, α−η, α+η, D_L; A, b, t₀ por traza"], ["Ajustados (µs)", "K₀ de iones, δ, σ"]];
  for (let i = 0; i < 3; i++) {
    const y = 1.35 + i * 1.85;
    card(s, 8.75, y, 3.98, 1.65, fx[i][0]);
    s.addText([{ text: fx[i][0], options: { bold: true, fontSize: 16, color: C.text2, breakLine: true } }, { text: fx[i][1], options: { fontSize: 14, color: C.text1 } }], { x: 8.95, y: y + 0.12, w: 3.6, h: 1.4, valign: "top", isTextBox: true, margin: 0, paraSpaceAfter: 4 });
  }

  // 8 Precisión literatura
  const S4 = "4. Precisión y autoconsistencia";
  section("Precisión y autoconsistencia", "Literatura, paridad de motores, carga espacial y SIMAV-Fit", S4);
  s = content("9 casos contra referencias externas (9/9)", S4);
  const vt = [[thead("Caso"), thead("Referencia"), thead("Error RMS")]].concat(DATA.verificacion.map(r => [tcell(r[0]), tcell(r[1]), tcell(r[2], { align: "right" })]));
  s.addTable(vt, { x: MX, y: 1.4, w: 7.4, colW: [2.7, 2.9, 1.8], rowH: 0.48, border: { type: "solid", pt: 0.75, color: "C9D6D6" }, fontSize: 12 });
  img(s, "verify_figs8_9b_oracle.png", 8.2, 1.45, 4.55, "Figs. 8 y 9(b) frente al oráculo 1D");
  s.addText(DATA.verificacion_nota, { x: 8.2, y: 3.35, w: 4.55, h: 2.6, fontSize: 13, color: C.text1, valign: "top", isTextBox: true, margin: 0 });

  // 9 Paridad y carga espacial
  s = content("Paridad de motores y carga espacial fuerte", S4);
  img(s, "fig06_carga_espacial_distorsion.png", MX, 1.4, 5.6, "Distorsión de campo frente a N0");
  const par = DATA.paridad;
  for (let i = 0; i < par.length; i++) {
    const y = 1.4 + i * 1.25;
    card(s, 6.6, y, 6.13, 1.1, "Paridad " + i);
    s.addText(par[i][0], { x: 6.8, y: y + 0.08, w: 2.3, h: 0.94, fontSize: 24, bold: true, color: C.accent1, valign: "middle", isTextBox: true, margin: 0, fontFace: THEME.headFontFace });
    s.addText(par[i][1], { x: 9.1, y: y + 0.08, w: 3.5, h: 0.94, fontSize: 13, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
  }

  // 10 SIMAV-Fit A1-A10 y A04
  s = content("SIMAV-Fit: criterios A1–A10 y revisión A04", S4);
  const at = [[thead("Prueba"), thead("Resultado")]].concat(DATA.a1a10.map(r => [tcell(r[0], { bold: true }), tcell(r[1])]));
  s.addTable(at, { x: MX, y: 1.4, w: 6.4, colW: [0.9, 5.5], rowH: 0.47, border: { type: "solid", pt: 0.75, color: "C9D6D6" }, fontSize: 12 });
  const ct = [[thead("Cobertura 1σ (20 semillas)"), thead("v_e"), thead("α−η"), thead("D_L")]].concat(DATA.cobertura.map(r => [tcell(r[0]), tcell(r[1], { align: "center" }), tcell(r[2], { align: "center" }), tcell(r[3], { align: "center" })]));
  s.addTable(ct, { x: 7.3, y: 1.4, w: 5.43, colW: [3.03, 0.8, 0.8, 0.8], rowH: 0.62, border: { type: "solid", pt: 0.75, color: "C9D6D6" }, fontSize: 12 });
  s.addText(DATA.cobertura_nota, { x: 7.3, y: 4.7, w: 5.43, h: 1.4, fontSize: 13, color: C.text1, valign: "top", isTextBox: true, margin: 0 });

  // 11 Casos borde (gráfica nativa)
  s = content("Casos borde de datos reales (A04)", S4);
  s.addChart(pres.charts.BAR, DATA.casos_chart, {
    x: MX, y: 1.35, w: 7.6, h: 5.0, barDir: "bar", barGrouping: "clustered",
    showTitle: true, title: "Sesgo relativo (%) con el flujo por omisión", titleFontSize: 13, titleFontFace: "+mn-lt", titleColor: HEX.dk2,
    chartColors: [HEX.accent1, HEX.accent3, HEX.accent2], showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt",
    catAxisLabelFontSize: 11, valAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelColor: "4E6A6E", valAxisLabelColor: "4E6A6E", valGridLine: { color: "DDE6E6", size: 0.75 }, catGridLine: { style: "none" }, catAxisLabelPos: "low",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelFontFace: "+mn-lt", dataLabelColor: HEX.dk1, dataLabelFormatCode: "0.0",
  });
  const cb = DATA.casos_texto;
  for (let i = 0; i < cb.length; i++) {
    const y = 1.35 + i * 1.28;
    card(s, 8.5, y, 4.23, 1.13, "Caso " + i);
    s.addText([{ text: cb[i][0], options: { bold: true, fontSize: 14, color: C.text2, breakLine: true } }, { text: cb[i][1], options: { fontSize: 12, color: C.text1 } }], { x: 8.68, y: y + 0.06, w: 3.9, h: 1.02, valign: "middle", isTextBox: true, margin: 0 });
  }

  // 12 LXCat v2
  const S5 = "5. Datos de gas y reproducibilidad";
  section("Datos de gas y reproducibilidad", "LXCat v2, definiciones bulk/flux, criterios M9 y trazabilidad", S5);
  s = content("LXCat v2: de un archivo de LXCat a una tabla validada", S5);
  const flow = ["Archivo de la fuente", "Lector por formato (6)", "Columnas con procedencia", "Malla unión + PCHIP log-log", "Validación y matriz bulk/flux", "Corrida con manifiesto"];
  for (let i = 0; i < flow.length; i++) {
    const x = MX + i * 2.05;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.45, w: 1.8, h: 1.05, rectRadius: 0.08, fill: { color: i === 0 ? C.accent2 : C.text2 }, line: { color: i === 0 ? C.accent2 : C.text2 }, objectName: "Paso " + i });
    s.addText(flow[i], { x: x + 0.08, y: 1.45, w: 1.64, h: 1.05, fontSize: 13, bold: true, color: C.background1, align: "center", valign: "middle", isTextBox: true, margin: 0 });
    if (i < flow.length - 1) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 1.82, y: 1.8, w: 0.2, h: 0.35, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "Flecha " + i });
  }
  img(s, "fig07_bulk_flux_pt_sst.png", MX, 2.8, 4.4, "Conversión bulk/flux y PT/SST");
  s.addText(DATA.lxcat_texto.map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < DATA.lxcat_texto.length - 1 } })), { x: 5.3, y: 2.85, w: 7.43, h: 3.7, fontSize: 14, color: C.text1, valign: "top", isTextBox: true, margin: 0, paraSpaceAfter: 6 });

  // 13 Reproducibilidad
  s = content("Reproducibilidad y empaquetado", S5);
  const rp = DATA.reproducibilidad;
  for (let i = 0; i < rp.length; i++) {
    const col = i % 2, row = Math.floor(i / 2), x = MX + col * 6.15, y = 1.45 + row * 1.7;
    card(s, x, y, 5.95, 1.5, rp[i][0]);
    await iconCircle(s, [fa.FaFingerprint, fa.FaBoxOpen, fa.FaCodeBranch, fa.FaClipboardCheck, fa.FaTags, fa.FaHistory][i], x + 0.22, y + 0.38, 0.72, HEX.accent1, rp[i][0]);
    s.addText([{ text: rp[i][0], options: { bold: true, fontSize: 16, color: C.text2, breakLine: true } }, { text: rp[i][1], options: { fontSize: 13, color: C.text1 } }], { x: x + 1.15, y: y + 0.12, w: 4.6, h: 1.26, valign: "middle", isTextBox: true, margin: 0 });
  }

  // 14 Otros usos
  const S6 = "6. Usos y fronteras";
  section("Otros usos y fronteras de aplicación", "Qué más puede estudiarse con el código y dónde termina su validez", S6);
  s = content("Otros usos del código", S6);
  const uses = DATA.usos;
  const icons = [fa.FaBolt, fa.FaLeaf, fa.FaSun, fa.FaBroadcastTower];
  for (let i = 0; i < uses.length; i++) {
    const col = i % 2, row = Math.floor(i / 2), x = MX + col * 6.15, y = 1.45 + row * 2.6;
    card(s, x, y, 5.95, 2.4, uses[i][0]);
    await iconCircle(s, icons[i], x + 0.25, y + 0.25, 0.72, [HEX.accent3, HEX.accent4, HEX.accent5, HEX.accent2][i], uses[i][0]);
    s.addText(uses[i][0], { x: x + 1.12, y: y + 0.25, w: 4.6, h: 0.72, fontSize: 17, bold: true, color: C.text2, valign: "middle", isTextBox: true, margin: 0 });
    s.addText(uses[i][1], { x: x + 0.25, y: y + 1.05, w: 5.45, h: 1.25, fontSize: 13.5, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
  }

  // 15 Fluido vs PIC
  s = content("Frontera fluido – partículas (PIC-MCC)", S6);
  const pt = [[thead("Situación"), thead("Modelo de fluido (SIMAV)"), thead("PIC-MCC")]].concat(DATA.pic.map(r => [tcell(r[0], { bold: true }), tcell(r[1]), tcell(r[2])]));
  s.addTable(pt, { x: MX, y: 1.35, w: 12.1, colW: [3.6, 4.25, 4.25], rowH: 0.6, border: { type: "solid", pt: 0.75, color: "C9D6D6" }, fontSize: 12 });
  note(s, DATA.pic_nota, 6.25, C.text1);

  // 16 Hoja de ruta y guía rápida
  const S7 = "7. Hoja de ruta";
  section("Hoja de ruta y guía rápida", "Bloque G (v1.5.1), fase E3 y cómo empezar a usar el código", S7);
  s = content("Siguientes pasos y guía rápida", S7);
  const rm = DATA.hoja_ruta;
  for (let i = 0; i < rm.length; i++) {
    const y = 1.4 + i * 1.05;
    s.addShape(pres.shapes.OVAL, { x: MX, y: y + 0.1, w: 0.7, h: 0.7, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "Etapa " + i });
    s.addText(String(i + 1), { x: MX, y: y + 0.1, w: 0.7, h: 0.7, fontSize: 18, bold: true, color: C.background1, align: "center", valign: "middle", isTextBox: true, margin: 0 });
    s.addText([{ text: rm[i][0], options: { bold: true, fontSize: 15, color: C.text2, breakLine: true } }, { text: rm[i][1], options: { fontSize: 12.5, color: C.text1 } }], { x: MX + 0.9, y, w: 5.6, h: 0.95, valign: "middle", isTextBox: true, margin: 0 });
  }
  code(s, DATA.guia_rapida, 7.3, 1.4, 5.43, 5.0, 12);

  // 17 Cierre
  pres.addSection({ title: "Cierre" });
  s = pres.addSlide({ masterName: "PORTADA", sectionTitle: "Cierre" });
  s.addText("En resumen", { placeholder: "title" });
  s.addText(DATA.cierre.map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < DATA.cierre.length - 1 } })), { x: MX, y: 3.8, w: 11.6, h: 3.0, fontSize: 19, color: C.background2, valign: "top", isTextBox: true, margin: 0, paraSpaceAfter: 8 });

  const out = path.join(__dirname, "Presentacion_Metodo_Axisimetrico_SIMAV.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("written", out);
})();
