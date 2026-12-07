// Presentación SIMAV_AXISIMETRICO — Grupo de Física de Enjambres, ICF-UNAM (2026-12-04)
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const md = require("react-icons/md");
const fs = require("fs");
const path = require("path");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");
const DATA = JSON.parse(fs.readFileSync(path.join(__dirname, "data.json"), "utf8"));

const THEME = {
  name: "SIMAV ICF-UNAM",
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
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "SIMAV_AXISIMETRICO — Simulador axisimétrico 2D de Townsend pulsado";
pres.author = "Grupo de Física de Enjambres, ICF-UNAM";
pres.company = "ICF-UNAM";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.333, H = 7.5, MX = 0.6;

async function icon(Comp, hex, px = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + hex, size: px }));
  const buf = await sharp(Buffer.from(svg)).resize(px, px).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

// ---------------- Layouts ----------------
pres.defineSlideMaster({
  title: "PORTADA",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 2.0, w: 11.5, h: 1.6, fontSize: 48, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: MX, y: 3.8, w: 11.0, h: 1.4, fontSize: 22, color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECCION",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 2.3, y: 2.6, w: 10.2, h: 1.2, fontSize: 40, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 2.3, y: 3.85, w: 10.2, h: 1.0, fontSize: 20, color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENIDO",
  background: { color: HEX.lt1 },
  margin: [0.4, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.35, w: W - 2 * MX, h: 0.85, fontSize: 32, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "SIMAV_AXISIMETRICO · ICF-UNAM", options: { x: MX, y: 7.05, w: 6, h: 0.3, fontSize: 10, color: "6B7C80", margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.05, w: 0.6, h: 0.3, fontSize: 10, color: "6B7C80", align: "right" },
});

let secIdx = 0;
function section(title, subtitle, sec) {
  pres.addSection({ title: sec });
  const s = pres.addSlide({ masterName: "SECCION", sectionTitle: sec });
  secIdx += 1;
  s.addShape(pres.shapes.OVAL, { x: 0.85, y: 2.75, w: 1.1, h: 1.1, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "Número de sección" });
  s.addText(String(secIdx), { x: 0.85, y: 2.75, w: 1.1, h: 1.1, fontSize: 40, bold: true, color: C.background1, align: "center", valign: "middle", isTextBox: true, margin: 0, fontFace: THEME.headFontFace });
  s.addText(title, { placeholder: "title" });
  s.addText(subtitle, { placeholder: "body" });
  return s;
}
function content(title, sec) {
  const s = pres.addSlide({ masterName: "CONTENIDO", sectionTitle: sec });
  s.addText(title, { placeholder: "title" });
  return s;
}
function card(s, x, y, w, h, name, fill = C.background2) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: name });
}
async function iconCircle(s, Comp, x, y, d, bg, fg = HEX.lt1, name = "Icono") {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: bg }, line: { color: bg }, objectName: name + " (fondo)" });
  const pad = d * 0.24;
  s.addImage({ data: await icon(Comp, fg), x: x + pad, y: y + pad, w: d - 2 * pad, h: d - 2 * pad, objectName: name, altText: name });
}
const tcell = (t, o = {}) => ({ text: t, options: { fontSize: 14, color: C.text1, valign: "middle", ...o } });
const thead = (t, o = {}) => ({ text: t, options: { fontSize: 14, bold: true, color: C.background1, fill: { color: C.text2 }, valign: "middle", ...o } });

(async () => {
  // ================= Portada =================
  pres.addSection({ title: "Inicio" });
  let s = pres.addSlide({ masterName: "PORTADA", sectionTitle: "Inicio" });
  s.addText("SIMAV_AXISIMETRICO", { placeholder: "title" });
  s.addText([
    { text: "Del SIMAV 1D en Fortran a un simulador axisimétrico (r, z) de Townsend pulsado", options: { breakLine: true } },
    { text: "Grupo de Física de Enjambres · Instituto de Ciencias Físicas, UNAM · diciembre de 2026", options: { fontSize: 16, color: "9FC3C0" } },
  ], { placeholder: "body" });
  s.addShape(pres.shapes.OVAL, { x: 10.2, y: 0.7, w: 2.3, h: 2.3, fill: { color: C.accent2, transparency: 55 }, line: { color: C.accent2, transparency: 55 }, objectName: "Motivo haz" });
  s.addShape(pres.shapes.OVAL, { x: 10.85, y: 1.35, w: 1.0, h: 1.0, fill: { color: C.accent3 }, line: { color: C.accent3 }, objectName: "Motivo núcleo" });
  s.addNotes("Presentación para el grupo que conoce el SIMAV 1D en Fortran. Objetivo: explicar qué cambia al pasar a geometría (r, z), qué está verificado, cómo instalarlo y qué falta.");

  // ================= Resumen =================
  s = content("En una diapositiva", "Inicio");
  const sum = [
    [fa.FaFlask, HEX.accent1, "Misma física", "Las 4 especies, α, η, δ, σ y la corriente de Sato de de Urquijo et al. (2007)."],
    [fa.FaLayerGroup, HEX.accent2, "Geometría real", "Haz finito, difusión transversal, colector con anillo de guarda, circuito RC y carga espacial 2D."],
    [fa.FaCheckCircle, HEX.accent4, "Verificado", `${DATA.tests_passed} pruebas automáticas y 9 comparaciones con referencias publicadas o independientes.`],
    [fa.FaExclamationTriangle, HEX.accent3, "Pendiente", "Tablas de gas con fuente citada, Fig. 8, instaladores al día y validación con datos del ICF."],
  ];
  for (let i = 0; i < 4; i++) {
    const x = MX + i * 3.08, y = 1.6, w = 2.86, h = 3.9;
    card(s, x, y, w, h, "Tarjeta " + sum[i][2]);
    await iconCircle(s, sum[i][0], x + 0.3, y + 0.35, 0.95, sum[i][1], HEX.lt1, sum[i][2]);
    s.addText(sum[i][2], { x: x + 0.3, y: y + 1.5, w: w - 0.6, h: 0.6, fontSize: 22, bold: true, color: C.text2, isTextBox: true, margin: 0, fontFace: THEME.headFontFace });
    s.addText(sum[i][3], { x: x + 0.3, y: y + 2.15, w: w - 0.6, h: 2.3, fontSize: 16, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
  }

  // ================= 1. Puente 1D -> 2D =================
  const S1 = "1. Puente 1D → 2D";
  section("Del SIMAV 1D al modelo (r, z)", "Qué se conserva del artículo de 2007 y qué añade la geometría", S1);

  s = content("Lo que no cambia respecto al SIMAV 1D", S1);
  const same = [
    [thead("Elemento"), thead("En SIMAV_AXISIMETRICO")],
    [tcell("Especies", { bold: true }), tcell("e⁻, iones negativos inestables (ν), estables (s) y positivos (p)")],
    [tcell("Coeficientes", { bold: true }), tcell("α ionización, η captura, δ desprendimiento, σ estabilización")],
    [tcell("Ecuaciones", { bold: true }), tcell("Continuidad en forma conservativa, como las Ecs. (2)–(4) y (8)")],
    [tcell("Corriente", { bold: true }), tcell("Teorema de Sato (Shockley–Ramo) a partir de los flujos")],
    [tcell("Pruebas", { bold: true }), tcell("Figs. 1–9 del artículo reproducidas como casos de referencia")],
  ];
  s.addTable(same, { x: MX, y: 1.55, w: 8.1, colW: [2.0, 6.1], rowH: 0.62, border: { type: "solid", pt: 0.75, color: "C9D6D6" }, fontFace: THEME.bodyFontFace });
  card(s, 9.1, 1.55, 3.63, 3.72, "Nota Ec. 1");
  await iconCircle(s, fa.FaExclamationTriangle, 9.4, 1.8, 0.7, HEX.accent3, HEX.lt1, "Aviso");
  s.addText([
    { text: "Ojo con la Ec. (1) impresa", options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
    { text: "Tiene un error de signo: difiere de la forma conservativa en +2(α−η)D ∂ρ/∂x. El código sigue las Ecs. (2)–(4) y (8), que son consistentes entre sí.", options: { fontSize: 15, color: C.text1 } },
  ], { x: 9.4, y: 2.65, w: 3.1, h: 2.5, valign: "top", isTextBox: true, margin: 0, paraSpaceAfter: 6 });
  s.addText("Con nr = 1 el código opera en modo 1D equivalente (peso de colector 1), útil para comparar contra el SIMAV en Fortran.", { x: MX, y: 5.6, w: 12.1, h: 0.7, fontSize: 16, italic: true, color: C.accent1, isTextBox: true, margin: 0 });

  s = content("Lo que añade la geometría cilíndrica", S1);
  const adds = [
    [fa.FaArrowsAltH, "Difusión transversal D_T", "La nube se ensancha en r; en campo distorsionado el tensor D se rota con E."],
    [fa.FaBullseye, "Haz láser finito (D)", "Fuente gaussiana de diámetro D en lugar de un plano infinito."],
    [md.MdAdjust, "Colector finito R_elec", "Solo se mide lo que pasa sobre el colector; se supone anillo de guarda."],
    [fa.FaUndoAlt, "Retrodifusión al cátodo", "Tres modelos excluyentes: ideal, Thomson–Loeb (P_esc) o Robin."],
    [md.MdElectricalServices, "Circuito RC", "τ = R (C_cámara + C_parásita); se reporta I_Sato e I_medida."],
    [fa.FaBolt, "Carga espacial 2D", "Poisson en (r, z) opcional; α, v y D pueden seguir a E/N local."],
  ];
  for (let i = 0; i < 6; i++) {
    const col = i % 3, row = Math.floor(i / 3);
    const x = MX + col * 4.08, y = 1.55 + row * 2.6, w = 3.86, h = 2.35;
    card(s, x, y, w, h, "Tarjeta " + adds[i][1]);
    await iconCircle(s, adds[i][0], x + 0.25, y + 0.3, 0.75, HEX.accent1, HEX.lt1, adds[i][1]);
    s.addText(adds[i][1], { x: x + 1.15, y: y + 0.3, w: w - 1.35, h: 0.75, fontSize: 18, bold: true, color: C.text2, valign: "middle", isTextBox: true, margin: 0 });
    s.addText(adds[i][2], { x: x + 0.25, y: y + 1.2, w: w - 0.5, h: 1.0, fontSize: 15, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
  }

  s = content("Láser transversal: por qué basta un modelo 2D", S1);
  s.addImage({ path: path.join(__dirname, "img/laser_AB.png"), x: MX, y: 1.4, w: 8.4, h: 8.4 * 789 / 2125, objectName: "Figura simetría láser", altText: "Haz transversal en 3D y su promedio azimutal" });
  const steps = [
    ["1", "El haz cruza la cámara en x y parece romper la simetría."],
    ["2", "Sin carga espacial, el campo es uniforme y cada electrón se mueve igual sin importar su ángulo θ."],
    ["3", "Basta repartir la carga de cada anillo r en θ: fuente exacta ∝ e^(−4r²/D²) I₀(4r²/D²)."],
    ["4", "La corriente de Sato integra todo θ, así que el resultado 2D es exacto mientras E siga uniforme."],
  ];
  for (let i = 0; i < 4; i++) {
    const y = 1.45 + i * 1.2;
    s.addShape(pres.shapes.OVAL, { x: 9.3, y, w: 0.5, h: 0.5, fill: { color: C.accent2 }, line: { color: C.accent2 }, objectName: "Paso " + steps[i][0] });
    s.addText(steps[i][0], { x: 9.3, y, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", isTextBox: true, margin: 0 });
    s.addText(steps[i][1], { x: 9.95, y: y - 0.05, w: 2.8, h: 1.1, fontSize: 14, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
  }
  s.addText("Límite: con Poisson activo y distorsión δ_E > 2 % el código levanta una advertencia de simetría; ahí haría falta un cálculo 3D.", { x: MX, y: 5.0, w: 8.4, h: 0.9, fontSize: 15, italic: true, color: C.accent3, isTextBox: true, margin: 0 });

  // ================= 2. Historia y verificación =================
  const S2 = "2. Desarrollo y verificación";
  section("Desarrollo y verificación", "Qué se corrigió, cómo se probó y qué sigue abierto", S2);

  s = content("Historia del 4 de diciembre de 2026", S2);
  const tl = [
    ["Línea base", "f314eb0", "Código original; 19 pruebas pasaban", HEX.accent6],
    ["Auditoría", "independiente", "1 crítico, 9 mayores, 14 menores, 5 mejoras", HEX.accent3],
    ["Fase A", "v1.1-audit-fixes", "A1–A9: correcciones con prueba previa", HEX.accent1],
    ["Fase B", "v1.2-rename", "Nombre SIMAV_AXISIMETRICO; simav3d.py queda como alias", HEX.accent1],
    ["Fase C", "v1.2-es-docs", "Manual, guía e informes en español", HEX.accent1],
    ["Reauditoría", "este informe", "Verificación sobre HEAD c86b11c", HEX.accent2],
  ];
  s.addShape(pres.shapes.LINE, { x: MX + 0.3, y: 3.0, w: 11.5, h: 0, line: { color: "9FB5B5", width: 2 }, objectName: "Eje de tiempo" });
  for (let i = 0; i < tl.length; i++) {
    const x = MX + i * 2.03;
    s.addShape(pres.shapes.OVAL, { x: x + 0.55, y: 2.75, w: 0.5, h: 0.5, fill: { color: tl[i][3] }, line: { color: "FFFFFF", width: 2 }, objectName: "Hito " + tl[i][0] });
    s.addText(tl[i][0], { x, y: 1.75, w: 1.9, h: 0.5, fontSize: 18, bold: true, color: C.text2, isTextBox: true, margin: 0 });
    s.addText(tl[i][1], { x, y: 2.2, w: 1.9, h: 0.4, fontSize: 13, color: "4E6A6E", isTextBox: true, margin: 0, fontFace: "Courier New" });
    s.addText(tl[i][2], { x, y: 3.5, w: 1.9, h: 1.5, fontSize: 14, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
  }
  const crit = [
    ["C1", "TF-XLA explotaba a 10²⁷⁶ A en la fase iónica con difusión electrónica"],
    ["M1", "Robin + Thomson–Loeb contaban dos veces la retrodifusión (0.644 → 0.397 N₀)"],
    ["M2", "TF y Numba eran modelos distintos con carga espacial (30 % RMS)"],
  ];
  for (let i = 0; i < 3; i++) {
    const x = MX + i * 4.08;
    card(s, x, 5.2, 3.86, 1.55, "Hallazgo " + crit[i][0]);
    s.addText(crit[i][0], { x: x + 0.2, y: 5.3, w: 0.8, h: 0.5, fontSize: 20, bold: true, color: C.accent6, isTextBox: true, margin: 0 });
    s.addText(crit[i][1], { x: x + 0.2, y: 5.8, w: 3.5, h: 0.9, fontSize: 13, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
  }

  s = content("Cómo se verifica: 9 casos contra referencias externas", S2);
  const vr = DATA.verification_rows;
  const vtab = [[thead("Caso"), thead("Referencia"), thead("Error RMS")]].concat(vr.map(r => [tcell(r[0]), tcell(r[1]), tcell(r[2], { align: "right" })]));
  s.addTable(vtab, { x: MX, y: 1.45, w: 7.9, colW: [2.6, 3.4, 1.9], rowH: 0.46, border: { type: "solid", pt: 0.75, color: "C9D6D6" }, fontSize: 13 });
  const stats = [[DATA.tests_passed, "pruebas automáticas aprobadas"], ["9 / 9", "casos de referencia dentro de tolerancia"], ["≈ 2", "orden de convergencia de Poisson (MMS)"]];
  for (let i = 0; i < 3; i++) {
    const y = 1.45 + i * 1.75;
    card(s, 8.85, y, 3.88, 1.55, "Indicador " + i);
    s.addText(stats[i][0], { x: 9.05, y: y + 0.1, w: 3.5, h: 0.85, fontSize: 40, bold: true, color: C.accent1, isTextBox: true, margin: 0, fontFace: THEME.headFontFace });
    s.addText(stats[i][1], { x: 9.05, y: y + 0.95, w: 3.5, h: 0.5, fontSize: 14, color: C.text1, isTextBox: true, margin: 0 });
  }
  s.addNotes("Las tolerancias se endurecieron respecto a la versión original: ninguna prueba se debilitó ni se eliminó. Los errores vienen de verification_results/verification_report.json (HEAD c86b11c).");

  s = content("Ejemplo: Figs. 8 y 9(b) contra un oráculo 1D independiente", S2);
  s.addImage({ path: path.join(__dirname, "img/verify_figs8_9b_oracle.png"), x: MX, y: 1.45, w: 12.1, h: 12.1 * 630 / 1650, objectName: "Figs 8 y 9b", altText: "Corriente total de las Figs. 8 y 9(b) frente al oráculo 1D" });
  s.addText("El oráculo 1D no comparte código con el simulador. Coinciden en 1.2 %. La forma publicada de la Fig. 8 aún no se reproduce: falta revisar el archivo de entrada Fortran original (δ, σ, v_n, número de celdas).", { x: MX, y: 6.25, w: 12.1, h: 0.7, fontSize: 15, color: C.text1, isTextBox: true, margin: 0 });

  s = content("Lo que todavía no está resuelto", S2);
  const pend = DATA.pending_items;
  for (let i = 0; i < pend.length; i++) {
    const col = i % 2, row = Math.floor(i / 2);
    const x = MX + col * 6.15, y = 1.45 + row * 1.8, w = 5.95, h = 1.6;
    card(s, x, y, w, h, "Pendiente " + i);
    await iconCircle(s, pend[i][2] === "r" ? fa.FaExclamationTriangle : fa.FaRoute, x + 0.25, y + 0.35, 0.8, pend[i][2] === "r" ? HEX.accent6 : HEX.accent3, HEX.lt1, pend[i][0]);
    s.addText(pend[i][0], { x: x + 1.25, y: y + 0.15, w: w - 1.45, h: 0.5, fontSize: 17, bold: true, color: C.text2, isTextBox: true, margin: 0 });
    s.addText(pend[i][1], { x: x + 1.25, y: y + 0.62, w: w - 1.45, h: 0.85, fontSize: 14, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
  }

  // ================= 3. Arquitectura =================
  const S3 = "3. Arquitectura";
  section("Cómo está construido", "Flujo de cálculo y por qué volúmenes finitos", S3);

  s = content("Diagrama de bloques", S3);
  const blocks = [
    ["Entrada", "GUI Streamlit · CLI · JSON"],
    ["Geometría y malla", "r: núcleo fino + estiramiento suave; z: refinada en z₀"],
    ["Fuente láser", "axial · transversal · híbrida"],
  ];
  const bw = 2.75, bh = 1.45, by = 1.5;
  for (let i = 0; i < 3; i++) {
    const x = MX + i * 3.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: by, w: bw, h: bh, rectRadius: 0.08, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: "Bloque " + blocks[i][0] });
    s.addText([{ text: blocks[i][0], options: { bold: true, fontSize: 17, breakLine: true } }, { text: blocks[i][1], options: { fontSize: 13 } }], { x: x + 0.15, y: by + 0.1, w: bw - 0.3, h: bh - 0.2, color: C.background1, valign: "middle", isTextBox: true, margin: 0 });
    s.addShape(pres.shapes.RIGHT_ARROW, { x: x + bw + 0.05, y: by + 0.5, w: 0.3, h: 0.45, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "Flecha " + i });
  }
  // loop box
  const lx = MX + 9.3, lw = W - MX - lx;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: lx, y: by - 0.1, w: lw, h: 4.1, rectRadius: 0.08, fill: { color: C.background2 }, line: { color: C.accent1, width: 2 }, objectName: "Bucle temporal" });
  s.addText("Bucle SSPRK2/3 con Δt adaptativo", { x: lx + 0.15, y: by, w: lw - 0.3, h: 0.6, fontSize: 16, bold: true, color: C.text2, isTextBox: true, margin: 0 });
  const inner = ["Flujos SG–MUSCL (deriva + difusión)", "Reacciones α, η, δ, σ", "Poisson 2D (opcional)", "Fase iónica acelerada / multitasa"];
  for (let i = 0; i < 4; i++) {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: lx + 0.15, y: by + 0.7 + i * 0.85, w: lw - 0.3, h: 0.7, rectRadius: 0.06, fill: { color: C.background1 }, line: { color: "B7CBCB" }, objectName: "Paso bucle " + i });
    s.addText(inner[i], { x: lx + 0.25, y: by + 0.7 + i * 0.85, w: lw - 0.5, h: 0.7, fontSize: 14, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
  }
  // bottom row: outputs (right to left)
  const outs = [["Corriente de Sato + filtro RC", "I_Sato(t), I_medida(t), V(t)"], ["Salidas", "Formas de onda · mapas 2D · manifiesto reproducible (versiones, git, configuración)"]];
  s.addShape(pres.shapes.DOWN_ARROW, { x: lx + lw / 2 - 0.2, y: by + 4.05, w: 0.4, h: 0.35, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "Flecha abajo" });
  const oy = by + 4.45;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: lx, y: oy, w: lw, h: 0.9, rectRadius: 0.08, fill: { color: C.accent2 }, line: { color: C.accent2 }, objectName: "Bloque Sato" });
  s.addText([{ text: outs[0][0], options: { bold: true, fontSize: 15, breakLine: true } }, { text: outs[0][1], options: { fontSize: 13 } }], { x: lx + 0.15, y: oy, w: lw - 0.3, h: 0.9, color: C.background1, valign: "middle", isTextBox: true, margin: 0 });
  s.addShape(pres.shapes.LEFT_ARROW, { x: lx - 0.45, y: oy + 0.22, w: 0.4, h: 0.45, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "Flecha izquierda" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX + 3.1, y: oy, w: lx - 0.5 - (MX + 3.1), h: 0.9, rectRadius: 0.08, fill: { color: C.accent4 }, line: { color: C.accent4 }, objectName: "Bloque salidas" });
  s.addText([{ text: outs[1][0], options: { bold: true, fontSize: 15, breakLine: true } }, { text: outs[1][1], options: { fontSize: 13 } }], { x: MX + 3.25, y: oy, w: lx - 0.8 - (MX + 3.1), h: 0.9, color: C.background1, valign: "middle", isTextBox: true, margin: 0 });
  s.addText("Mismo modelo en dos motores: Numba (CPU) y TensorFlow-XLA (CPU o GPU NVIDIA). Diferencia medida entre 10⁻¹⁵ y 3 × 10⁻⁵, salvo el modo tabla con Poisson cada k > 1 pasos (R3).", { x: MX, y: 3.45, w: 8.6, h: 0.9, fontSize: 15, italic: true, color: C.accent1, isTextBox: true, margin: 0 });

  s = content("Diferencias finitas 1D frente a volúmenes finitos 2D", S3);
  const cmp = [
    [thead(""), thead("DF clásicas"), thead("VF conservativos")],
    [tcell("Incógnita", { bold: true }), tcell("valor en el nodo"), tcell("promedio de celda")],
    [tcell("Carga", { bold: true }), tcell("se conserva aprox."), tcell("exacta: lo que sale de una celda entra a la vecina")],
    [tcell("Frente de deriva", { bold: true }), tcell("upwind: difusión numérica ≈ vΔz/2"), tcell("MUSCL de 2.º orden con limitador")],
    [tcell("Aritmética", { bold: true }), tcell("—"), tcell("float64 en flujos, Poisson y corrientes")],
  ];
  s.addTable(cmp, { x: MX, y: 1.5, w: 6.0, colW: [1.6, 2.0, 2.4], rowH: 0.75, border: { type: "solid", pt: 0.75, color: "C9D6D6" } });
  s.addImage({ path: path.join(__dirname, "img/fd_vs_fv_fig4_cutoff.png"), x: 6.95, y: 1.45, w: 5.8, h: 5.8 * 1654 / 2721, objectName: "Comparación DF vs VF", altText: "Corte de la corriente iónica: exacta, upwind y MUSCL" });
  s.addText("Corte de la corriente iónica de la Fig. 4 (t = d/v_p = 20 µs), mismas 200 celdas: el upwind ensancha el corte; MUSCL lo conserva. Ilustración 1D; no reproduce el esquema exacto del SIMAV en Fortran.", { x: 6.95, y: 5.1, w: 5.8, h: 1.2, fontSize: 13, color: "4E6A6E", isTextBox: true, margin: 0 });

  // ================= 4. Instalación =================
  const S4 = "4. Instalación";
  section("¿Dónde y cómo instalarlo?", "Mapa de decisión según el equipo", S4);

  s = content("Mapa de decisión de instalación", S4);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 4.9, y: 1.4, w: 3.5, h: 0.7, rectRadius: 0.1, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: "Pregunta" });
  s.addText("¿Qué equipo va a usar?", { x: 4.9, y: 1.4, w: 3.5, h: 0.7, fontSize: 18, bold: true, color: C.background1, align: "center", valign: "middle", isTextBox: true, margin: 0 });
  const paths = [
    [fa.FaLaptop, "Laptop o PC Windows", ["Instalador CPU .exe (~12 MB)", "Entorno .venv fuera de OneDrive (%LOCALAPPDATA%)", "GUI en localhost:8501"], HEX.accent1],
    [fa.FaMicrochip, "Windows + GPU NVIDIA", ["Instalador GPU + Docker Desktop (WSL2) o WSL2 Ubuntu", "TensorFlow ≥ 2.11 ya no usa la GPU en Windows nativo"], HEX.accent2],
    [fa.FaServer, "Linux / HPC", ["venv o Conda con requirements-*.lock", "Docker GPU para mallas grandes", "GUI remota: ssh -L 8501:localhost:8501"], HEX.accent4],
    [md.MdOutlineWifiOff, "macOS o PC sin internet", ["macOS: venv + edición CPU (Numba)", "Sin red: carpeta wheelhouse/ y pip --no-index"], HEX.accent3],
  ];
  for (let i = 0; i < 4; i++) {
    const x = MX + i * 3.08, y = 2.75, w = 2.86, h = 3.6;
    const cx = x + w / 2, dx = cx - 6.65;
    s.addShape(pres.shapes.LINE, { x: Math.min(6.65, cx), y: 2.1, w: Math.max(Math.abs(dx), 0.01), h: 0.65, flipH: dx < 0, line: { color: "9FB5B5", width: 1.5 }, objectName: "Conector " + i });
    card(s, x, y, w, h, "Ruta " + paths[i][1]);
    await iconCircle(s, paths[i][0], x + 0.2, y + 0.2, 0.75, paths[i][3], HEX.lt1, paths[i][1]);
    s.addText(paths[i][1], { x: x + 1.05, y: y + 0.2, w: w - 1.2, h: 0.75, fontSize: 16, bold: true, color: C.text2, valign: "middle", isTextBox: true, margin: 0 });
    s.addText(paths[i][2].map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < paths[i][2].length - 1 } })), { x: x + 0.15, y: y + 1.1, w: w - 0.3, h: h - 1.2, fontSize: 14, color: C.text1, valign: "top", isTextBox: true, margin: 0, paraSpaceAfter: 6 });
  }
  s.addText(DATA.installer_warning, { x: MX, y: 6.45, w: 12.1, h: 0.5, fontSize: 14, bold: true, color: C.accent6, isTextBox: true, margin: 0 });

  // ================= 5. Desempeño =================
  const S5 = "5. Desempeño";
  section("Qué esperar en tiempo y memoria", "Semáforo de mallas y cuándo activar cada física", S5);

  s = content("Semáforo de mallas (laptop de 16 núcleos)", S5);
  const lights = [
    ["Verde", "≤ 512 × 1024", "≤ 0.52 M celdas", "RAM ≈ 0.1–0.2 GB", HEX.accent4],
    ["Ámbar", "≤ 1024 × 2048", "≤ 2.1 M celdas", "RAM ≈ 0.4–0.6 GB", HEX.accent5],
    ["Rojo", "> 1024 × 2048", "pide confirmación", "conviene GPU", HEX.accent6],
  ];
  for (let i = 0; i < 3; i++) {
    const y = 1.5 + i * 1.6;
    s.addShape(pres.shapes.OVAL, { x: MX, y: y + 0.1, w: 1.1, h: 1.1, fill: { color: lights[i][4] }, line: { color: lights[i][4] }, objectName: "Luz " + lights[i][0] });
    s.addText(lights[i][0], { x: MX + 1.3, y, w: 1.5, h: 0.5, fontSize: 20, bold: true, color: C.text2, isTextBox: true, margin: 0 });
    s.addText(lights[i][1], { x: MX + 1.3, y: y + 0.5, w: 2.6, h: 0.45, fontSize: 18, color: C.text1, isTextBox: true, margin: 0 });
    s.addText(lights[i][2] + " · " + lights[i][3], { x: MX + 1.3, y: y + 0.92, w: 3.6, h: 0.4, fontSize: 14, color: "4E6A6E", isTextBox: true, margin: 0 });
  }
  s.addChart(pres.charts.BAR, DATA.timing_chart, {
    x: 5.6, y: 1.4, w: 7.1, h: 4.6, barDir: "bar", barGrouping: "clustered",
    showTitle: true, title: DATA.timing_title, titleFontSize: 14, titleFontFace: "+mn-lt", titleColor: HEX.dk2,
    chartColors: [HEX.accent1, HEX.accent2], showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt",
    catAxisLabelFontSize: 12, valAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelColor: "4E6A6E", valAxisLabelColor: "4E6A6E", valGridLine: { color: "DDE6E6", size: 0.75 }, catGridLine: { style: "none" },
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11, dataLabelFontFace: "+mn-lt", dataLabelColor: HEX.dk1, dataLabelFormatCode: "0.0",
    valAxisTitle: "segundos", showValAxisTitle: true, valAxisTitleFontSize: 12, valAxisTitleFontFace: "+mn-lt", valAxisTitleColor: "4E6A6E",
    valAxisLogScaleBase: 10,
  });
  s.addText(DATA.timing_note, { x: MX, y: 6.25, w: 12.1, h: 0.65, fontSize: 13, color: "4E6A6E", isTextBox: true, margin: 0 });

  s = content("¿Qué nivel de modelo necesito?", S5);
  const lvls = [
    ["nr = 1 (1D equivalente)", "Comparar contra el SIMAV Fortran; ajustes rápidos de α, η, v_e cuando el haz y el colector no importan.", HEX.accent1],
    ["2D sin carga espacial", "Haz finito, D_T, colector finito o láser transversal. Es el modo por defecto y el más verificado.", HEX.accent2],
    ["2D con Poisson", "Cuando la distorsión estimada ΔE/E₀ supera 2 %. El guardarraíl estima ≈ 2× más costo por paso; TF y Numba coinciden a 10⁻¹⁵.", HEX.accent3],
    ["Barrido por lotes (GPU)", "Ajuste inverso: muchas configuraciones con la misma malla, sin carga espacial ni Robin.", HEX.accent4],
  ];
  for (let i = 0; i < 4; i++) {
    const y = 1.5 + i * 1.2;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y, w: 3.4, h: 1.0, rectRadius: 0.08, fill: { color: lvls[i][2] }, line: { color: lvls[i][2] }, objectName: "Nivel " + i });
    s.addText(lvls[i][0], { x: MX + 0.15, y, w: 3.1, h: 1.0, fontSize: 16, bold: true, color: C.background1, valign: "middle", isTextBox: true, margin: 0 });
    s.addText(lvls[i][1], { x: MX + 3.6, y, w: 4.6, h: 1.0, fontSize: 14, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
  }
  card(s, 9.0, 1.5, 3.73, 4.6, "Regla del 2 %");
  s.addText([
    { text: "Regla del 2 %", options: { bold: true, fontSize: 20, color: C.text2, breakLine: true } },
    { text: "ΔE/E₀ ≈ e N / (ε₀ π (D/2)² E₀)", options: { fontSize: 16, color: C.accent2, breakLine: true, fontFace: "Cambria" } },
    { text: DATA.rule2_example, options: { fontSize: 14, color: C.text1, breakLine: true } },
    { text: DATA.rule2_caveat, options: { fontSize: 13, italic: true, color: C.accent6 } },
  ], { x: 9.2, y: 1.65, w: 3.35, h: 4.35, valign: "top", isTextBox: true, margin: 0, paraSpaceAfter: 10 });

  // ================= 6. Hoja de ruta =================
  const S6 = "6. Hoja de ruta";
  section("Hoja de ruta", "Del simulador verificado al ajuste de datos del ICF", S6);

  s = content("Próximos pasos", S6);
  const rm = DATA.roadmap;
  s.addShape(pres.shapes.LINE, { x: MX + 0.4, y: 1.95, w: 11.3, h: 0, line: { color: "9FB5B5", width: 2 }, objectName: "Eje hoja de ruta" });
  for (let i = 0; i < rm.length; i++) {
    const w = 12.1 / rm.length, x = MX + i * w;
    s.addShape(pres.shapes.OVAL, { x: x + 0.15, y: 1.6, w: 0.7, h: 0.7, fill: { color: C.accent1 }, line: { color: "FFFFFF", width: 2 }, objectName: "Etapa " + (i + 1) });
    s.addText(String(i + 1), { x: x + 0.15, y: 1.6, w: 0.7, h: 0.7, fontSize: 20, bold: true, color: C.background1, align: "center", valign: "middle", isTextBox: true, margin: 0 });
    card(s, x, 2.6, w - 0.2, 2.7, "Paso " + rm[i][0]);
    s.addText(rm[i][0], { x: x + 0.15, y: 2.75, w: w - 0.5, h: 0.9, fontSize: 17, bold: true, color: C.text2, valign: "top", isTextBox: true, margin: 0 });
    s.addText(rm[i][1], { x: x + 0.15, y: 3.7, w: w - 0.5, h: 1.5, fontSize: 14, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
  }

  card(s, MX, 5.6, 12.1, 0.95, "Requisito previo", C.background2);
  await iconCircle(s, fa.FaCogs, MX + 0.2, 5.72, 0.7, HEX.accent2, HEX.lt1, "Fase D");
  s.addText("Antes de estos pasos: Fase D en Antigravity con las recomendaciones R1–R8 de la reauditoría (instaladores, aviso de carga espacial, modo tabla, convenciones de ajuste).", { x: MX + 1.1, y: 5.6, w: 10.8, h: 0.95, fontSize: 15, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });

  s = content("Dictamen por caso de uso", S6);
  const vrows = [[thead("Caso de uso"), thead("Antes (auditoría)"), thead("Ahora (reauditoría)")]];
  const colorOf = { verde: HEX.accent4, ambar: HEX.accent5, rojo: HEX.accent6 };
  for (const r of DATA.verdicts) {
    vrows.push([tcell(r[0]), tcell("● " + r[1], { color: colorOf[r[2]] }), tcell("● " + r[3], { color: colorOf[r[4]], bold: true })]);
  }
  s.addTable(vrows, { x: MX, y: 1.45, w: 12.1, colW: [4.7, 2.7, 4.7], rowH: 0.56, border: { type: "solid", pt: 0.75, color: "C9D6D6" } });
  s.addText(DATA.verdict_note, { x: MX, y: 6.25, w: 12.1, h: 0.7, fontSize: 14, color: C.text1, isTextBox: true, margin: 0 });

  // ================= Cierre =================
  pres.addSection({ title: "Cierre" });
  s = pres.addSlide({ masterName: "PORTADA", sectionTitle: "Cierre" });
  s.addText("Acciones inmediatas", { placeholder: "title" });
  s.addText(DATA.closing.map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < DATA.closing.length - 1 } })), { x: MX, y: 3.8, w: 11.5, h: 3.0, fontSize: 20, color: C.background2, valign: "top", isTextBox: true, margin: 0, paraSpaceAfter: 8 });

  const out = path.join(__dirname, "Presentacion_SIMAV_AXISIMETRICO_ICF_UNAM.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("written", out);
})();
