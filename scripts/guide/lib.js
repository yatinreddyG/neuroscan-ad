// Shared helpers for the study guide (docx-js).
const {
  Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType, HeadingLevel,
  BorderStyle, AlignmentType, PageBreak,
} = require("docx");

const FONT = "Arial";
const CONTENT_W = 9026;                     // A4 width minus 2 x 1440 margins
const PURPLE = "1D5C47", SLATE = "123D2F", SOFT = "E2F0E8", GREY = "F2F4F6";   // brand colours (now forest green; name kept)

// inline markup: **bold**, `code`
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, size: 22, ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, size: 22, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), font: "Consolas", size: 20, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, size: 22, ...base }));
  return out;
}

const p = (t, o = {}) => new Paragraph({ spacing: { after: 120, line: 300 }, ...o, children: runs(t, o.run || {}) });
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun(t)] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const h3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });
const bullet = (t, level = 0) => new Paragraph({ numbering: { reference: "bullets", level }, spacing: { after: 70, line: 290 }, children: runs(t) });
const bullets = (arr) => arr.map((t) => Array.isArray(t) ? t.map((x) => bullet(x, 1)) : bullet(t)).flat();
let numRef = 0;
function numbered(arr) {   // each list restarts at 1
  const ref = "num" + (numRef++);
  numbered.refs.push(ref);
  return arr.map((t) => new Paragraph({ numbering: { reference: ref, level: 0 }, spacing: { after: 70, line: 290 }, children: runs(t) }));
}
numbered.refs = [];

const border = { style: BorderStyle.SINGLE, size: 4, color: "C9D0D6" };
const borders = { top: border, bottom: border, left: border, right: border };

function table(headers, rows, widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  const w = widths.map((x) => Math.floor((x * CONTENT_W) / total));
  w[w.length - 1] += CONTENT_W - w.reduce((a, b) => a + b, 0);
  const cell = (text, i, head) => new TableCell({
    borders, width: { size: w[i], type: WidthType.DXA },
    shading: head ? { fill: SLATE, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 70, bottom: 70, left: 110, right: 110 },
    children: String(text).split("\n").map((line) => new Paragraph({ spacing: { after: 30 }, children: runs(line, head ? { bold: true, color: "FFFFFF", size: 20 } : { size: 20 }) })),
  });
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: w,
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, i, true)) }),
           ...rows.map((r) => new TableRow({ children: r.map((c, i) => cell(c, i, false)) }))],
  });
}

// shaded box: "Say it like this" answers, key facts, warnings
function box(title, lines, fill = SOFT) {
  const children = [];
  if (title) children.push(new Paragraph({ spacing: { after: 80 }, children: [new TextRun({ text: title, bold: true, font: FONT, size: 22, color: PURPLE })] }));
  lines.forEach((l) => children.push(new Paragraph({ spacing: { after: 70, line: 290 }, children: runs(l) })));
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: [CONTENT_W],
    rows: [new TableRow({ children: [new TableCell({
      borders: { top: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" }, bottom: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
                 right: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" }, left: { style: BorderStyle.SINGLE, size: 24, color: PURPLE } },
      width: { size: CONTENT_W, type: WidthType.DXA }, shading: { fill, type: ShadingType.CLEAR, color: "auto" },
      margins: { top: 120, bottom: 120, left: 200, right: 200 }, children })] })],
  });
}
const say = (lines) => box("Say it like this", lines);
const spacer = () => new Paragraph({ spacing: { after: 60 }, children: [] });

// Q&A pair
const qa = (q, a) => [
  new Paragraph({ spacing: { before: 160, after: 60 }, keepNext: true, children: runs("Q: " + q, { bold: true, color: PURPLE }) }),
  ...(Array.isArray(a) ? a : [a]).map((x) => p(x)),
];

module.exports = { FONT, CONTENT_W, PURPLE, SLATE, SOFT, GREY, runs, p, h1, h2, h3, bullet, bullets, numbered, table, box, say, spacer, qa };
