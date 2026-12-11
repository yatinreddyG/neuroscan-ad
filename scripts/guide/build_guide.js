// Builds Project_Study_Guide.docx: everything about the project, for the team to study before reviews.
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, LevelFormat, Footer, Header, PageNumber,
  PageBreak,
} = require("docx");
const L = require("./lib");
const { FONT, PURPLE, SLATE, p, h2, bullets, box, table } = L;

const body = [...require("./part1")(), ...require("./part2")(), ...require("./part3")(), ...require("./part4")()];

const title = [
  new Paragraph({ spacing: { before: 2400, after: 200 }, children: [new TextRun({ text: "NeuroScan AD", font: FONT, size: 64, bold: true, color: PURPLE })] }),
  new Paragraph({ spacing: { after: 160 }, children: [new TextRun({ text: "Complete Project Study Guide", font: FONT, size: 40, bold: true, color: SLATE })] }),
  new Paragraph({ spacing: { after: 600 }, children: [new TextRun({ text: "Alzheimer's Disease Detection and Classification from MRI Brain Scans Using CNN", font: FONT, size: 26, color: "5A6B76" })] }),
  ...["Major Project, Department of Computer Science and Engineering", "CVR College of Engineering, IV Year, Section H, 2026–27", "",
      "Gujjula Yatin Reddy (23B81A05HE)", "Mogali Sri Charan (23B81A05GY)", "Almareddy Sriram Reddy (23B81A05GZ)", "", "Guide: Ms. Thatikonda Radhika", "", "Version of 10 December 2026"]
    .map((t) => new Paragraph({ spacing: { after: 80 }, children: [new TextRun({ text: t, font: FONT, size: 24 })] })),
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("How to use this guide")] }),
  p("This guide explains every part of the project in plain language: the medical background, the data, how the images were prepared, the models, how they were trained and tested, the results, the problems we hit, and the web application with its database and technologies. Section 15 lists the questions reviewers are most likely to ask, with answers."),
  ...bullets([
    "**Green boxes titled \"Say it like this\"** give a short answer you can say out loud in a review.",
    "**Yellow boxes** are warnings: things to be careful about when presenting.",
    "Numbers come from the Project Log. Folds 3 and 4 were still training when this version was written; the final pooled results will be on the app's Model page and in the Project Log.",
    "Study order for a review tomorrow: sections 1, 3, 6, 9, 11 and 15. For the full picture, read everything once.",
  ]),
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Contents")] }),
  ...["1. The project in one page", "2. Medical background you must know", "3. Why the first version was rejected, and what we changed",
      "4. The datasets", "5. Preparing each image (preprocessing)", "6. Splitting the data and measuring results", "7. The models",
      "8. How the final model was trained", "9. Experiments and results", "10. Where the training ran: Colab, Kaggle and the laptop",
      "11. Problems we hit and how we solved them", "12. The web application (NeuroScan AD)", "13. The design",
      "14. Limitations and future work", "15. Questions reviewers may ask, with answers", "16. Glossary", "17. Timeline of the project", "18. References"]
    .map((t) => new Paragraph({ spacing: { after: 90 }, children: [new TextRun({ text: t, font: FONT, size: 24 })] })),
  new Paragraph({ spacing: { before: 200 }, children: [new TextRun({ text: "Tip: in Word, View > Navigation Pane shows every heading, so you can jump to any section.", font: FONT, size: 18, italics: true, color: "5A6B76" })] }),
];

const numberingConfig = [
  { reference: "bullets", levels: [
    { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 640, hanging: 320 } } } },
    { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1180, hanging: 320 } } } }] },
  ...L.numbered.refs.map((ref) => ({ reference: ref, levels: [
    { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 640, hanging: 360 } } } }] })),
];

const doc = new Document({
  creator: "NeuroScan AD team", title: "NeuroScan AD - Complete Project Study Guide",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 34, bold: true, color: PURPLE }, paragraph: { spacing: { before: 120, after: 220 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 27, bold: true, color: SLATE }, paragraph: { spacing: { before: 300, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, color: SLATE }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: numberingConfig },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, bottom: 1300, left: 1440, right: 1440 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: "NeuroScan AD | Project Study Guide", font: FONT, size: 16, color: "8A98A3" })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
      new TextRun({ text: "Page ", font: FONT, size: 16, color: "8A98A3" }), new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: "8A98A3" })] })] }) },
    children: [...title, ...body],
  }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(process.argv[2] || "Project_Study_Guide.docx", buf); console.log("written"); });
