"""PDF report for one scan (ReportLab)."""
import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .guidance import GUIDE, NOT_A_DIAGNOSIS
from .models import CLASSES

NAVY = colors.HexColor("#1D5C47")      # brand forest green
SLATE = colors.HexColor("#123D2F")
STAGE = [colors.HexColor(c) for c in ("#3A74A8", "#C98F14", "#B53A6B", "#5A1E55")]


def scan_report_pdf(scan, image_bytes, overlay_bytes, model_version, app_name, slices=None):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm,
                            title=f"MRI report {scan.patient.patient_code} scan {scan.id}")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=NAVY, fontSize=18, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=NAVY, fontSize=12, spaceBefore=8, spaceAfter=4)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("s", parent=body, fontSize=8, textColor=colors.HexColor("#555555"))
    bullet = ParagraphStyle("bl", parent=body, leftIndent=12, bulletIndent=3)

    def grid(rows, widths, header=True):
        t = Table(rows, colWidths=widths)
        style = [("FONTSIZE", (0, 0), (-1, -1), 9), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BFBFBF")),
                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 5)]
        if header:
            style += [("BACKGROUND", (0, 0), (-1, 0), SLATE), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
        t.setStyle(TableStyle(style))
        return t

    p = scan.patient
    story = [Paragraph(app_name, h1),
             Paragraph("MRI brain scan analysis report (clinical decision support)", small),
             Spacer(1, 6),
             Paragraph("Patient", h2),
             grid([["Patient ID", p.patient_code, "Name", p.full_name],
                   ["Age", str(p.age or "-"), "Sex", p.sex or "-"],
                   ["Scan date (UTC)", scan.created_at.strftime("%d %b %Y, %H:%M"), "Scan ID", str(scan.id)]],
                  [32 * mm, 50 * mm, 25 * mm, 67 * mm], header=False),
             Paragraph("Result", h2)]

    status = {"pending": "Awaiting review", "confirmed": "Confirmed by reviewer",
              "corrected": f"Corrected by reviewer (model said {CLASSES[scan.pred_index]})"}[scan.review_status]
    story.append(grid([["Predicted stage", scan.stage],
                       ["Model confidence", f"{scan.confidence:.1%}"],
                       ["Probability of any dementia", f"{scan.dementia_probability:.1%}"],
                       ["Slices analysed", f"{scan.n_slices}, {scan.mode}"],
                       ["Review status", status]], [55 * mm, 119 * mm], header=False))
    if scan.needs_review:
        story.append(Spacer(1, 4))
        story.append(Paragraph("<b>Low-confidence result: specialist review recommended.</b>", body))

    story.append(Paragraph("Probability for each stage", h2))
    t = grid([["Stage", "CDR", "Probability"]] + [[c, cdr, f"{v:.1%}"] for c, cdr, v in zip(CLASSES, ["0", "0.5", "1", "2"], scan.probs)],
             [90 * mm, 25 * mm, 40 * mm])
    t.setStyle(TableStyle([("LINEBEFORE", (0, i + 1), (0, i + 1), 4, STAGE[i]) for i in range(4)] +
                          [("FONTNAME", (0, scan.pred_index + 1), (-1, scan.pred_index + 1), "Helvetica-Bold")]))
    story.append(t)

    story.append(Paragraph("Scan and Grad-CAM explanation", h2))
    imgs = []
    for data in (image_bytes, overlay_bytes):
        if data:
            img = Image(io.BytesIO(data))
            ratio = img.imageHeight / float(img.imageWidth)
            img.drawWidth, img.drawHeight = 82 * mm, 82 * mm * ratio
            imgs.append(img)
    if imgs:
        story.append(Table([imgs], colWidths=[87 * mm] * len(imgs)))
        story.append(Paragraph("Left: analysed slice. Right: Grad-CAM heat map (red = regions that most "
                               "influenced the prediction).", small))

    if slices and len(slices) > 1:
        story.append(Paragraph("Slice by slice", h2))
        rows = [["Slice", "Points to", "Confidence"]] + [
            [str(sl["number"]) if sl.get("number") is not None else str(i + 1), CLASSES[sl["pred"]], f"{sl['probs'][sl['pred']]:.1%}"]
            for i, sl in enumerate(slices)]
        t = grid(rows, [30 * mm, 70 * mm, 40 * mm])
        t.setStyle(TableStyle([("LINEBEFORE", (1, i + 1), (1, i + 1), 4, STAGE[sl["pred"]]) for i, sl in enumerate(slices)]))
        story.append(t)
        story.append(Paragraph(f"The result above is the average over all {scan.n_slices} slices.", small))

    g = GUIDE[scan.final_index]
    story.append(Paragraph("What this result means", h2))
    story.append(Paragraph(f"<b>{CLASSES[scan.final_index]}: {g['title']}.</b> {g['meaning']}", body))
    story.append(Spacer(1, 3))
    story.append(Paragraph("<b>Suggested next steps</b>", body))
    for step in g["steps"]:
        story.append(Paragraph(step, bullet, bulletText="\u2022"))
    story.append(Spacer(1, 3))
    story.append(Paragraph(NOT_A_DIAGNOSIS, small))

    if scan.admin_note:
        story.append(Paragraph("Reviewer notes", h2))
        story.append(Paragraph(scan.admin_note.replace("\n", "<br/>"), body))

    story += [Spacer(1, 10),
              Paragraph(f"Model: {model_version}. Generated {datetime.now().strftime('%d %b %Y %H:%M')}.", small),
              Paragraph("Disclaimer: this report is produced by an academic decision-support system and is not a "
                        "medical diagnosis. Results must be interpreted by a qualified clinician together with "
                        "clinical assessment.", small)]
    doc.build(story)
    return buf.getvalue()
