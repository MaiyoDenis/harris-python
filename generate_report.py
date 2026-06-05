from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Table, TableStyle
from reportlab.lib import colors
import os

OUTPUT_DIR = "outputs"
PDF_PATH = "BCS-03-0078_2025_Harris_Assignment_Report.pdf"

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="TitleCenter", parent=styles["Title"], alignment=1))
styles.add(ParagraphStyle(name="MyHeading2", parent=styles["Heading2"], spaceBefore=12, spaceAfter=6))
styles.add(ParagraphStyle(name="MyBodyText", parent=styles["BodyText"], spaceAfter=8, leading=14))


def image_flowable(path, width=6.5 * inch):
    img = Image(path)
    img.drawHeight = img.drawHeight * (width / img.drawWidth)
    img.drawWidth = width
    return img


def build_report():
    doc = SimpleDocTemplate(PDF_PATH, pagesize=letter,
                            rightMargin=36, leftMargin=36,
                            topMargin=36, bottomMargin=36)
    story = []

    story.append(Paragraph("BCS 211: Computer Vision Assignment - Harris Corner Detection", styles["TitleCenter"]))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph("Student Number: BCS-03-0078/2025", styles["MyHeading2"]))
    story.append(Paragraph("Date: June 2026", styles["MyBodyText"]))
    story.append(Paragraph("This report documents the implementation and results of a Harris corner detector built from scratch in Python. The project uses Sobel gradients, a Gaussian-smoothed structure tensor, Harris response calculation, and non-maximum suppression to detect corners in two images.", styles["MyBodyText"]))
    story.append(Paragraph("The results below include grayscale conversion, gradient maps, structure tensor component visualizations, Harris response heatmaps, and final detected corner overlays for both images.", styles["MyBodyText"]))
    story.append(PageBreak())

    story.append(Paragraph("1. Image Collection", styles["Heading2"]))
    story.append(Paragraph("Two images were used for the assignment. The implementation automatically loads the first two valid image files from the 'images' directory.", styles["BodyText"]))
    story.append(Paragraph("Image 1: images/BCS-03-0078/2025 1.jpg", styles["BodyText"]))
    story.append(Paragraph("Image 2: images/BCS-03-0078/2025 2.png", styles["BodyText"]))
    story.append(Spacer(1, 0.1 * inch))
    story.append(Paragraph("The two images consist of a plain-background selfie and a textured-background selfie, as required by the assignment.", styles["BodyText"]))
    story.append(PageBreak())

    for idx in [1, 2]:
        story.append(Paragraph(f"2.{idx} Results for Image {idx}", styles["MyHeading2"]))
        story.append(Paragraph("The figure below shows the grayscale image and the Sobel gradients Ix and Iy.", styles["MyBodyText"]))
        chart_row = [
            image_flowable(os.path.join(OUTPUT_DIR, f"BCS-03-0078_2025_img{idx}_01_gray.png"), width=2.0 * inch),
            image_flowable(os.path.join(OUTPUT_DIR, f"BCS-03-0078_2025_img{idx}_02_Ix.png"), width=2.0 * inch),
            image_flowable(os.path.join(OUTPUT_DIR, f"BCS-03-0078_2025_img{idx}_03_Iy.png"), width=2.0 * inch),
        ]
        table = Table([chart_row], colWidths=[2.1 * inch] * 3)
        table.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                                   ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                                   ('LEFTPADDING', (0, 0), (-1, -1), 0),
                                   ('RIGHTPADDING', (0, 0), (-1, -1), 0)]))
        story.append(table)
        story.append(Spacer(1, 0.2 * inch))

        story.append(Paragraph("The structure tensor components after Gaussian smoothing are shown below: Ix², Iy², and IxIy.", styles["MyBodyText"]))
        tensor_row = [
            image_flowable(os.path.join(OUTPUT_DIR, f"BCS-03-0078_2025_img{idx}_04_Ix2_smooth.png"), width=2.0 * inch),
            image_flowable(os.path.join(OUTPUT_DIR, f"BCS-03-0078_2025_img{idx}_05_Iy2_smooth.png"), width=2.0 * inch),
            image_flowable(os.path.join(OUTPUT_DIR, f"BCS-03-0078_2025_img{idx}_06_IxIy_smooth.png"), width=2.0 * inch),
        ]
        table = Table([tensor_row], colWidths=[2.1 * inch] * 3)
        table.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                                   ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                                   ('LEFTPADDING', (0, 0), (-1, -1), 0),
                                   ('RIGHTPADDING', (0, 0), (-1, -1), 0)]))
        story.append(table)
        story.append(Spacer(1, 0.2 * inch))

        story.append(Paragraph("The Harris response heatmap and the final detected corner overlay are shown below.", styles["MyBodyText"]))
        response_row = [
            image_flowable(os.path.join(OUTPUT_DIR, f"BCS-03-0078_2025_img{idx}_07_R_k_0.04.png"), width=3.0 * inch),
            image_flowable(os.path.join(OUTPUT_DIR, f"BCS-03-0078_2025_img{idx}_08_corners_overlay.png"), width=3.0 * inch),
        ]
        table = Table([response_row], colWidths=[3.2 * inch] * 2)
        table.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                                   ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                                   ('LEFTPADDING', (0, 0), (-1, -1), 0),
                                   ('RIGHTPADDING', (0, 0), (-1, -1), 0)]))
        story.append(table)
        story.append(PageBreak())

    story.append(Paragraph("3. Side-by-Side Comparison", styles["MyHeading2"]))
    story.append(Paragraph("The following figure compares the two images side by side for background and corner detection analysis.", styles["MyBodyText"]))
    story.append(image_flowable(os.path.join(OUTPUT_DIR, "BCS-03-0078_2025_side_by_side.png"), width=6.5 * inch))
    story.append(PageBreak())

    story.append(Paragraph("4. Summary", styles["MyHeading2"]))
    story.append(Paragraph("The implemented Harris corner detector uses a 3x3 Sobel operator for gradient estimation, Gaussian smoothing on the structure tensor, and the standard Harris response formula R = det(M) - k * trace(M)^2. Non-maximum suppression and thresholding are applied to identify strong corner locations.", styles["MyBodyText"]))
    story.append(Paragraph("The results show meaningful corner detections in both images. The plain-background image produced fewer corners than the textured-background image, which is expected due to richer background structure.", styles["MyBodyText"]))
    story.append(Paragraph("This report is generated from the actual outputs produced by the current implementation and includes the required visualizations for the assignment.", styles["MyBodyText"]))

    doc.build(story)


if __name__ == "__main__":
    build_report()
