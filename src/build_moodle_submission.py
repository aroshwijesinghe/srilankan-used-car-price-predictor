"""
Build Moodle submission pack for CM3720:
- Short report PDF (with links + acronym long forms)
- Presentation slides PDF
- Source-code ZIP
- Links checklist
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "moodle_submission"
OUT.mkdir(parents=True, exist_ok=True)

LINKS = {
    "github": "https://github.com/aroshwijesinghe/srilankan-used-car-price-predictor",
    "dataset": "https://huggingface.co/datasets/AroshN/sri-lanka-used-car-listings",
    "app": "https://sri-lanka-used-car-price-predictor.streamlit.app/",
    "model": "https://huggingface.co/AroshN/sri-lanka-used-car-price-model",
}


def styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "T",
            parent=base["Title"],
            fontSize=16,
            textColor=colors.HexColor("#0B6E4F"),
            alignment=TA_CENTER,
            spaceAfter=8,
        ),
        "h1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontSize=12,
            textColor=colors.HexColor("#0B6E4F"),
            spaceBefore=10,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "B",
            parent=base["BodyText"],
            fontSize=9.5,
            leading=13,
            alignment=TA_JUSTIFY,
            spaceAfter=5,
        ),
        "bullet": ParagraphStyle(
            "Bu",
            parent=base["BodyText"],
            fontSize=9.5,
            leading=12,
            leftIndent=8,
            spaceAfter=2,
        ),
        "small": ParagraphStyle(
            "S",
            parent=base["Normal"],
            fontSize=8.5,
            textColor=colors.grey,
            alignment=TA_CENTER,
        ),
        "link": ParagraphStyle(
            "L",
            parent=base["BodyText"],
            fontSize=9.5,
            leading=12,
            alignment=TA_LEFT,
            spaceAfter=3,
        ),
    }


def bullets(items, style):
    return ListFlowable(
        [
            ListItem(Paragraph(i, style), leftIndent=6, bulletColor=colors.HexColor("#0B6E4F"))
            for i in items
        ],
        bulletType="bullet",
        start="•",
    )


def table(data, widths):
    t = Table(data, colWidths=widths, hAlign="LEFT")
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B6E4F")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C5D5CE")),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F7FBF8")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return t


def build_report_pdf(path: Path) -> None:
    s = styles()
    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="CM3720 Short Report — Sri Lanka Used Car Price Predictor",
    )
    story = []
    story.append(Paragraph("CM3720 Machine Learning — Continuous Assessment", s["title"]))
    story.append(Paragraph("Short Report: Sri Lanka Used Car Price Predictor", s["small"]))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Required links", s["h1"]))
    story.append(Paragraph(f"1. Public GitHub repository: {LINKS['github']}", s["link"]))
    story.append(Paragraph(f"2. Published dataset: {LINKS['dataset']}", s["link"]))
    story.append(Paragraph(f"3. Deployed application: {LINKS['app']}", s["link"]))
    story.append(Paragraph(f"4. Published model (optional): {LINKS['model']}", s["link"]))

    story.append(Paragraph("1. Problem statement", s["h1"]))
    story.append(
        Paragraph(
            "Used-car buyers and sellers in Sri Lanka need a quick estimate of a fair listing price "
            "in Sri Lankan Rupees (LKR). Prices vary by brand, age, mileage, fuel type "
            "(including hybrid / Electric Vehicle (EV)), condition and district. This project trains a "
            "Machine Learning (ML) regression model and deploys an interactive application that "
            "predicts continuous <b>price_lkr</b> from those attributes.",
            s["body"],
        )
    )

    story.append(Paragraph("2. Dataset description", s["h1"]))
    story.append(
        bullets(
            [
                "Local Sri Lankan used-car listings (not a generic global dataset).",
                "Raw rows: 4,455 → cleaned modelling rows: 4,255.",
                "Target: price_lkr (Sri Lankan Rupees / LKR).",
                "Features: brand, model, year, engine_cc, fuel_type, transmission, mileage_km, condition, district, feature flags.",
                "Data card: docs/DATA_CARD.md in the repository.",
                f"Published dataset: {LINKS['dataset']}",
            ],
            s["bullet"],
        )
    )

    story.append(Paragraph("3. Preprocessing / how data was cleaned", s["h1"]))
    story.append(
        bullets(
            [
                "Drop rows with missing critical fields.",
                "Keep price_lkr &gt; 100,000 Sri Lankan Rupees (LKR).",
                "Keep year 1995–2025; mileage 0–400,000 km; engine_cc 0–6000 (0 allowed for Electric Vehicle / EV).",
                "Create vehicle_age = 2025 − year_of_manufacture.",
                "Remove brand-wise Interquartile Range (IQR) price outliers.",
                "One-Hot Encoding for categoricals; StandardScaler for numeric features.",
                "Train / Validation / Test split ≈ 70% / 15% / 15% to avoid evaluation leakage.",
            ],
            s["bullet"],
        )
    )

    story.append(Paragraph("4. Model selection and hyperparameter tuning", s["h1"]))
    story.append(
        Paragraph(
            "<b>Baselines (lecture-style simple models only for comparison):</b> Linear Regression and a single Decision Tree.",
            s["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Complex models:</b> LightGBM, CatBoost, Voting ensemble and Stacking ensemble "
            "(Gradient Boosted Decision Trees / GBDT family). These capture non-linear interactions "
            "such as brand × year × fuel better than a single linear model.",
            s["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Tuning:</b> Optuna minimised validation Root Mean Squared Error (RMSE) for LightGBM and CatBoost "
            "(learning rate, depth / leaves, regularisation, sampling, iterations / estimators). "
            "The final model was selected by lowest validation Root Mean Squared Error (RMSE).",
            s["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Selected model:</b> CatBoost (complex ensemble-family boosted tree model required by the brief).",
            s["body"],
        )
    )

    story.append(Paragraph("5. Evaluation results", s["h1"]))
    story.append(
        Paragraph(
            "Because the target is continuous, classification metrics such as accuracy are not used. "
            "We report Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), "
            "Coefficient of Determination (R²) and Mean Absolute Percentage Error (MAPE).",
            s["body"],
        )
    )
    story.append(
        table(
            [
                [
                    "Metric",
                    "Linear Regression (baseline)",
                    "CatBoost (selected)",
                ],
                ["RMSE (Root Mean Squared Error, LKR)", "1,229,018", "579,714"],
                ["MAE (Mean Absolute Error, LKR)", "846,270", "367,112"],
                ["R² (Coefficient of Determination)", "0.8958", "0.9768"],
                ["MAPE (Mean Absolute Percentage Error, %)", "29.99", "8.42"],
            ],
            [2.6 * inch, 2.0 * inch, 1.8 * inch],
        )
    )
    story.append(Spacer(1, 5))
    story.append(
        Paragraph(
            "Root Mean Squared Error (RMSE) improved by <b>52.83%</b> versus Linear Regression on the held-out test set.",
            s["body"],
        )
    )

    story.append(Paragraph("6. Application and deployment", s["h1"]))
    story.append(
        bullets(
            [
                "Framework: Streamlit User Interface (UI).",
                "User enters vehicle details and receives predicted price in Sri Lankan Rupees (LKR).",
                "Result includes ± Mean Absolute Error (MAE) uncertainty band for meaningful interpretation.",
                f"Public deployment (working link): {LINKS['app']}",
                f"Source repository: {LINKS['github']}",
            ],
            s["bullet"],
        )
    )

    story.append(Paragraph("7. Limitations and future improvements", s["h1"]))
    story.append(
        bullets(
            [
                "Listing prices are not always confirmed sale prices.",
                "Tax / import / Foreign Exchange (FX) shocks can shift future market levels.",
                "District-level location is coarse.",
                "Future work: live marketplace data, prediction intervals, Sinhala/Tamil User Interface (UI), monitoring after deployment.",
            ],
            s["bullet"],
        )
    )

    story.append(Paragraph("8. Tools cited", s["h1"]))
    story.append(
        Paragraph(
            "Python; pandas; NumPy; scikit-learn; LightGBM; CatBoost; Optuna; Streamlit; "
            "Matplotlib / Seaborn; Hugging Face Datasets; GitHub; Streamlit Community Cloud.",
            s["body"],
        )
    )

    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "CM3720 individual assignment report — include this PDF with the source ZIP and presentation PDF on Moodle.",
            s["small"],
        )
    )
    doc.build(story)


def build_presentation_pdf(path: Path) -> None:
    """Rebuild a clean 5-minute PDF slide deck with current metrics and links."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    fig_dir = ROOT / "reports" / "figures"
    slides = [
        (
            "Sri Lanka Used Car Price Predictor",
            [
                "CM3720 Machine Learning — Continuous Assessment",
                "Local Sri Lankan dataset → Complex model → Deployed app",
                "[Your Name / Index Number]",
                f"App: {LINKS['app']}",
            ],
            None,
        ),
        (
            "Problem & Sri Lankan Relevance",
            [
                "Fair used-car pricing is hard for buyers and sellers",
                "Local factors: brand mix, reconditioned imports, hybrids, district demand",
                "Predict listing price in Sri Lankan Rupees (LKR)",
            ],
            None,
        ),
        (
            "Dataset",
            [
                "Sri Lankan used-car listings Comma-Separated Values (CSV)",
                "4,455 raw → 4,255 cleaned rows",
                f"Published: {LINKS['dataset']}",
            ],
            fig_dir / "06_brand_distribution.png",
        ),
        (
            "How Data Was Cleaned",
            [
                "Drop missing fields; price filter in Sri Lankan Rupees (LKR)",
                "Filter year / mileage / engine; create vehicle_age",
                "Brand-wise Interquartile Range (IQR) outlier removal",
                "One-Hot Encoding + scaling; Train / Validation / Test split",
            ],
            fig_dir / "07_price_distribution.png",
        ),
        (
            "Model & Tuning",
            [
                "Baselines: Linear Regression, Decision Tree",
                "Complex: LightGBM, CatBoost, Voting, Stacking",
                "Optuna tunes validation Root Mean Squared Error (RMSE)",
                "Selected: CatBoost",
            ],
            fig_dir / "01_rmse_comparison.png",
        ),
        (
            "Results",
            [
                "Coefficient of Determination (R²) = 0.9768",
                "Mean Absolute Error (MAE) ≈ Rs. 367,112",
                "Mean Absolute Percentage Error (MAPE) ≈ 8.42%",
                "Root Mean Squared Error (RMSE) −52.83% vs Linear Regression",
            ],
            fig_dir / "05_baseline_vs_selected.png",
        ),
        (
            "Deployed Application (Demo)",
            [
                "Streamlit User Interface (UI): inputs → predicted Sri Lankan Rupees (LKR)",
                "Shows ± Mean Absolute Error (MAE) uncertainty band",
                f"Live: {LINKS['app']}",
                "Demonstrate a real prediction now",
            ],
            fig_dir / "03_pred_vs_actual.png",
        ),
        (
            "Links & Close",
            [
                f"GitHub: {LINKS['github']}",
                f"Dataset: {LINKS['dataset']}",
                f"App: {LINKS['app']}",
                "Limitations + future work → Thank you",
            ],
            None,
        ),
    ]

    with PdfPages(path) as pdf:
        for title, points, image in slides:
            fig = plt.figure(figsize=(13.333, 7.5))
            fig.patch.set_facecolor("#F7FBF8")
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")
            ax.add_patch(plt.Rectangle((0, 0.88), 1, 0.12, color="#0B6E4F"))
            ax.text(0.04, 0.93, title, color="white", fontsize=20, fontweight="bold", va="center")
            y = 0.78
            for p in points:
                ax.text(0.05, y, f"• {p}", fontsize=14, color="#102A23", va="top", wrap=True)
                y -= 0.09
            if image and Path(image).exists():
                img = plt.imread(image)
                ax_img = fig.add_axes([0.52, 0.10, 0.44, 0.62])
                ax_img.imshow(img)
                ax_img.axis("off")
            pdf.savefig(fig)
            plt.close(fig)


def build_zip(path: Path) -> None:
    exclude_dirs = {
        ".venv",
        "venv",
        "__pycache__",
        ".git",
        ".pytest_cache",
        ".ipynb_checkpoints",
        "catboost_info",
        "mlruns",
        "moodle_submission",
        "node_modules",
    }
    exclude_suffixes = {".pyc", ".pyo"}

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in ROOT.rglob("*"):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(ROOT)
            if any(part in exclude_dirs for part in rel.parts):
                continue
            if file_path.suffix.lower() in exclude_suffixes:
                continue
            # Skip huge/irrelevant caches if any
            if rel.as_posix().startswith("moodle_submission/"):
                continue
            zf.write(file_path, arcname=str(Path("srilankan-used-car-price-predictor") / rel))


def write_checklist(path: Path) -> None:
    path.write_text(
        f"""# CM3720 Moodle Submission Pack

Upload these files to Moodle:

1. **CM3720_Short_Report.pdf** — short report with all required links
2. **CM3720_Presentation_Slides.pdf** — 5-minute presentation slides (PDF)
3. **srilankan-used-car-price-predictor-source.zip** — project source code

## Required links (also inside the report)
- GitHub: {LINKS['github']}
- Dataset: {LINKS['dataset']}
- Deployed app: {LINKS['app']}

## Before uploading
- [ ] Open the live app in an incognito window and confirm it works
- [ ] Put your name / index on the first presentation slide if needed
- [ ] Confirm dataset page is public on Hugging Face
""",
        encoding="utf-8",
    )


def main() -> None:
    report = OUT / "CM3720_Short_Report.pdf"
    slides = OUT / "CM3720_Presentation_Slides.pdf"
    zpath = OUT / "srilankan-used-car-price-predictor-source.zip"
    checklist = OUT / "SUBMIT_THESE_TO_MOODLE.md"

    print("Building report PDF...")
    build_report_pdf(report)

    print("Building presentation PDF...")
    build_presentation_pdf(slides)
    # Also refresh reports/presentation copy
    dest_slides = ROOT / "reports" / "presentation" / "ML_Assignment_Presentation.pdf"
    dest_slides.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(slides, dest_slides)

    print("Building source ZIP...")
    build_zip(zpath)

    write_checklist(checklist)

    print(f"Wrote {report}")
    print(f"Wrote {slides}")
    print(f"Wrote {zpath}")
    print(f"Wrote {checklist}")
    for p in [report, slides, zpath]:
        print(f"  {p.name}: {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
