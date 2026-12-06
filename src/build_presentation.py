"""
Professional CM3720 presentation builder (PPTX + PDF).
Uses live app screenshots, clear language, and fixed slide alignment.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
SHOTS = REPORTS / "presentation" / "screenshots"
OUT_DIR = REPORTS / "presentation"
MOODLE = ROOT / "moodle_submission"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MOODLE.mkdir(parents=True, exist_ok=True)

# Brand colours aligned with the Streamlit app
BG = RGBColor(0x0F, 0x14, 0x1C)
PANEL = RGBColor(0x17, 0x1F, 0x2B)
ACCENT = RGBColor(0xD4, 0xA3, 0x4A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
MUTED = RGBColor(0xB7, 0xC0, 0xCC)
GREEN = RGBColor(0x3D, 0xDC, 0x97)

W = Inches(13.333)
H = Inches(7.5)

LINKS = {
    "app": "https://sri-lanka-used-car-price-predictor.streamlit.app/",
    "github": "https://github.com/aroshwijesinghe/srilankan-used-car-price-predictor",
    "dataset": "https://huggingface.co/datasets/AroshN/sri-lanka-used-car-listings",
}


def load_metrics():
    with open(REPORTS / "metrics.json", encoding="utf-8") as f:
        return json.load(f)


def style_run(run, text, size=18, bold=False, color=WHITE):
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = "Calibri"


def add_bg(slide, color=BG):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    # send to back
    spTree = slide.shapes._spTree
    sp = shape._element
    spTree.remove(sp)
    spTree.insert(2, sp)


def add_header_bar(slide, title: str, subtitle: str | None = None):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = PANEL
    bar.line.fill.background()
    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(1.05), W, Inches(0.06))
    accent.fill.solid()
    accent.fill.fore_color.rgb = ACCENT
    accent.line.fill.background()

    box = slide.shapes.add_textbox(Inches(0.55), Inches(0.22), Inches(12.2), Inches(0.45))
    style_run(box.text_frame.paragraphs[0].add_run(), title, 26, True, WHITE)
    if subtitle:
        sub = slide.shapes.add_textbox(Inches(0.55), Inches(0.62), Inches(12.2), Inches(0.35))
        style_run(sub.text_frame.paragraphs[0].add_run(), subtitle, 12, False, MUTED)


def add_footer(slide, page: int, total: int = 8):
    foot = slide.shapes.add_textbox(Inches(0.55), Inches(7.05), Inches(10), Inches(0.3))
    style_run(
        foot.text_frame.paragraphs[0].add_run(),
        "CM3720 · Sri Lanka Used Car Price Predictor",
        10,
        False,
        MUTED,
    )
    num = slide.shapes.add_textbox(Inches(11.6), Inches(7.05), Inches(1.3), Inches(0.3))
    p = num.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    style_run(p.add_run(), f"{page} / {total}", 10, False, MUTED)


def add_bullets_box(slide, left, top, width, height, bullets: list[str], size=16):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        style_run(p.add_run(), f"•  {line}", size, False, WHITE)


def fit_picture(slide, path: Path, left, top, max_w, max_h):
    """Place image scaled to fit inside a box without overflow (fixes slide alignment)."""
    if not path.exists():
        return
    from PIL import Image as PILImage

    with PILImage.open(path) as im:
        iw, ih = im.size
    max_w_px = float(max_w)
    max_h_px = float(max_h)
    # Inches values are already Length objects; use numeric inches
    max_w_in = max_w.inches if hasattr(max_w, "inches") else float(max_w)
    max_h_in = max_h.inches if hasattr(max_h, "inches") else float(max_h)
    scale = min(max_w_in / (iw / 96), max_h_in / (ih / 96), max_w_in / (iw / 120), 1.0)
    # Better: scale by aspect against target box
    target_aspect = max_w_in / max_h_in
    img_aspect = iw / ih
    if img_aspect > target_aspect:
        width = Inches(max_w_in)
        height = Inches(max_w_in / img_aspect)
    else:
        height = Inches(max_h_in)
        width = Inches(max_h_in * img_aspect)
    # centre inside box
    left_in = left.inches if hasattr(left, "inches") else float(left)
    top_in = top.inches if hasattr(top, "inches") else float(top)
    x = Inches(left_in + (max_w_in - width.inches) / 2)
    y = Inches(top_in + (max_h_in - height.inches) / 2)
    slide.shapes.add_picture(str(path), x, y, width=width, height=height)


def build_pptx(m: dict) -> Path:
    best = m["best_model"]
    test = m["test_metrics"][best]
    improve = m["baseline_comparison"]["rmse_improvement_vs_linear_pct"]

    prs = Presentation()
    prs.slide_width = W
    prs.slide_height = H

    # 1 Title
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s)
    banner = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(1.8), W, Inches(3.4))
    banner.fill.solid()
    banner.fill.fore_color.rgb = PANEL
    banner.line.fill.background()
    line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.7), Inches(2.1), Inches(1.4), Inches(0.08))
    line.fill.solid()
    line.fill.fore_color.rgb = ACCENT
    line.line.fill.background()
    t = s.shapes.add_textbox(Inches(0.7), Inches(2.35), Inches(12), Inches(1))
    style_run(t.text_frame.paragraphs[0].add_run(), "Sri Lanka Used Car Price Predictor", 34, True, WHITE)
    st = s.shapes.add_textbox(Inches(0.7), Inches(3.3), Inches(11.5), Inches(1.2))
    tf = st.text_frame
    tf.word_wrap = True
    style_run(
        tf.paragraphs[0].add_run(),
        "CM3720 Machine Learning · Interactive Streamlit app · CatBoost model",
        18,
        False,
        MUTED,
    )
    p2 = tf.add_paragraph()
    style_run(p2.add_run(), "Local Sri Lankan dataset  →  Train & evaluate  →  Live public demo", 16, False, ACCENT)
    add_footer(s, 1)

    # 2 Problem
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s)
    add_header_bar(s, "1 · The problem (Sri Lanka)", "Why this app matters")
    add_bullets_box(
        s,
        Inches(0.7),
        Inches(1.5),
        Inches(6.3),
        Inches(5),
        [
            "Buying/selling a used car in Sri Lanka is hard without a fair price guide.",
            "Price depends on brand, year, mileage, fuel (hybrid/EV), condition and district.",
            "Goal: predict listing price in Sri Lankan Rupees (LKR) from simple inputs.",
            "Users get an instant estimate + uncertainty band in the web app.",
        ],
        17,
    )
    fit_picture(s, SHOTS / "01_app_hero.png", Inches(7.2), Inches(1.45), Inches(5.6), Inches(5.2))
    add_footer(s, 2)

    # 3 Dataset
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s)
    add_header_bar(s, "2 · Dataset", "Sri Lankan used-car listings")
    add_bullets_box(
        s,
        Inches(0.7),
        Inches(1.45),
        Inches(6.2),
        Inches(5),
        [
            "Local Sri Lankan market data (not a generic global dataset).",
            f"4,455 raw rows → {m['n_rows_cleaned']:,} cleaned rows.",
            "Inputs: brand, model, year, mileage, engine, fuel, transmission, condition, district, features.",
            "Target: price_lkr (listing price in Sri Lankan Rupees).",
            "Published on Hugging Face with a data card.",
        ],
        16,
    )
    fit_picture(s, FIG / "06_brand_distribution.png", Inches(7.1), Inches(1.4), Inches(5.7), Inches(5.3))
    add_footer(s, 3)

    # 4 Cleaning + model
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s)
    add_header_bar(s, "3 · Cleaning & model", "Simple story of the pipeline")
    left = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(1.4), Inches(6.0), Inches(5.2))
    left.fill.solid()
    left.fill.fore_color.rgb = PANEL
    left.line.fill.background()
    right = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.8), Inches(1.4), Inches(6.0), Inches(5.2))
    right.fill.solid()
    right.fill.fore_color.rgb = PANEL
    right.line.fill.background()
    lt = s.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(5.5), Inches(0.4))
    style_run(lt.text_frame.paragraphs[0].add_run(), "How we cleaned data", 18, True, ACCENT)
    add_bullets_box(
        s,
        Inches(0.8),
        Inches(2.15),
        Inches(5.5),
        Inches(4.2),
        [
            "Remove missing / invalid values",
            "Filter impossible year, mileage, engine, price",
            "Create vehicle_age",
            "Brand-wise Interquartile Range (IQR) outliers",
            "One-Hot Encoding + scaling",
            "Train / Validation / Test split",
        ],
        15,
    )
    rt = s.shapes.add_textbox(Inches(7.05), Inches(1.6), Inches(5.5), Inches(0.4))
    style_run(rt.text_frame.paragraphs[0].add_run(), "Which model & why", 18, True, ACCENT)
    add_bullets_box(
        s,
        Inches(7.05),
        Inches(2.15),
        Inches(5.5),
        Inches(4.2),
        [
            "Baselines: Linear Regression, Decision Tree",
            "Complex: LightGBM, CatBoost, Voting, Stacking",
            "Tuned with Optuna on validation Root Mean Squared Error (RMSE)",
            f"Selected: {best} (best validation RMSE)",
            "Beats linear model on money-error metrics",
        ],
        15,
    )
    add_footer(s, 4)

    # 5 Results
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s)
    add_header_bar(
        s,
        "4 · Results (easy numbers)",
        "Root Mean Squared Error (RMSE) · Mean Absolute Error (MAE) · Coefficient of Determination (R²) · Mean Absolute Percentage Error (MAPE)",
    )
    cards = [
        ("Selected model", best.replace("_", " ").title(), ACCENT),
        ("R² (Coefficient of Determination)", f"{test['r2']:.3f}", GREEN),
        ("MAE (Mean Absolute Error)", f"Rs. {test['mae_lkr']:,.0f}", WHITE),
        ("RMSE vs Linear", f"−{improve:.1f}%", GREEN),
    ]
    for i, (label, value, color) in enumerate(cards):
        x = Inches(0.55 + i * 3.15)
        card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, Inches(1.4), Inches(3.0), Inches(1.7))
        card.fill.solid()
        card.fill.fore_color.rgb = PANEL
        card.line.fill.background()
        lb = s.shapes.add_textbox(x + Inches(0.15), Inches(1.55), Inches(2.7), Inches(0.6))
        lb.text_frame.word_wrap = True
        style_run(lb.text_frame.paragraphs[0].add_run(), label, 11, False, MUTED)
        vb = s.shapes.add_textbox(x + Inches(0.15), Inches(2.2), Inches(2.7), Inches(0.7))
        style_run(vb.text_frame.paragraphs[0].add_run(), value, 22, True, color)
    add_bullets_box(
        s,
        Inches(0.7),
        Inches(3.4),
        Inches(6.0),
        Inches(3.2),
        [
            f"MAPE (Mean Absolute Percentage Error): {test['mape_pct']:.2f}%",
            f"Test RMSE (Root Mean Squared Error): Rs. {test['rmse_lkr']:,.0f}",
            "Lower RMSE / MAE = better money accuracy",
            "R² close to 1.0 = model explains most price variation",
        ],
        16,
    )
    fit_picture(s, FIG / "05_baseline_vs_selected.png", Inches(6.9), Inches(3.3), Inches(5.9), Inches(3.4))
    add_footer(s, 5)

    # 6 Live app demo - form
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s)
    add_header_bar(s, "5 · Live web app (interactive)", "Enter car details → click Predict price")
    add_bullets_box(
        s,
        Inches(0.55),
        Inches(1.35),
        Inches(4.4),
        Inches(5.2),
        [
            "Quick examples: Aqua / Alto / Leaf",
            "Sliders for year, mileage, engine",
            "Dropdowns for fuel, transmission, district",
            "One-click Predict price button",
            "Designed for a 5-minute live demo",
            f"Open: {LINKS['app']}",
        ],
        15,
    )
    fit_picture(s, SHOTS / "02_app_form.png", Inches(5.1), Inches(1.3), Inches(7.7), Inches(5.4))
    add_footer(s, 6)

    # 7 Prediction result - FIXED ALIGNMENT (was overflowing before)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s)
    add_header_bar(s, "6 · Demo result from the app", "Meaningful output: price + uncertainty band")
    # Left text panel with fixed bounds
    panel = s.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(1.35), Inches(4.5), Inches(5.25)
    )
    panel.fill.solid()
    panel.fill.fore_color.rgb = PANEL
    panel.line.fill.background()
    add_bullets_box(
        s,
        Inches(0.75),
        Inches(1.55),
        Inches(4.1),
        Inches(4.8),
        [
            "Example: 2015 Toyota Aqua · Colombo",
            "Predicted fair price: Rs. 3,623,000",
            "About 36.23 lakhs",
            "Uncertainty band uses ± Mean Absolute Error (MAE)",
            "Range helps buyers/sellers negotiate safely",
            "Model shown in UI: CatBoost",
        ],
        15,
    )
    # Right screenshot strictly inside remaining area (fixes previous slide 7 overflow)
    fit_picture(
        s,
        SHOTS / "03_app_prediction.png",
        Inches(5.2),
        Inches(1.3),
        Inches(7.6),
        Inches(5.4),
    )
    add_footer(s, 7)

    # 8 Insights + close
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s)
    add_header_bar(s, "7 · Insights page & wrap-up", "Evaluation inside the same app")
    add_bullets_box(
        s,
        Inches(0.55),
        Inches(1.35),
        Inches(5.4),
        Inches(4.0),
        [
            "App also shows evaluation matrices and charts",
            "Compare CatBoost vs Linear Regression visually",
            "Limitations: listing prices ≠ final sale prices",
            "Future: live data, intervals, Sinhala/Tamil UI",
        ],
        15,
    )
    links = s.shapes.add_textbox(Inches(0.55), Inches(5.3), Inches(5.5), Inches(1.4))
    tf = links.text_frame
    tf.word_wrap = True
    style_run(tf.paragraphs[0].add_run(), "Links", 14, True, ACCENT)
    for url in (LINKS["app"], LINKS["github"], LINKS["dataset"]):
        p = tf.add_paragraph()
        style_run(p.add_run(), url, 11, False, MUTED)
    fit_picture(s, SHOTS / "05_metrics_cards.png", Inches(6.2), Inches(1.3), Inches(6.6), Inches(5.4))
    add_footer(s, 8)

    out = OUT_DIR / "ML_Assignment_Presentation.pptx"
    prs.save(str(out))
    return out


def build_pdf(m: dict) -> Path:
    best = m["best_model"]
    test = m["test_metrics"][best]
    improve = m["baseline_comparison"]["rmse_improvement_vs_linear_pct"]

    slides = [
        {
            "title": "Sri Lanka Used Car Price Predictor",
            "bullets": [
                "CM3720 Machine Learning — 5-minute presentation",
                "Local dataset → CatBoost model → Live Streamlit app",
                f"App: {LINKS['app']}",
            ],
            "image": SHOTS / "01_app_hero.png",
        },
        {
            "title": "1 · Problem (Sri Lanka)",
            "bullets": [
                "Hard to judge a fair used-car listing price",
                "Depends on brand, year, mileage, fuel, district",
                "Predict price in Sri Lankan Rupees (LKR)",
            ],
            "image": SHOTS / "01_app_hero.png",
        },
        {
            "title": "2 · Dataset",
            "bullets": [
                f"4,455 raw → {m['n_rows_cleaned']:,} cleaned Sri Lankan listings",
                "Target: price_lkr",
                "Published on Hugging Face with data card",
            ],
            "image": FIG / "06_brand_distribution.png",
        },
        {
            "title": "3 · Cleaning & model",
            "bullets": [
                "Clean ranges + Interquartile Range (IQR) outliers + encoding",
                "Baselines + LightGBM/CatBoost ensembles",
                f"Selected: {best} via validation Root Mean Squared Error (RMSE)",
            ],
            "image": FIG / "01_rmse_comparison.png",
        },
        {
            "title": "4 · Results",
            "bullets": [
                f"Coefficient of Determination (R²) = {test['r2']:.3f}",
                f"Mean Absolute Error (MAE) ≈ Rs. {test['mae_lkr']:,.0f}",
                f"Root Mean Squared Error (RMSE) improved {improve:.1f}% vs Linear",
                f"Mean Absolute Percentage Error (MAPE) = {test['mape_pct']:.2f}%",
            ],
            "image": FIG / "05_baseline_vs_selected.png",
        },
        {
            "title": "5 · Interactive web app",
            "bullets": [
                "Pick example or enter vehicle details",
                "Click Predict price",
                "Live public deployment for marking/demo",
            ],
            "image": SHOTS / "02_app_form.png",
        },
        {
            "title": "6 · Demo prediction (aligned layout)",
            "bullets": [
                "2015 Toyota Aqua · Colombo → Rs. 3,623,000",
                "Shows ± Mean Absolute Error (MAE) uncertainty band",
                "Clear, meaningful result for buyers/sellers",
            ],
            "image": SHOTS / "03_app_prediction.png",
        },
        {
            "title": "7 · Wrap-up & links",
            "bullets": [
                f"App: {LINKS['app']}",
                f"GitHub: {LINKS['github']}",
                f"Dataset: {LINKS['dataset']}",
                "Thank you — questions?",
            ],
            "image": SHOTS / "05_metrics_cards.png",
        },
    ]

    out = OUT_DIR / "ML_Assignment_Presentation.pdf"
    with PdfPages(out) as pdf:
        for i, slide in enumerate(slides, 1):
            fig = plt.figure(figsize=(13.333, 7.5))
            fig.patch.set_facecolor("#0F141C")
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")
            # header
            ax.add_patch(plt.Rectangle((0, 0.86), 1, 0.14, color="#171F2B"))
            ax.add_patch(plt.Rectangle((0, 0.86), 1, 0.01, color="#D4A34A"))
            ax.text(0.04, 0.93, slide["title"], color="white", fontsize=22, fontweight="bold", va="center")
            # bullets on left
            y = 0.78
            for b in slide["bullets"]:
                ax.text(0.04, y, f"•  {b}", color="#F2F5F8", fontsize=14, va="top")
                y -= 0.09
            ax.text(0.04, 0.04, f"CM3720  ·  {i}/8", color="#8A94A3", fontsize=10)
            # image on right with safe box (prevents overflow / bad alignment)
            img_path = slide["image"]
            if img_path and Path(img_path).exists():
                ax_img = fig.add_axes([0.48, 0.10, 0.48, 0.70])
                ax_img.imshow(plt.imread(img_path))
                ax_img.axis("off")
                for spine in ax_img.spines.values():
                    spine.set_visible(False)
            pdf.savefig(fig, facecolor=fig.get_facecolor())
            plt.close(fig)
    return out


def main() -> None:
    m = load_metrics()
    pptx = build_pptx(m)
    pdf = build_pdf(m)
    # refresh Moodle copies
    shutil.copy2(pdf, MOODLE / "CM3720_Presentation_Slides.pdf")
    shutil.copy2(pptx, MOODLE / "CM3720_Presentation_Slides.pptx")
    print(f"Wrote {pptx}")
    print(f"Wrote {pdf}")
    print(f"Updated {MOODLE / 'CM3720_Presentation_Slides.pdf'}")


if __name__ == "__main__":
    main()
