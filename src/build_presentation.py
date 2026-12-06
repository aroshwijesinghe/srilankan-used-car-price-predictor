"""Build the final assignment PowerPoint from metrics + figures."""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
OUT_DIR = REPORTS / "presentation"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def style_run(run, text: str, size: int = 18, bold: bool = False, color=(20, 28, 40)) -> None:
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(*color)
    run.font.name = "Calibri"


def add_title_slide(prs: Presentation, title: str, subtitle: str) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    title_box = slide.shapes.add_textbox(Inches(0.7), Inches(2.2), Inches(12), Inches(1.2))
    p = title_box.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    style_run(p.add_run(), title, 34, True)

    sub = slide.shapes.add_textbox(Inches(0.7), Inches(3.5), Inches(12), Inches(1.5))
    sp = sub.text_frame.paragraphs[0]
    sub.text_frame.word_wrap = True
    style_run(sp.add_run(), subtitle, 18, False, (60, 72, 88))


def add_bullets(prs: Presentation, title: str, bullets: list[str]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    title_box = slide.shapes.add_textbox(Inches(0.7), Inches(0.4), Inches(12), Inches(0.8))
    style_run(title_box.text_frame.paragraphs[0].add_run(), title, 28, True)

    body = slide.shapes.add_textbox(Inches(0.9), Inches(1.4), Inches(11.5), Inches(5.5))
    tf = body.text_frame
    tf.word_wrap = True
    for i, line in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = 0
        p.space_after = Pt(10)
        style_run(p.add_run(), f"• {line}", 18)


def add_image_slide(prs: Presentation, title: str, image: Path, caption: str) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    title_box = slide.shapes.add_textbox(Inches(0.7), Inches(0.3), Inches(12), Inches(0.7))
    style_run(title_box.text_frame.paragraphs[0].add_run(), title, 26, True)
    if image.exists():
        slide.shapes.add_picture(str(image), Inches(1.2), Inches(1.2), width=Inches(10.5))
    cap = slide.shapes.add_textbox(Inches(0.7), Inches(6.7), Inches(12), Inches(0.5))
    style_run(cap.text_frame.paragraphs[0].add_run(), caption, 14, False, (80, 90, 100))


def main() -> None:
    with open(REPORTS / "metrics.json", encoding="utf-8") as f:
        m = json.load(f)
    best = m["best_model"]
    test = m["test_metrics"][best]
    linear = m["baseline_comparison"]["linear_regression_test"]
    improve = m["baseline_comparison"]["rmse_improvement_vs_linear_pct"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    add_title_slide(
        prs,
        "Sri Lanka Used Car Price Predictor",
        "ML assignment · Regression · CatBoost selected model · Streamlit live demo",
    )
    add_bullets(
        prs,
        "1. Problem & objective",
        [
            "Estimate fair Sri Lankan used-car listing prices in LKR.",
            "Help buyers/sellers judge price across brand, year, mileage, fuel, district and condition.",
            "Deliver a trained model plus an interactive Streamlit web app.",
        ],
    )
    add_bullets(
        prs,
        "2. Dataset (Sri Lankan context)",
        [
            f"Curated listings: 4,455 raw → {m['n_rows_cleaned']:,} cleaned rows.",
            "Features: brand, model, year, mileage, engine cc, fuel, transmission, condition, district, amenities.",
            "Target: price_lkr (listing-style price).",
            "Data card: docs/DATA_CARD.md · Hugging Face dataset published.",
        ],
    )
    add_bullets(
        prs,
        "3. Method",
        [
            "Preprocess: cleaning, IQR outlier handling, one-hot encoding, scaling, train/val/test split.",
            "Baselines: Linear Regression, Decision Tree.",
            "Complex models: LightGBM, CatBoost, Voting, Stacking (Optuna-tuned).",
            "Selection rule: lowest validation RMSE, then report held-out test metrics.",
        ],
    )
    add_bullets(
        prs,
        "4. Results — selected model",
        [
            f"Selected model: {best} (lowest validation RMSE).",
            f"Test RMSE: Rs. {test['rmse_lkr']:,.0f} · MAE: Rs. {test['mae_lkr']:,.0f} · R²: {test['r2']:.4f} · MAPE: {test['mape_pct']:.2f}%.",
            f"Vs Linear Regression RMSE: {improve}% lower (Rs. {linear['rmse_lkr']:,.0f} → Rs. {test['rmse_lkr']:,.0f}).",
            "Regression metrics used (not accuracy / confusion matrix).",
        ],
    )
    add_image_slide(
        prs,
        "5. RMSE comparison",
        FIG / "01_rmse_comparison.png",
        "Lower is better. Selected model highlighted in the evaluation figures.",
    )
    add_image_slide(
        prs,
        "6. Predicted vs actual",
        FIG / "03_pred_vs_actual.png",
        "Points near the diagonal indicate accurate price estimates.",
    )
    add_image_slide(
        prs,
        "7. Residuals",
        FIG / "04_residuals.png",
        "Residuals centred near zero suggest limited systematic bias.",
    )
    add_bullets(
        prs,
        "8. Application & deployment",
        [
            "Streamlit app: vehicle form → fair listing price + uncertainty band (± test MAE).",
            "View more page: evaluation matrices, metric explanations, charts, hyperparameters.",
            "Live demo: https://sri-lanka-used-car-price-predictor.streamlit.app/",
            "GitHub: https://github.com/aroshwijesinghe/srilankan-used-car-price-predictor",
            "HF dataset + model published; Docker Space skipped (HF PRO required).",
        ],
    )
    add_bullets(
        prs,
        "9. Limitations & conclusion",
        [
            "Predicts listing-style prices, not guaranteed sold prices.",
            "Tax / import / FX shocks can shift future market levels.",
            "Complex model clearly beats linear baseline on RMSE/MAE/R².",
            "End-to-end delivery: data → training → evaluation → interactive demo.",
        ],
    )

    pptx_path = OUT_DIR / "ML_Assignment_Presentation.pptx"
    prs.save(str(pptx_path))
    print(f"Wrote {pptx_path}")


if __name__ == "__main__":
    main()
