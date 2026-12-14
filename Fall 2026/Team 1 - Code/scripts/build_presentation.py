"""Build presentation-ready PPTX + PDF with natural prose (not telegraphic bullets)."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.colors import HexColor
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, KeepTogether

ROOT = Path(__file__).resolve().parents[1]
CH = ROOT / "outputs" / "charts"
OUT = ROOT / "outputs"
PPTX = OUT / "Invisible_Primes_Draft_Slides.pptx"
PDF = OUT / "Invisible_Primes_Presentation.pdf"

NAVY = RGBColor(0x1D, 0x35, 0x5C)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
DARK = RGBColor(0x1F, 0x29, 0x37)
GRAY = RGBColor(0x4B, 0x55, 0x63)
LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

# Each slide: title, list of full sentences, optional image
SLIDES = [
    {
        "title": "Invisible Primes",
        "lines": [
            "Finding creditworthy borrowers who are hidden inside subprime LendingClub grades.",
            "We predict default risk with machine learning, then check whether the loans we flag were actually good investments using real payments and recoveries.",
        ],
        "hero": True,
    },
    {
        "title": "The idea",
        "lines": [
            "LendingClub grades every loan from A to G and charges a higher interest rate when the grade looks riskier.",
            "Some borrowers graded D through G may still repay about as reliably as safer grades.",
            "If that happens, a buyer gets a high interest rate without taking on as much default risk as the grade suggests.",
            "Our project tests whether a model can find those borrowers in historical LendingClub data.",
        ],
    },
    {
        "title": "What we built",
        "lines": [
            "We built one machine learning product: a model that estimates each loan’s chance of default.",
            "We still care about investment usefulness, but that part is an evaluation step, not a second trained model.",
            "After the default model flags loans, we measure the cash those loans actually returned, including early payoffs and recoveries after charge-off.",
            "That keeps the scope focused, which is what our midterm feedback asked for.",
        ],
    },
    {
        "title": "The questions we answer",
        "lines": [
            "First: among loans graded D through G, can we identify a subset that defaults about as often as grade B?",
            "Second: using money that was actually paid back, were those loans better investments than the rest of D through G?",
            "Third: inside a single letter grade, can the model still tell riskier loans from safer ones better than the grade alone?",
        ],
    },
    {
        "title": "Grades, rates, and what “risky on paper” means",
        "lines": [
            "A LendingClub grade is the platform’s risk label for the loan, and the interest rate is how that risk gets priced.",
            "In this dataset, default rates rise sharply from A to G, while average FICO scores barely move.",
            "So when we say a loan looks subprime on paper, we mean grades D through G, not a rejected deep-subprime credit file.",
            "Everyone in this accepted-loan tape was already approved, usually with a FICO around 660 or higher.",
        ],
        "image": "grade_default_ladder.png",
    },
    {
        "title": "How we calculate realized return",
        "lines": [
            "For each finished loan we add up principal repaid, interest repaid, late fees, and post-default recoveries, then subtract collection fees.",
            "We divide that cash by the original loan amount and subtract one. Positive means the lender got back more than was lent; negative means less.",
            "Early payoffs are already reflected, because we only count interest that was actually received.",
            "This is a simple cash multiple for comparing groups. It is not a full bank-style IRR.",
        ],
        "image": "return_formula.png",
    },
    {
        "title": "How we measure loss given default",
        "lines": [
            "Loss given default is the share of a loan that is lost when the borrower charges off.",
            "In the midterm work we assumed that loss was about 60 percent.",
            "With the full tape we no longer need that assumption. We observe the cash that came back after default.",
            "On test-set defaults, the average realized return is about negative 62 percent, so observed loss given default is roughly 62 percent.",
        ],
        "image": "lgd_explained.png",
    },
    {
        "title": "Data and missing outcomes",
        "lines": [
            "We moved from the smaller course files to the full LendingClub accepted-loan tape, which includes payments and recoveries.",
            "About 912,000 loans were still Current, Late, or otherwise unfinished, so we dropped them.",
            "A supervised default model needs a known final outcome, and so does an honest cash evaluation.",
            "That choice biases absolute returns downward, because early defaults and early payoffs are over-represented among resolved loans.",
        ],
    },
    {
        "title": "Train, validation, and test",
        "lines": [
            "We split by issue date so the model only learns from the past.",
            "Training uses loans from 2014 and 2015.",
            "Validation uses the first half of 2016 to choose the winning model and the invisible-prime probability cutoff.",
            "Test uses resolved loans from mid-2016 through 2018, reported once with those choices frozen.",
        ],
        "image": "validation_protocol.png",
    },
    {
        "title": "What we measure, and why accuracy is the wrong score",
        "lines": [
            "ROC-AUC tells us how well the model ranks riskier loans above safer ones.",
            "Within-grade ROC-AUC asks the same question inside a single letter grade, which is the metric that matters for invisible primes.",
            "PR-AUC puts more weight on performance when defaults are uncommon.",
            "Accuracy is a poor goal here, because calling every loan “will repay” looks accurate when most loans do not default.",
        ],
        "image": "metrics_explained.png",
    },
    {
        "title": "The three algorithms we compared",
        "lines": [
            "Logistic regression turns a weighted combination of features into a default probability. It is clear and stable, but weak when risk depends on feature interactions.",
            "A random forest averages many decision trees. It can capture nonlinear patterns, but it was less precise than boosting for within-grade ranking.",
            "Gradient boosting builds trees in sequence, and each new tree focuses on loans the earlier trees mishandled.",
            "We trained each algorithm with borrower information alone, and again with LendingClub’s grade and interest rate included.",
        ],
        "image": "ml_algorithms_explained.png",
    },
    {
        "title": "Bakeoff results",
        "lines": [
            "The validation winner was gradient boosting with grade and interest rate included.",
            "Its within-grade ROC-AUC was about 0.618, compared with about 0.545 for using the grade alone.",
            "On the frozen test set, overall ROC-AUC was about 0.70.",
            "Models that could see LendingClub’s grade beat models that ignored it, which means we should refine the seller’s label rather than throw it away.",
        ],
        "image": "bakeoff_annotated.png",
    },
    {
        "title": "Why boosting won",
        "lines": [
            "Invisible primes are mostly an interaction story: a risky grade combined with low debt-to-income and a small loan relative to income.",
            "Logistic regression has trouble expressing that kind of combination, so it ranked within-grade risk less well.",
            "Random forest can model interactions, but on this bakeoff it still trailed boosting.",
            "Boosting keeps correcting hard cases, which is exactly where same-grade differences show up.",
        ],
    },
    {
        "title": "How we define an invisible prime",
        "lines": [
            "The loan must be graded D, E, F, or G.",
            "The model’s predicted chance of default must sit at or below a cutoff chosen on the validation period.",
            "We chose that cutoff so the flagged validation loans defaulted at roughly grade B’s rate, with a small allowance of about 15 percent above it.",
            "The cutoff, about 13.6 percent predicted default probability, was then frozen before we looked at test results.",
        ],
    },
    {
        "title": "Default results on the test set",
        "lines": [
            "We flagged 1,699 invisible primes. They defaulted 15.6 percent of the time and paid about 19.3 percent interest.",
            "Grade B loans also defaulted 15.6 percent of the time, but paid only about 10.6 percent interest.",
            "The remaining D through G loans defaulted 37.5 percent of the time.",
            "So the flagged group matches grade B on defaults while still carrying a subprime interest rate. It is a niche, about 2 percent of D through G, not most of the bucket.",
        ],
        "image": "default_rates_by_group.png",
    },
    {
        "title": "Why they look risky on paper but repay better",
        "lines": [
            "Their FICO scores are almost the same as other D through G borrowers, so the credit score is not the hidden signal.",
            "What stands out is leverage: much lower debt-to-income, and a much smaller loan relative to income.",
            "LendingClub still places them in a high-rate D through G bucket, but the specific loan is easy to repay.",
            "In short, the grade overstates risk for low-leverage borrowers inside those buckets.",
        ],
        "image": "why_invisible_primes.png",
    },
    {
        "title": "The profile evidence",
        "lines": [
            "Compared with other D through G loans, invisible primes look similar on FICO.",
            "They look very different on debt-to-income and loan size relative to income.",
            "That supports a “misgraded leverage” story, not a “secretly excellent credit score” story.",
            "One caveat: some of the effect may come from the small loan itself, not only from borrower quality. That needs a matched loan-size check later.",
        ],
        "image": "profile_comparison.png",
    },
    {
        "title": "Investment results using real cash",
        "lines": [
            "Invisible primes returned about negative 1.2 percent on average using actual payments and recoveries.",
            "Prime A and B loans returned about negative 1.4 percent. Other D through G returned about negative 14 percent.",
            "Relative to their grade bucket, the flagged loans look far better, and they land close to prime on cash.",
            "This is the investment usefulness check. It is not a separately trained pricing model.",
        ],
        "image": "realized_returns_by_group.png",
    },
    {
        "title": "Why group averages can still look negative",
        "lines": [
            "Fully paid loans in the test set returned about positive 10 percent on average.",
            "Defaulted loans returned about negative 62 percent.",
            "With roughly 22 percent defaults among resolved test loans, those losses pull many group averages below zero.",
            "Early payoffs also reduce interest income. So we emphasize relative gaps more than absolute percentages.",
        ],
        "image": "why_returns_negative.png",
    },
    {
        "title": "Limitations",
        "lines": [
            "Resolved-only evaluation makes absolute returns look worse than a live portfolio would.",
            "We only tested one economic window, 2016 through 2018, not a deep recession.",
            "The invisible-prime set is small, so this is a niche finding rather than proof that most subprime is mispriced.",
            "We cannot speak for rejected applicants, our return metric is not a full IRR, and features like state would need fairness review before real lending use.",
        ],
    },
    {
        "title": "Bottom line",
        "lines": [
            "Loans with the same LendingClub grade are not equally risky, and a model can rank them.",
            "The invisible primes we flagged defaulted like grade B borrowers while paying roughly 19 percent interest.",
            "On real cash, they looked close to prime and much better than buying D through G blindly.",
            "They are graded poorly because of risk buckets and pricing, and they repay better mainly because they borrow little relative to their income.",
        ],
    },
]


def set_run(run, size=16, bold=False, color=DARK):
    run.font.name = "Arial"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def add_bg(slide, color=LIGHT):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    spTree = slide.shapes._spTree
    sp = shape._element
    spTree.remove(sp)
    spTree.insert(2, sp)


def add_top_bar(slide):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()


def build_pptx():
    global prs
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    layout = prs.slide_layouts[6]
    total = len(SLIDES)

    for i, spec in enumerate(SLIDES, 1):
        slide = prs.slides.add_slide(layout)
        add_bg(slide, WHITE if spec.get("hero") else LIGHT)
        add_top_bar(slide)

        title = slide.shapes.add_textbox(Inches(0.6), Inches(0.32), Inches(12.1), Inches(0.7))
        tr = title.text_frame.paragraphs[0].add_run()
        tr.text = spec["title"]
        set_run(tr, size=32 if spec.get("hero") else 26, bold=True, color=NAVY)

        has_img = bool(spec.get("image")) and (CH / spec["image"]).exists()
        width = Inches(5.9) if has_img else Inches(12.0)
        top = Inches(1.8) if spec.get("hero") else Inches(1.15)
        body = slide.shapes.add_textbox(Inches(0.6), top, width, Inches(5.4))
        tf = body.text_frame
        tf.word_wrap = True
        first = True
        for text in spec["lines"]:
            text = text.strip()
            if not text:
                continue
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.space_after = Pt(12)
            run = p.add_run()
            run.text = text
            set_run(run, size=17 if has_img else 18, color=DARK)

        if has_img:
            slide.shapes.add_picture(str(CH / spec["image"]), Inches(6.7), Inches(1.15), width=Inches(6.1))

        foot = slide.shapes.add_textbox(Inches(0.6), Inches(7.1), Inches(12.1), Inches(0.28))
        fr = foot.text_frame.paragraphs[0].add_run()
        fr.text = f"Invisible Primes  ·  {i}/{total}"
        set_run(fr, size=10, color=GRAY)

    prs.save(PPTX)
    print("Wrote", PPTX, "slides", total)


def build_pdf():
    styles = getSampleStyleSheet()
    h = ParagraphStyle("h", parent=styles["Heading1"], fontSize=14, textColor=HexColor("#1d355c"), spaceAfter=8)
    b = ParagraphStyle("b", parent=styles["Normal"], fontSize=10, leading=14, spaceAfter=6)
    doc = SimpleDocTemplate(
        str(PDF),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    story = [
        Paragraph("Invisible Primes — Presentation PDF", h),
        Paragraph("Use this if Keynote will not open the PowerPoint file.", b),
        Spacer(1, 8),
    ]
    for spec in SLIDES:
        block = [Paragraph(spec["title"], h)]
        for t in spec["lines"]:
            block.append(Paragraph(t, b))
        if spec.get("image") and (CH / spec["image"]).exists():
            block.append(Spacer(1, 4))
            block.append(Image(str(CH / spec["image"]), width=6.4 * inch, height=2.7 * inch, kind="proportional"))
        story.append(KeepTogether(block))
        story.append(Spacer(1, 8))
    doc.build(story)
    print("Wrote", PDF)


if __name__ == "__main__":
    build_pptx()
    build_pdf()
    import zipfile

    with zipfile.ZipFile(PPTX) as z:
        print("pptx zip:", z.testzip() or "OK")
