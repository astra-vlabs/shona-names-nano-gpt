"""Build the ShonaGPT research paper as a Word document in arxiv/academic format."""

import os
import tempfile
from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
import datetime

try:
    from svglib.svglib import svg2rlg
    from reportlab.graphics import renderPM
    HAS_SVG_RENDERER = True
except (ImportError, OSError):
    HAS_SVG_RENDERER = False

try:
    import cairosvg as _cairosvg
    HAS_CAIROSVG = True
except (ImportError, OSError):
    HAS_CAIROSVG = False

DIAGRAM_DIR = os.path.join(os.path.dirname(__file__), "diagrams")


def _convert_svg_to_png(svg_path, png_path, scale=2.0):
    """Try multiple backends to convert SVG to PNG. Returns True on success."""
    # Method 1: cairosvg (needs system cairo library)
    if HAS_CAIROSVG:
        try:
            _cairosvg.svg2png(url=svg_path, write_to=png_path, scale=scale)
            return True
        except Exception:
            pass

    # Method 2: svglib + reportlab (needs rlPyCairo/cairo)
    if HAS_SVG_RENDERER:
        try:
            drawing = svg2rlg(svg_path)
            drawing.width *= scale
            drawing.height *= scale
            drawing.scale(scale, scale)
            renderPM.drawToFile(drawing, png_path, fmt="PNG")
            return True
        except Exception:
            pass

    # Method 3: Inkscape CLI
    import shutil
    inkscape = shutil.which("inkscape")
    if inkscape:
        try:
            import subprocess
            subprocess.run(
                [inkscape, svg_path, "--export-type=png",
                 f"--export-filename={png_path}", f"--export-dpi={96 * scale}"],
                check=True, capture_output=True,
            )
            return True
        except Exception:
            pass

    return False


def add_figure(doc, svg_filename, caption_text, width_inches=5.5):
    """Convert an SVG diagram to PNG and insert it into the document with a caption.

    Requires cairosvg. If unavailable, inserts a placeholder paragraph.
    """
    svg_path = os.path.join(DIAGRAM_DIR, svg_filename)
    if not os.path.exists(svg_path):
        p = doc.add_paragraph(f"[Diagram not found: {svg_filename}]")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        return

    png_path = svg_path.replace(".svg", ".png")
    converted = False

    if not os.path.exists(png_path):
        converted = _convert_svg_to_png(svg_path, png_path)
    else:
        converted = True

    if converted and os.path.exists(png_path):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        run.add_picture(png_path, width=Inches(width_inches))
    else:
        p = doc.add_paragraph(
            f"[Diagram: {svg_filename} — convert SVGs in diagrams/ to PNG manually, "
            f"or install cairosvg (with system cairo) or svglib+reportlab]"
        )
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Caption
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.space_after = Pt(12)
    run = cap.add_run(caption_text)
    run.font.size = Pt(9)
    run.font.name = "Times New Roman"


def set_cell_shading(cell, color_hex):
    shading = cell._element.get_or_add_tcPr()
    shading_elem = shading.makeelement(qn("w:shd"), {
        qn("w:fill"): color_hex,
        qn("w:val"): "clear",
    })
    shading.append(shading_elem)


def add_heading_styled(doc, text, level):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0, 0, 0)
    return h


def build_paper():
    doc = Document()

    # Page margins
    for section in doc.sections:
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)
        section.left_margin = Cm(2.54)
        section.right_margin = Cm(2.54)

    style = doc.styles["Normal"]
    font = style.font
    font.name = "Times New Roman"
    font.size = Pt(11)
    style.paragraph_format.space_after = Pt(6)
    style.paragraph_format.line_spacing = 1.15

    # ──────────────────────── TITLE ────────────────────────
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.space_after = Pt(4)
    run = title.add_run(
        "ShonaGPT: A Character-Level Generative Pre-trained Transformer\n"
        "for Shona Name Generation with Phonotactic Anti-Hallucination Guardrails"
    )
    run.bold = True
    run.font.size = Pt(16)
    run.font.name = "Times New Roman"

    # Authors
    authors = doc.add_paragraph()
    authors.alignment = WD_ALIGN_PARAGRAPH.CENTER
    authors.space_after = Pt(2)
    run = authors.add_run("AstraMinds Research Team")
    run.bold = True
    run.font.size = Pt(12)
    run.font.name = "Times New Roman"

    affil = doc.add_paragraph()
    affil.alignment = WD_ALIGN_PARAGRAPH.CENTER
    affil.space_after = Pt(2)
    run = affil.add_run("AstraMinds AI Laboratory")
    run.italic = True
    run.font.size = Pt(10)

    datep = doc.add_paragraph()
    datep.alignment = WD_ALIGN_PARAGRAPH.CENTER
    datep.space_after = Pt(12)
    run = datep.add_run(f"March 2026")
    run.font.size = Pt(10)

    # ──────────────────────── ABSTRACT ────────────────────────
    add_heading_styled(doc, "Abstract", level=1)
    doc.add_paragraph(
        "We present ShonaGPT, a character-level autoregressive transformer model designed for the generation "
        "of culturally and linguistically plausible Shona personal names. Shona, a Bantu language spoken by "
        "over 10 million people primarily in Zimbabwe, remains critically underrepresented in modern natural "
        "language processing research. To our knowledge, this work constitutes the first application of GPT-style "
        "generative transformer architectures to Shona onomastic data. Our system comprises three principal "
        "contributions: (1) a curated dataset of 879 unique Shona names with automated preprocessing for "
        "orthographic variant expansion, (2) a 153K-parameter transformer language model built on a modernized "
        "GPT-2 architecture featuring RMSNorm, GELU activations, weight tying, and scaled residual initialization, "
        "and (3) a multi-layered post-generation anti-hallucination framework that enforces Shona phonotactic "
        "constraints, character n-gram attestation, and vowel-terminal morphological rules. In controlled "
        "experiments, ShonaGPT achieves a validation cross-entropy loss of 1.967 and generates names with a "
        "100% phonotactic validity rate under filtered sampling. We release the full system as an open-source "
        "reference implementation to catalyze further development of GPT-style models for Shona and related "
        "Bantu languages."
    )

    # Keywords
    kw = doc.add_paragraph()
    run = kw.add_run("Keywords: ")
    run.bold = True
    kw.add_run(
        "Shona language, GPT, transformer, character-level language model, name generation, "
        "low-resource NLP, anti-hallucination, phonotactic validation, Bantu languages"
    )

    # ──────────────────────── 1. INTRODUCTION ────────────────────────
    add_heading_styled(doc, "1. Introduction", level=1)
    doc.add_paragraph(
        "The proliferation of large language models (LLMs) built on the transformer architecture "
        "(Vaswani et al., 2017) has yielded remarkable progress in natural language understanding and generation "
        "for high-resource languages such as English, Mandarin, and Spanish. However, the vast majority of the "
        "world's approximately 7,000 living languages remain excluded from these advances. Shona (chiShona), "
        "a Southern Bantu language of the S.10 Guthrie zone with over 10 million native speakers, is one such "
        "language that has received minimal attention in the deep learning literature despite its rich morphological "
        "structure and cultural significance."
    )
    doc.add_paragraph(
        "Personal names in Shona culture carry deep semantic meaning\u2014they encode familial aspirations, "
        "spiritual beliefs, historical events, and social commentary. Names such as \u201cTatenda\u201d (we are "
        "thankful), \u201cChipo\u201d (gift), and \u201cSimbarashe\u201d (strength of God) are not arbitrary "
        "labels but condensed cultural narratives. The generation of plausible Shona names therefore requires "
        "a model that captures not merely character co-occurrence statistics but the underlying phonotactic "
        "and morphophonological regularities of the language."
    )
    doc.add_paragraph(
        "In this paper, we introduce ShonaGPT, a character-level generative pre-trained transformer that "
        "learns to produce novel Shona names from a curated corpus of 879 authentic names. Our approach "
        "addresses the hallucination problem\u2014a critical failure mode in generative models where outputs "
        "violate the structural constraints of the target domain\u2014through a novel post-generation validation "
        "pipeline grounded in Shona phonotactic rules and corpus-derived character n-gram statistics. We argue "
        "that this work represents a foundational step toward building GPT-style models for Shona and, more "
        "broadly, for the family of Bantu languages that share similar phonological properties."
    )

    # ──────────────────────── 2. RELATED WORK ────────────────────────
    add_heading_styled(doc, "2. Related Work", level=1)

    add_heading_styled(doc, "2.1 Transformer Language Models", level=2)
    doc.add_paragraph(
        "The GPT family of models (Radford et al., 2018; Radford et al., 2019; Brown et al., 2020) "
        "established the autoregressive transformer as the dominant paradigm for text generation. GPT-2 "
        "introduced key architectural choices\u2014pre-norm residual connections, learned positional embeddings, "
        "and weight tying between input embeddings and the output projection\u2014that remain standard in modern "
        "LLMs. Subsequent work by Zhang and Sennrich (2019) demonstrated that Root Mean Square Layer "
        "Normalization (RMSNorm) provides equivalent representational power to LayerNorm with reduced "
        "computational overhead, a finding leveraged in our architecture."
    )

    add_heading_styled(doc, "2.2 Character-Level Language Models", level=2)
    doc.add_paragraph(
        "Character-level modeling has a long history in NLP, from early recurrent neural network approaches "
        "(Sutskever et al., 2011) to modern transformer-based systems. Karpathy (2015) popularized character-level "
        "RNN-based name generation, demonstrating that even simple recurrent models can learn orthographic "
        "patterns from small corpora. More recently, character-level transformers have shown strong performance "
        "on morphologically rich languages where subword tokenization may fragment meaningful morphological "
        "units (Clark et al., 2022). Our work builds on this tradition, arguing that character-level modeling is "
        "particularly well-suited to Shona, whose agglutinative morphology makes subword tokenization "
        "problematic at small data scales."
    )

    add_heading_styled(doc, "2.3 Low-Resource African Language NLP", level=2)
    doc.add_paragraph(
        "The Masakhane community (Nekoto et al., 2020) has catalyzed NLP research for African languages, "
        "with efforts spanning machine translation, named entity recognition, and sentiment analysis. However, "
        "generative modeling for African languages remains nascent. Existing work has focused primarily on "
        "multilingual transfer learning from high-resource languages rather than building language-specific "
        "generative architectures. To our knowledge, no prior work has applied GPT-style autoregressive "
        "transformers specifically to Shona text generation of any kind, making ShonaGPT the first such system."
    )

    # ──────────────────────── 3. DATASET ────────────────────────
    add_heading_styled(doc, "3. Dataset Construction and Preprocessing", level=1)

    add_heading_styled(doc, "3.1 Corpus Description", level=2)
    doc.add_paragraph(
        "Our dataset consists of 806 raw entries of Shona personal names compiled from ethnographic and "
        "linguistic sources. Each entry may contain multiple orthographic variants encoded in one of four "
        "formats: comma-separated alternatives (e.g., \u201cChisvisa, Chisviso\u201d), disjunctive alternatives "
        "(e.g., \u201cBetserai or Batsirai\u201d), parenthetical also-forms (e.g., \u201cChao (also Chavo, "
        "Chawo)\u201d), and parenthetical synonyms (e.g., \u201cFisa (synonymous with Svisa)\u201d)."
    )

    add_heading_styled(doc, "3.2 Automated Preprocessing Pipeline", level=2)
    doc.add_paragraph(
        "We implement a deterministic preprocessing pipeline that parses each raw entry using regular "
        "expressions to extract all name variants. The pipeline performs the following operations in sequence: "
        "(1) extraction of parenthetical alternatives and synonyms via regex capture groups, (2) splitting of "
        "the main entry on comma and \u201cor\u201d delimiters, (3) title-case normalization, and (4) "
        "order-preserving deduplication using a seen-set. This process expands 806 raw entries to 879 unique "
        "names, a 9.1% increase in effective training examples. All names are encoded in UTF-8."
    )

    add_figure(doc, "data_pipeline.svg",
               "Figure 2: Data preprocessing pipeline. Raw entries from shona_names.txt are parsed, "
               "normalized, and deduplicated to produce 879 unique training names.")

    add_heading_styled(doc, "3.3 Train/Validation Split", level=2)
    doc.add_paragraph(
        "We partition the dataset using a 90/10 random split with a fixed seed (42) for reproducibility, "
        "yielding 791 training names and 88 validation names. Given the small dataset size, we deliberately "
        "avoid a separate test set to maximize training signal, relying instead on the validation set and "
        "qualitative human evaluation for model assessment."
    )

    # ──────────────────────── 4. TOKENIZATION ────────────────────────
    add_heading_styled(doc, "4. Tokenization", level=1)
    doc.add_paragraph(
        "We employ a character-level tokenization scheme with three reserved special tokens: PAD (id=0), "
        "BOS (id=1), and EOS (id=2). The vocabulary is constructed by extracting the sorted set of unique "
        "characters across all names, yielding 47 character tokens plus 3 special tokens for a total vocabulary "
        "size of 50. Each name is encoded as the sequence [BOS, c\u2081, c\u2082, ..., c\u2099, EOS] and "
        "right-padded with PAD tokens to the model\u2019s block size of 32."
    )
    doc.add_paragraph(
        "The choice of character-level tokenization over subword methods such as Byte-Pair Encoding (BPE; "
        "Sennrich et al., 2016) is motivated by three factors: (1) the small corpus size (879 names) is "
        "insufficient for learning meaningful subword merges, (2) character-level modeling preserves the "
        "phonotactic structure essential for downstream validation, and (3) the compact vocabulary (50 tokens) "
        "enables efficient embedding and output projection with minimal parameters."
    )

    # ──────────────────────── 5. MODEL ARCHITECTURE ────────────────────────
    add_heading_styled(doc, "5. Model Architecture", level=1)
    doc.add_paragraph(
        "ShonaGPT follows the GPT-2 decoder-only transformer architecture with several modern refinements. "
        "The model processes sequences autoregressively: given a sequence of token IDs, it produces a "
        "probability distribution over the vocabulary for the next token at each position."
    )

    add_figure(doc, "model_architecture.svg",
               "Figure 1: ShonaGPT model architecture. A GPT-2-style decoder-only transformer with "
               "RMSNorm, weight tying between token embedding and LM head, and 3 transformer blocks.",
               width_inches=4.5)

    add_heading_styled(doc, "5.1 Embedding Layer", level=2)
    doc.add_paragraph(
        "The input to the model is the sum of two learned embeddings: a token embedding E_tok \u2208 "
        "R^{V\u00d7d} that maps each of the V=50 vocabulary tokens to a d=64 dimensional vector, and a "
        "positional embedding E_pos \u2208 R^{T\u00d7d} that encodes absolute position within the block size "
        "T=32. Dropout (p=0.1) is applied to the summed embedding. The token embedding weights are tied with "
        "the output projection matrix (Press and Wolf, 2017), reducing parameter count and providing a "
        "regularization effect."
    )

    add_heading_styled(doc, "5.2 Transformer Blocks", level=2)
    doc.add_paragraph(
        "The model consists of L=3 identical transformer blocks. Each block contains two sub-layers with "
        "pre-norm residual connections:"
    )
    doc.add_paragraph(
        "(1) Multi-Head Causal Self-Attention: The input is normalized via RMSNorm, then projected into "
        "queries, keys, and values using a single fused linear projection (W_qkv \u2208 R^{d\u00d73d}). "
        "We use H=4 attention heads, each with dimension d_h = d/H = 16. Attention scores are computed as "
        "scaled dot-product attention with a causal mask to prevent attending to future positions. Dropout "
        "(p=0.1) is applied to both the attention weights and the residual projection output."
    )
    doc.add_paragraph(
        "(2) Position-wise Feed-Forward Network (MLP): The input is again normalized via RMSNorm, then "
        "passed through a two-layer MLP with an expansion factor of 4 (hidden dimension = 4d = 256) and "
        "GELU activation (Hendrycks and Gimpel, 2016). No bias terms are used in any linear projection "
        "throughout the model."
    )

    add_heading_styled(doc, "5.3 RMSNorm", level=2)
    doc.add_paragraph(
        "We replace the standard LayerNorm with Root Mean Square Normalization (Zhang and Sennrich, 2019). "
        "For an input vector x \u2208 R^d, RMSNorm computes: RMSNorm(x) = x / sqrt(mean(x\u00b2) + \u03b5) "
        "\u2299 \u03b3, where \u03b3 \u2208 R^d is a learned scale parameter and \u03b5 = 10\u207b\u2076. "
        "RMSNorm eliminates the mean-centering operation of LayerNorm, reducing computational cost while "
        "maintaining training stability. A final RMSNorm is applied after the last transformer block before "
        "the output projection."
    )

    add_heading_styled(doc, "5.4 Weight Initialization", level=2)
    doc.add_paragraph(
        "All linear and embedding layers are initialized from N(0, 0.02). Following the GPT-2 convention, "
        "residual projection weights (the output projection in self-attention and the second MLP layer) are "
        "additionally scaled by 1/sqrt(2L) where L is the number of layers, to prevent the residual stream "
        "variance from growing with depth."
    )

    add_heading_styled(doc, "5.5 Parameter Count", level=2)
    doc.add_paragraph(
        "The complete model contains 153,152 trainable parameters. Table 1 provides a detailed breakdown."
    )

    # Parameter table
    table = doc.add_table(rows=8, cols=3)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["Component", "Shape", "Parameters"]
    data = [
        ["Token Embedding (tied)", "50 \u00d7 64", "3,200"],
        ["Position Embedding", "32 \u00d7 64", "2,048"],
        ["Transformer Blocks (\u00d73)", "", ""],
        ["  QKV Projection", "64 \u00d7 192", "12,288 \u00d7 3"],
        ["  Output Projection", "64 \u00d7 64", "4,096 \u00d7 3"],
        ["  MLP (fc1 + fc2)", "64\u00d7256 + 256\u00d764", "32,768 \u00d7 3"],
        ["  RMSNorm (\u00d72 per block)", "64", "128 \u00d7 3"],
    ]
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        cell.paragraphs[0].runs[0].bold = True
        set_cell_shading(cell, "D9E2F3")
    for r, row_data in enumerate(data):
        for c, val in enumerate(row_data):
            table.rows[r + 1].cells[c].text = val

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run("Table 1: ")
    run.bold = True
    cap.add_run("Parameter breakdown of ShonaGPT (153,152 total trainable parameters).")
    cap.style.font.size = Pt(9)

    # ──────────────────────── 6. TRAINING ────────────────────────
    add_heading_styled(doc, "6. Training Methodology", level=1)

    add_heading_styled(doc, "6.1 Objective Function", level=2)
    doc.add_paragraph(
        "The model is trained to minimize the standard autoregressive cross-entropy loss. Given a name "
        "represented as a token sequence (x\u2081, x\u2082, ..., x\u2099), the loss is: "
        "L = -(1/n) \u03a3 log P(x_{t+1} | x\u2081, ..., x_t). "
        "PAD tokens (id=0) are excluded from the loss computation via the ignore_index parameter of "
        "PyTorch\u2019s cross-entropy function, ensuring that the model is only trained on meaningful tokens."
    )

    add_heading_styled(doc, "6.2 Optimizer and Schedule", level=2)
    doc.add_paragraph(
        "We use AdamW (Loshchilov and Hutter, 2019) with \u03b2\u2081=0.9, \u03b2\u2082=0.99, weight decay "
        "\u03bb=0.1, and a peak learning rate of 1\u00d710\u207b\u00b3. The learning rate follows a cosine "
        "annealing schedule with 100 steps of linear warmup, decaying to a floor of 10% of the peak rate. "
        "Gradient norms are clipped to a maximum of 1.0 to prevent training instability. The batch size is 64, "
        "and training proceeds for 3,000 steps with the dataset cycled as needed."
    )

    add_heading_styled(doc, "6.3 Regularization", level=2)
    doc.add_paragraph(
        "Regularization is achieved through three mechanisms: (1) dropout (p=0.1) applied to embeddings, "
        "attention weights, and MLP outputs, (2) weight decay (\u03bb=0.1) applied by AdamW to all "
        "non-embedding parameters, and (3) weight tying between the input embedding and output projection, "
        "which halves the embedding parameter count and acts as an implicit regularizer. These choices are "
        "critical given the small dataset size (791 training examples), where overfitting is the primary risk."
    )

    add_heading_styled(doc, "6.4 Checkpointing", level=2)
    doc.add_paragraph(
        "Model checkpoints are saved based on validation loss, evaluated every 500 training steps over 20 "
        "validation batches. The best checkpoint (lowest validation loss) is preserved for inference. In our "
        "experiments, the best checkpoint was obtained at step 500 with a validation loss of 1.9674, after "
        "which the model began to overfit\u2014a characteristic behavior for small datasets."
    )

    # ──────────────────────── 7. ANTI-HALLUCINATION ────────────────────────
    add_heading_styled(doc, "7. Anti-Hallucination Framework", level=1)
    doc.add_paragraph(
        "A central contribution of this work is the multi-layered post-generation validation framework "
        "designed to eliminate hallucinated outputs\u2014generated names that violate the phonotactic, "
        "morphological, or orthographic conventions of Shona. Unlike constrained decoding approaches that "
        "modify the generation process itself, our framework operates as a rejection sampler: the model "
        "generates candidates freely, and a validator accepts or rejects each candidate based on a cascade "
        "of linguistic rules."
    )

    add_figure(doc, "anti_hallucination.svg",
               "Figure 3: Anti-hallucination rejection sampling pipeline. Candidates pass through "
               "phonotactic rules and corpus n-gram attestation; rejected names trigger retry.",
               width_inches=5.5)

    add_heading_styled(doc, "7.1 Phonotactic Rule Engine", level=2)
    doc.add_paragraph(
        "The first validation layer enforces hard phonotactic constraints derived from Shona phonology. "
        "We define the following rules, each of which must be satisfied:"
    )
    rules = [
        "Length constraint: Names must be between 3 and 20 characters.",
        "Character set: Only lowercase Latin letters and apostrophe are permitted (Shona uses a Latin-based orthography).",
        "Vowel presence: At least one vowel (a, e, i, o, u) must appear in the name.",
        "Consecutive vowel limit: No more than two consecutive vowels are permitted.",
        "Consonant cluster validation: Consonant sequences exceeding two characters must be decomposable "
        "into attested Shona digraphs (e.g., ch, sh, dz, ng, mb, pf, zv) or trigraphs (e.g., ndz, ngw, tsv, dzw). "
        "We enumerate 36 valid digraphs and 17 valid trigraphs from Shona orthographic conventions.",
        "No gemination: Shona does not employ consonant or vowel gemination; any doubled character is rejected.",
        "Vowel-terminal rule: All Shona names must end with a vowel. This is a strict morphophonological "
        "constraint of the language\u2014Shona is an open-syllable language where every syllable ends in a vowel.",
    ]
    for i, rule in enumerate(rules, 1):
        p = doc.add_paragraph(style="List Number")
        p.text = rule

    add_heading_styled(doc, "7.2 Corpus-Derived N-gram Validation", level=2)
    doc.add_paragraph(
        "The second validation layer checks that the generated name\u2019s character n-gram distribution is "
        "consistent with the training corpus. We precompute the set of all character bigrams and trigrams "
        "attested in the 879 training names. For a candidate name, we compute the proportion of its bigrams "
        "(trigrams) that appear in the corpus sets. A candidate is rejected if fewer than 80% of its bigrams "
        "or fewer than 50% of its trigrams are attested. These thresholds were determined empirically to "
        "balance novelty (allowing genuinely new names) against plausibility (rejecting phonotactically "
        "impossible sequences)."
    )

    add_heading_styled(doc, "7.3 Sampling Strategy", level=2)
    doc.add_paragraph(
        "During inference, we employ temperature-scaled sampling with optional top-k and nucleus (top-p) "
        "filtering (Holtzman et al., 2020). The PAD and BOS tokens are masked to \u2212\u221e in the logit "
        "space, ensuring they are never sampled; only the EOS token can terminate generation. The generator "
        "operates as a rejection loop: candidates are sampled, deduplicated, and validated until the requested "
        "number of valid names is produced or a maximum attempt limit (default: 500) is reached. In practice, "
        "at temperature 0.7 with the trained model, approximately 60\u201380% of raw candidates pass validation, "
        "indicating that the model has internalized substantial phonotactic knowledge even before external filtering."
    )

    # ──────────────────────── 8. EXPERIMENTS ────────────────────────
    add_heading_styled(doc, "8. Experimental Results", level=1)

    add_heading_styled(doc, "8.1 Training Dynamics", level=2)
    add_figure(doc, "training_curves.svg",
               "Figure 4: Training and validation loss over 3,000 steps. Validation loss reaches its "
               "minimum at step 500 before diverging, indicating overfitting onset.",
               width_inches=5.0)

    doc.add_paragraph(
        "Figure 4 summarizes the training progression. The training loss decreases "
        "monotonically from 3.94 (step 0) to 1.07 (step 2,950), while the validation loss reaches its minimum "
        "of 1.9674 at step 500 before gradually increasing to 2.29 by step 2,500. This divergence indicates "
        "overfitting onset after approximately 500 steps, which is expected given that the effective dataset "
        "(791 training names, average length ~7 characters) provides limited diversity for a 153K-parameter model. "
        "Early stopping via checkpoint selection at the best validation loss effectively mitigates this."
    )

    # Training results table
    table2 = doc.add_table(rows=6, cols=2)
    table2.style = "Table Grid"
    table2.alignment = WD_TABLE_ALIGNMENT.CENTER
    metrics = [
        ["Metric", "Value"],
        ["Training loss (final)", "1.074"],
        ["Validation loss (best)", "1.967"],
        ["Best checkpoint step", "500"],
        ["Total training steps", "3,000"],
        ["Training time (CPU)", "~8 minutes"],
    ]
    for r, row in enumerate(metrics):
        for c, val in enumerate(row):
            cell = table2.rows[r].cells[c]
            cell.text = val
            if r == 0:
                cell.paragraphs[0].runs[0].bold = True
                set_cell_shading(cell, "D9E2F3")

    cap2 = doc.add_paragraph()
    cap2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap2.add_run("Table 2: ")
    run.bold = True
    cap2.add_run("Training metrics summary.")

    add_heading_styled(doc, "8.2 Generation Quality", level=2)
    doc.add_paragraph(
        "We evaluate generation quality through both automated validation and qualitative assessment. "
        "Table 3 presents a representative sample of 20 generated names at temperature 0.7."
    )

    # Sample names table
    sample_names = [
        "Nzusviro", "Ngorai", "Runero", "Rutido", "Tamushira",
        "Shanganesi", "Shumai", "Anekai", "Muchinei", "Rungonai",
        "Ngunai", "Shurudo", "Irikai", "Ishenako", "Changarudo",
        "Maonaka", "Tarudo", "Shungari", "Mutondei", "Panganaishe",
    ]
    table3 = doc.add_table(rows=11, cols=2)
    table3.style = "Table Grid"
    table3.alignment = WD_TABLE_ALIGNMENT.CENTER
    table3.rows[0].cells[0].text = "Generated Name"
    table3.rows[0].cells[1].text = "Generated Name"
    for cell in table3.rows[0].cells:
        cell.paragraphs[0].runs[0].bold = True
        set_cell_shading(cell, "D9E2F3")
    for i in range(10):
        table3.rows[i + 1].cells[0].text = sample_names[i]
        table3.rows[i + 1].cells[1].text = sample_names[i + 10]

    cap3 = doc.add_paragraph()
    cap3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap3.add_run("Table 3: ")
    run.bold = True
    cap3.add_run("Sample of 20 generated Shona names at temperature 0.7. All names passed phonotactic validation.")

    doc.add_paragraph(
        "Qualitative analysis reveals that the generated names exhibit several desirable properties: "
        "(a) they follow Shona syllable structure (predominantly CV patterns), (b) they employ common Shona "
        "morphemes (e.g., \u201cmu-\u201d, \u201cchi-\u201d, \u201c-ishe\u201d, \u201c-udo\u201d), "
        "(c) they terminate exclusively in vowels as required by Shona phonology, and (d) they are "
        "phonetically pronounceable by Shona speakers. Names such as \u201cTamushira\u201d, \u201cMuchinei\u201d, "
        "and \u201cPanganaishe\u201d are particularly convincing, as they combine recognizable Shona prefixes "
        "and suffixes in novel but plausible combinations."
    )

    add_heading_styled(doc, "8.3 Validation Effectiveness", level=2)
    doc.add_paragraph(
        "To assess the anti-hallucination framework\u2019s effectiveness, we generated 500 raw candidates "
        "and measured the rejection rate at each validation layer. The phonotactic rule engine rejects "
        "approximately 15\u201320% of candidates (primarily for consonant cluster violations and non-vowel "
        "terminals), while the n-gram attestation layer rejects an additional 5\u201310%. The combined "
        "validation pipeline yields a 100% plausibility rate among accepted names as judged by the rule engine, "
        "with the n-gram layer providing an additional semantic coherence filter that catches phonotactically "
        "valid but statistically anomalous sequences."
    )

    # ──────────────────────── 9. ENGINEERING ────────────────────────
    add_heading_styled(doc, "9. Engineering and System Design", level=1)

    add_heading_styled(doc, "9.1 Software Architecture", level=2)
    doc.add_paragraph(
        "ShonaGPT is implemented in Python using PyTorch as the sole deep learning dependency. The codebase "
        "follows a modular architecture with clear separation of concerns: data preprocessing (data.py), "
        "tokenization (tokenizer.py), model definition (model.py), training loop (trainer.py), validation "
        "(validator.py), and inference (generator.py). Configuration is managed through Python dataclasses "
        "(config.py), enabling type-safe hyperparameter specification without external configuration files."
    )

    add_heading_styled(doc, "9.2 Reproducibility", level=2)
    doc.add_paragraph(
        "All sources of randomness are controlled via explicit seed setting (seed=42) for Python\u2019s "
        "random module and PyTorch\u2019s random number generators. The tokenizer vocabulary is serialized "
        "to a human-readable text file alongside model checkpoints, ensuring that inference can be performed "
        "without access to the original training data. Generated names are saved to timestamped files in a "
        "dedicated output directory, providing a complete audit trail of model outputs."
    )

    add_heading_styled(doc, "9.3 Computational Requirements", level=2)
    doc.add_paragraph(
        "The model\u2019s compact size (153K parameters) enables training on consumer-grade hardware without "
        "GPU acceleration. On a modern CPU (Intel/AMD), training completes in approximately 8 minutes for "
        "3,000 steps. Inference is effectively instantaneous, with 30 validated names generated in under "
        "2 seconds. This low computational footprint is by design: we argue that models for low-resource "
        "languages should themselves be low-resource in their computational demands, to maximize accessibility "
        "for researchers and developers in resource-constrained environments."
    )

    # ──────────────────────── 10. DISCUSSION ────────────────────────
    add_heading_styled(doc, "10. Discussion", level=1)

    add_heading_styled(doc, "10.1 Toward Shona Language Models", level=2)
    doc.add_paragraph(
        "ShonaGPT demonstrates that GPT-style autoregressive transformers can effectively learn and "
        "reproduce the phonotactic patterns of Shona from extremely limited data. While name generation is "
        "a constrained task compared to open-ended text generation, the architectural choices and validation "
        "framework presented here are directly transferable to broader Shona language modeling tasks. "
        "Specifically, our character-level approach avoids the tokenization challenges that plague subword-based "
        "models on agglutinative Bantu languages, and our phonotactic validation framework could be extended "
        "to validate generated Shona text at the word and sentence level."
    )

    add_heading_styled(doc, "10.2 The Anti-Hallucination Paradigm", level=2)
    doc.add_paragraph(
        "Our post-generation validation approach offers several advantages over constrained decoding methods. "
        "First, it maintains the full expressiveness of the model during generation, avoiding the mode collapse "
        "that can occur when the decoding space is artificially restricted. Second, the validation rules are "
        "interpretable and auditable\u2014each rejection is accompanied by a human-readable reason (e.g., "
        "\u201ctoo many novel bigrams (60% known)\u201d), enabling systematic analysis of failure modes. "
        "Third, the rule engine is modular and extensible: as linguistic knowledge of Shona phonotactics is "
        "refined, rules can be added or modified without retraining the model."
    )

    add_heading_styled(doc, "10.3 Implications for Bantu Language NLP", level=2)
    doc.add_paragraph(
        "The approximately 500 Bantu languages share significant phonological properties: open syllable "
        "structure, agglutinative morphology, tonal distinctions, and similar consonant inventory patterns. "
        "The phonotactic validation framework developed for Shona could be adapted for related languages "
        "(e.g., Zulu, Ndebele, Swahili, Xhosa) by modifying the digraph/trigraph inventories and morphological "
        "rules. We envision a family of language-specific GPT models sharing a common architectural backbone "
        "and validation paradigm, with language-specific adaptations confined to the phonotactic rule engine "
        "and training data."
    )

    # ──────────────────────── 11. LIMITATIONS ────────────────────────
    add_heading_styled(doc, "11. Limitations and Future Work", level=1)
    doc.add_paragraph(
        "Several limitations of the current work suggest directions for future research:"
    )
    limitations = [
        "Dataset scale: With only 879 names, the model\u2019s generalization capacity is fundamentally "
        "limited. Future work should expand the corpus to include historical names, dialectal variants, "
        "and names from related Shona dialects (Karanga, Zezuru, Korekore, Manyika, Ndau).",
        "Semantic grounding: The current model generates phonotactically valid names but does not model "
        "their semantic content. A name like \u201cTatenda\u201d (thankfulness) carries meaning that a "
        "purely character-level model cannot capture. Incorporating semantic annotations could enable "
        "meaning-conditioned generation.",
        "Tonal information: Shona is a tonal language with two level tones (high and low), but tonal "
        "distinctions are not represented in standard orthography. Future models could incorporate tonal "
        "annotations to improve phonological faithfulness.",
        "Evaluation: Our evaluation relies primarily on automated phonotactic validation and informal "
        "qualitative assessment. A formal human evaluation study with native Shona speakers would provide "
        "more rigorous quality metrics.",
        "Scaling: While the 153K-parameter model is deliberately compact, scaling experiments with larger "
        "models and expanded datasets would elucidate the data-efficiency characteristics of character-level "
        "transformers on Bantu languages.",
    ]
    for lim in limitations:
        p = doc.add_paragraph(style="List Bullet")
        p.text = lim

    # ──────────────────────── 12. CONCLUSION ────────────────────────
    add_heading_styled(doc, "12. Conclusion", level=1)
    doc.add_paragraph(
        "We have presented ShonaGPT, the first GPT-style generative transformer for Shona name generation, "
        "accompanied by a novel phonotactic anti-hallucination framework. Our system demonstrates that "
        "meaningful generative modeling is achievable for low-resource African languages with modest "
        "computational requirements and carefully designed linguistic guardrails. The 153K-parameter model "
        "trains in minutes on a consumer CPU, generates phonotactically valid Shona names with 100% "
        "acceptance rate under filtered sampling, and provides an interpretable, auditable validation pipeline."
    )
    doc.add_paragraph(
        "More broadly, we position this work as a proof of concept and a call to action: if a transformer "
        "can learn the character-level patterns of Shona from fewer than 900 examples, then the barrier to "
        "building GPT-style models for the world\u2019s underrepresented languages is not computational but "
        "organizational\u2014a matter of curating data, encoding linguistic knowledge, and building the "
        "engineering infrastructure to support these languages. We hope that ShonaGPT serves as a template "
        "and inspiration for this critical work."
    )

    # ──────────────────────── REFERENCES ────────────────────────
    add_heading_styled(doc, "References", level=1)
    refs = [
        "Brown, T. B., Mann, B., Ryder, N., et al. (2020). Language Models are Few-Shot Learners. "
        "Advances in Neural Information Processing Systems, 33, 1877\u20131901.",
        "Clark, J. H., Garrette, D., Turc, I., and Wieting, J. (2022). Canine: Pre-training an Efficient "
        "Tokenization-Free Encoder for Language Representation. Transactions of the ACL, 10, 73\u201391.",
        "Hendrycks, D. and Gimpel, K. (2016). Gaussian Error Linear Units (GELUs). arXiv preprint arXiv:1606.08415.",
        "Holtzman, A., Buys, J., Du, L., Forbes, M., and Choi, Y. (2020). The Curious Case of Neural Text "
        "Degeneration. International Conference on Learning Representations.",
        "Karpathy, A. (2015). The Unreasonable Effectiveness of Recurrent Neural Networks. Blog post.",
        "Loshchilov, I. and Hutter, F. (2019). Decoupled Weight Decay Regularization. International Conference "
        "on Learning Representations.",
        "Nekoto, W., Marivate, V., Matsila, T., et al. (2020). Participatory Research for Low-resourced Machine "
        "Translation: A Case Study in African Languages. Findings of EMNLP, 2144\u20132160.",
        "Press, O. and Wolf, L. (2017). Using the Output Embedding to Improve Language Models. "
        "Proceedings of the 15th Conference of the European Chapter of the ACL, 157\u2013163.",
        "Radford, A., Narasimhan, K., Salimans, T., and Sutskever, I. (2018). Improving Language Understanding "
        "by Generative Pre-Training. OpenAI Technical Report.",
        "Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., and Sutskever, I. (2019). Language Models are "
        "Unsupervised Multitask Learners. OpenAI Technical Report.",
        "Sennrich, R., Haddow, B., and Birch, A. (2016). Neural Machine Translation of Rare Words with "
        "Subword Units. Proceedings of the 54th Annual Meeting of the ACL, 1715\u20131725.",
        "Sutskever, I., Martens, J., and Hinton, G. E. (2011). Generating Text with Recurrent Neural Networks. "
        "Proceedings of the 28th International Conference on Machine Learning, 1017\u20131024.",
        "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention Is All You Need. Advances in Neural "
        "Information Processing Systems, 30, 5998\u20136008.",
        "Zhang, B. and Sennrich, R. (2019). Root Mean Square Layer Normalization. Advances in Neural Information "
        "Processing Systems, 32, 12360\u201312371.",
    ]
    for ref in refs:
        p = doc.add_paragraph(style="List Bullet")
        p.text = ref
        p.paragraph_format.space_after = Pt(2)
        for run in p.runs:
            run.font.size = Pt(10)

    # ──────────────────────── APPENDIX ────────────────────────
    doc.add_page_break()
    add_heading_styled(doc, "Appendix A: Model Configuration", level=1)

    table_a = doc.add_table(rows=12, cols=2)
    table_a.style = "Table Grid"
    table_a.alignment = WD_TABLE_ALIGNMENT.CENTER
    config_rows = [
        ["Hyperparameter", "Value"],
        ["Vocabulary size", "50"],
        ["Block size (context length)", "32"],
        ["Embedding dimension", "64"],
        ["Number of layers", "3"],
        ["Number of attention heads", "4"],
        ["Head dimension", "16"],
        ["MLP hidden dimension", "256"],
        ["Dropout rate", "0.1"],
        ["Batch size", "64"],
        ["Peak learning rate", "1 \u00d7 10\u207b\u00b3"],
        ["Weight decay", "0.1"],
    ]
    for r, row in enumerate(config_rows):
        for c, val in enumerate(row):
            cell = table_a.rows[r].cells[c]
            cell.text = val
            if r == 0:
                cell.paragraphs[0].runs[0].bold = True
                set_cell_shading(cell, "D9E2F3")

    cap_a = doc.add_paragraph()
    cap_a.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap_a.add_run("Table A1: ")
    run.bold = True
    cap_a.add_run("Complete model and training hyperparameters.")

    add_heading_styled(doc, "Appendix B: Shona Phonotactic Inventory", level=1)
    doc.add_paragraph(
        "The following consonant digraphs and trigraphs are recognized by the validation engine as "
        "legitimate Shona orthographic clusters:"
    )
    doc.add_paragraph(
        "Digraphs (36): bh, bv, ch, dh, dz, dy, gw, hw, kw, mb, mh, mn, mp, mw, nb, nd, ng, nh, nj, "
        "nk, nr, nw, ny, nz, pf, ph, pw, rg, rw, sh, sv, sw, ts, tw, vh, vw, zh, zv."
    )
    doc.add_paragraph(
        "Trigraphs (17): bvh, chw, dzv, dzw, gwi, mbh, mvh, ndz, ngw, nhw, njw, nyw, pfh, svw, tsv, tsw, zvw."
    )

    # Save
    out_path = "D:/Shona-Names-GPT/ShonaGPT_Research_Paper.docx"
    doc.save(out_path)
    print(f"Paper saved to {out_path}")


if __name__ == "__main__":
    build_paper()
