"""30-question comparative RAG benchmark (attention-rag-benchmark-v1) grounded in Attention Is All You Need."""

from app.schemas.models import EvalQuestionInput

DATASET_NAME = "attention-rag-benchmark-v1"
DATASET_DESCRIPTION = (
    "30-question benchmark across 10 categories (3 questions per category) grounded in "
    "'Attention Is All You Need' (Vaswani et al., 2017) with 1-based gold page citations."
)

BENCHMARK_CATEGORIES: tuple[str, ...] = (
    "Simple factual",
    "Definition-based",
    "Numerical / data extraction",
    "Section-specific",
    "Multi-section",
    "Comparative",
    "Multi-hop reasoning",
    "Context-dependent",
    "Page-specific",
    "Distributed information",
)

ATTENTION_BENCHMARK_QUESTIONS: list[EvalQuestionInput] = [
    # 1. Simple factual (3)
    EvalQuestionInput(
        question_id="q01",
        category="Simple factual",
        question="What is the title and main model architecture proposed in the paper?",
        reference_answer="The paper 'Attention Is All You Need' proposes the Transformer, a network architecture based solely on attention mechanisms without recurrence or convolutions.",
        expected_pages=[1],
    ),
    EvalQuestionInput(
        question_id="q02",
        category="Simple factual",
        question="How many identical layers are in the Transformer encoder and decoder stacks?",
        reference_answer="Both the encoder and the decoder are composed of a stack of N = 6 identical layers.",
        expected_pages=[3],
    ),
    EvalQuestionInput(
        question_id="q03",
        category="Simple factual",
        question="Which optimizer and beta hyperparameters are used to train the Transformer?",
        reference_answer="The authors use the Adam optimizer with beta_1 = 0.9, beta_2 = 0.98, and epsilon = 10^-9.",
        expected_pages=[7],
    ),
    # 2. Definition-based (3)
    EvalQuestionInput(
        question_id="q04",
        category="Definition-based",
        question="How is an attention function defined in Section 3.2?",
        reference_answer="An attention function maps a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors, and the output is computed as a weighted sum of the values using weights from a compatibility function of the query with the corresponding key.",
        expected_pages=[3, 4],
    ),
    EvalQuestionInput(
        question_id="q05",
        category="Definition-based",
        question="What is self-attention (intra-attention) as defined in the Background section?",
        reference_answer="Self-attention, sometimes called intra-attention, is an attention mechanism relating different positions of a single sequence in order to compute a representation of the sequence.",
        expected_pages=[2],
    ),
    EvalQuestionInput(
        question_id="q06",
        category="Definition-based",
        question="What are residual dropout and label smoothing as applied during Transformer training in Section 5.4?",
        reference_answer="Residual dropout applies dropout (P_drop = 0.1 for the base model) to the output of each sub-layer before adding it to the sub-layer input and normalizing, and to the sums of embeddings and positional encodings. Label smoothing uses epsilon_ls = 0.1 during training, which hurts perplexity but improves accuracy and BLEU score.",
        expected_pages=[8],
    ),
    # 3. Numerical / data extraction (3)
    EvalQuestionInput(
        question_id="q07",
        category="Numerical / data extraction",
        question="What BLEU scores did the Transformer (big) model achieve on WMT 2014 English-to-German and English-to-French translation tasks?",
        reference_answer="Transformer (big) achieved 28.4 BLEU on WMT 2014 English-to-German and 41.8 BLEU on WMT 2014 English-to-French according to the Abstract and Table 2 (Section 6.1 text also mentions 41.0).",
        expected_pages=[1, 8],
    ),
    EvalQuestionInput(
        question_id="q08",
        category="Numerical / data extraction",
        question="What are the values of N, d_model, d_ff, h, d_k, d_v, and parameter count for the base Transformer model in Table 3?",
        reference_answer="For the base model in Table 3: N = 6, d_model = 512, d_ff = 2048, h = 8, d_k = 64, d_v = 64, P_drop = 0.1, epsilon_ls = 0.1, 100K training steps, and 65 x 10^6 parameters.",
        expected_pages=[5, 9],
    ),
    EvalQuestionInput(
        question_id="q09",
        category="Numerical / data extraction",
        question="What WSJ Section 23 F1 scores did the 4-layer Transformer achieve on English constituency parsing in Table 4?",
        reference_answer="The 4-layer Transformer achieved 91.3 F1 in the WSJ-only discriminative setting and 92.7 F1 in the semi-supervised setting on WSJ Section 23.",
        expected_pages=[10],
    ),
    # 4. Section-specific (3)
    EvalQuestionInput(
        question_id="q10",
        category="Section-specific",
        question="According to Section 3.3, what is the structure and formula of the position-wise feed-forward networks?",
        reference_answer="Each layer contains a fully connected feed-forward network applied separately and identically to each position, consisting of two linear transformations with a ReLU activation: FFN(x) = max(0, xW_1 + b_1)W_2 + b_2, with d_model = 512 and inner-layer dimension d_ff = 2048.",
        expected_pages=[5],
    ),
    EvalQuestionInput(
        question_id="q11",
        category="Section-specific",
        question="In Section 3.5, what equations define the sinusoidal positional encodings and why were they chosen?",
        reference_answer="PE_(pos,2i) = sin(pos / 10000^(2i/d_model)) and PE_(pos,2i+1) = cos(pos / 10000^(2i/d_model)). They were chosen because PE_(pos+k) can be represented as a linear function of PE_pos to attend by relative positions, and because sinusoids may allow extrapolation to sequence lengths longer than seen in training.",
        expected_pages=[6],
    ),
    EvalQuestionInput(
        question_id="q12",
        category="Section-specific",
        question="In Section 5.1, what training datasets, tokenization vocabularies, and batch token counts were used?",
        reference_answer="Training used WMT 2014 English-German (~4.5M sentence pairs) with byte-pair encoding and a shared ~37,000-token vocabulary, and WMT 2014 English-French (36M sentences) with a 32,000 word-piece vocabulary; each batch contained roughly 25,000 source tokens and 25,000 target tokens.",
        expected_pages=[7],
    ),
    # 5. Multi-section (3)
    EvalQuestionInput(
        question_id="q13",
        category="Multi-section",
        question="Describe the encoder-decoder architecture across Sections 3 and 3.1, including sub-layers, residual connections, and decoder masking.",
        reference_answer="The encoder maps input symbols (x_1,...,x_n) to continuous representations z, and the decoder auto-regressively generates outputs (y_1,...,y_m). Each of the N=6 encoder layers has multi-head self-attention and a feed-forward network with LayerNorm(x + Sublayer(x)) and d_model=512. Each of the N=6 decoder layers adds a third encoder-decoder multi-head attention sub-layer and masks subsequent positions in self-attention.",
        expected_pages=[2, 3],
    ),
    EvalQuestionInput(
        question_id="q14",
        category="Multi-section",
        question="How are Scaled Dot-Product Attention and Multi-Head Attention combined, and how are weights shared in Sections 3.2 and 3.4?",
        reference_answer="Multi-head attention projects queries, keys, and values h=8 times to d_k=d_v=64, computes Scaled Dot-Product Attention softmax(QK^T / sqrt(d_k))V in parallel, concatenates them, and applies W^O. In Section 3.4, the two embedding layers and pre-softmax linear transformation share the same weight matrix, and embedding weights are multiplied by sqrt(d_model).",
        expected_pages=[4, 5],
    ),
    EvalQuestionInput(
        question_id="q15",
        category="Multi-section",
        question="Summarize the training hardware, learning rate schedule formula, and inference beam/checkpoint settings across Sections 5.2, 5.3, and 6.1.",
        reference_answer="Training ran on 8 NVIDIA P100 GPUs (100K steps / 12h at 0.4s/step for base; 300K steps / 3.5 days at 1.0s/step for big). Learning rate used lrate = d_model^(-0.5) * min(step_num^(-0.5), step_num * warmup_steps^(-1.5)) with warmup_steps=4000. Inference averaged the last 5 checkpoints for base (last 20 for big) with beam size 4 and length penalty alpha = 0.6.",
        expected_pages=[7, 8],
    ),
    # 6. Comparative (3)
    EvalQuestionInput(
        question_id="q16",
        category="Comparative",
        question="How does Scaled Dot-Product Attention compare to additive attention in complexity, practical efficiency, and behavior for large d_k?",
        reference_answer="While both have similar theoretical complexity, dot-product attention is much faster and more space-efficient in practice due to optimized matrix multiplication. For small d_k they perform similarly, but for large d_k unscaled dot products grow large and push softmax into regions with tiny gradients, which scaling by 1/sqrt(d_k) prevents.",
        expected_pages=[4],
    ),
    EvalQuestionInput(
        question_id="q17",
        category="Comparative",
        question="Compare Self-Attention, Recurrent, and Convolutional layers on per-layer complexity, sequential operations, and maximum path length from Table 1.",
        reference_answer="Self-Attention has O(n^2 * d) complexity, O(1) sequential operations, and O(1) maximum path length. Recurrent layers have O(n * d^2) complexity, O(n) sequential operations, and O(n) path length. Convolutional layers have O(k * n * d^2) complexity, O(1) sequential operations, and O(log_k(n)) path length.",
        expected_pages=[6, 7],
    ),
    EvalQuestionInput(
        question_id="q18",
        category="Comparative",
        question="Compare the WMT14 EN-DE and EN-FR BLEU scores and training FLOPs of Transformer (base and big) against ConvS2S and GNMT+RL in Table 2.",
        reference_answer="Transformer (base) achieved 27.3 EN-DE / 38.1 EN-FR BLEU at 3.3e18 EN-DE FLOPs, and Transformer (big) achieved 28.4 / 41.8 BLEU at 2.3e19 EN-DE FLOPs. GNMT+RL achieved 24.6 / 39.92 (ensemble 26.30 / 41.16) at 2.3e19 / 1.4e20 FLOPs, and ConvS2S achieved 25.16 / 40.46 (ensemble 26.36 / 41.29) at 9.6e18 / 1.5e20 FLOPs.",
        expected_pages=[8],
    ),
    # 7. Multi-hop reasoning (3)
    EvalQuestionInput(
        question_id="q19",
        category="Multi-hop reasoning",
        question="Why does using h=8 parallel attention heads with d_k = d_v = 64 keep computational cost similar to single-head attention while preventing averaging inhibition?",
        reference_answer="Because each of the h = 8 heads projects to reduced dimension d_k = d_v = d_model / h = 64, total computation matches single-head full-dimensional attention, while running 8 parallel projections allows the model to jointly attend to different representation subspaces at different positions rather than averaging them in a single head.",
        expected_pages=[5],
    ),
    EvalQuestionInput(
        question_id="q20",
        category="Multi-hop reasoning",
        question="Under what condition is self-attention faster than recurrent layers per layer, and what trade-off does restricted self-attention make for long sequences?",
        reference_answer="Self-attention (O(n^2 * d)) is faster than recurrent layers (O(n * d^2)) when sequence length n is smaller than representation dimensionality d, which is typical for word-piece and byte-pair tokenizations. For very long sequences, restricting self-attention to a neighborhood of size r reduces complexity to O(r * n * d) at the cost of increasing maximum path length from O(1) to O(n/r).",
        expected_pages=[6, 7],
    ),
    EvalQuestionInput(
        question_id="q21",
        category="Multi-hop reasoning",
        question="Based on Table 3 rows (A) and (B), how do changing the number of heads and reducing key dimension d_k impact BLEU score and what does this imply?",
        reference_answer="In rows (A), using 1 head drops BLEU from 25.8 to 24.9 and using 32 heads drops it to 25.4. In rows (B), reducing d_k to 16 or 32 drops BLEU to 25.1 and 25.4, indicating that determining query-key compatibility is difficult and a more sophisticated compatibility function than dot product could be beneficial.",
        expected_pages=[9],
    ),
    # 8. Context-dependent (3)
    EvalQuestionInput(
        question_id="q22",
        category="Context-dependent",
        question="In the Transformer's three uses of multi-head attention, where do the queries, keys, and values originate in each case?",
        reference_answer="In encoder-decoder attention, queries come from the previous decoder layer while memory keys and values come from the encoder output. In encoder self-attention, queries, keys, and values all come from the previous encoder layer. In decoder self-attention, they come from the previous decoder layer with future positions masked to -infinity inside scaled dot-product attention.",
        expected_pages=[5],
    ),
    EvalQuestionInput(
        question_id="q23",
        category="Context-dependent",
        question="For English constituency parsing in Section 6.3, how were the Transformer's depth, dataset settings, beam size, and max output length configured?",
        reference_answer="They used a 4-layer Transformer with d_model = 1024 trained on WSJ (~40K sentences, 16K vocab) and semi-supervised corpora (~17M sentences, 32K vocab), tuned dropout, learning rates, and beam size on Section 22, and ran inference with beam size 21, alpha = 0.3, and max output length = input length + 300.",
        expected_pages=[9, 10],
    ),
    EvalQuestionInput(
        question_id="q24",
        category="Context-dependent",
        question="In the Attention Visualizations (Figures 3 and 4), what specific behaviors were observed in encoder self-attention layer 5 of 6?",
        reference_answer="In Figure 3, attention heads followed long-distance dependencies from the verb 'making' to complete the phrase 'making...more difficult'. In Figure 4, heads 5 and 6 exhibited sharp attention involved in anaphora resolution for the word 'its'.",
        expected_pages=[13, 14],
    ),
    # 9. Page-specific (3)
    EvalQuestionInput(
        question_id="q25",
        category="Page-specific",
        question="According to Page 1, what specific contributions were credited to Ashish Vaswani and Noam Shazeer?",
        reference_answer="On Page 1, Ashish (with Illia) designed and implemented the first Transformer models and was crucially involved in every aspect, while Noam proposed scaled dot-product attention, multi-head attention, and the parameter-free position representation.",
        expected_pages=[1],
    ),
    EvalQuestionInput(
        question_id="q26",
        category="Page-specific",
        question="What sustained single-precision GPU TFLOPS figures are listed in Footnote 5 on Page 8?",
        reference_answer="Footnote 5 on Page 8 uses 2.8 TFLOPS for K80, 3.7 TFLOPS for K40, 6.0 TFLOPS for M40, and 9.5 TFLOPS for P100.",
        expected_pages=[8],
    ),
    EvalQuestionInput(
        question_id="q27",
        category="Page-specific",
        question="What example sentence is shown in Figure 5 on Page 15 and what does Figure 5 demonstrate?",
        reference_answer="Page 15 shows the sentence 'The Law will never be perfect, but its application should be just - this is what we are missing, in my opinion.' and Figure 5 shows two encoder self-attention heads at layer 5 of 6 learning distinct sentence-structure tasks.",
        expected_pages=[15],
    ),
    # 10. Distributed information (3)
    EvalQuestionInput(
        question_id="q28",
        category="Distributed information",
        question="Summarize all reported parameter counts, training times, step counts, and WMT14 BLEU scores for both the Transformer base and big models across the paper.",
        reference_answer="The base model has 65M parameters, trained for 100K steps (12 hours on 8 P100 GPUs), achieving 27.3 EN-DE BLEU and 38.1 EN-FR BLEU at 3.3e18 FLOPs. The big model has 213M parameters, trained for 300K steps (3.5 days on 8 P100 GPUs), achieving 28.4 EN-DE BLEU and 41.8 EN-FR BLEU in Table 2/Abstract (41.0 stated in Section 6.1) at 2.3e19 FLOPs.",
        expected_pages=[1, 2, 7, 8, 9],
    ),
    EvalQuestionInput(
        question_id="q29",
        category="Distributed information",
        question="Across Sections 5.4, 6.1, and 6.2, what regularization techniques and architectural variations (rows A-E) were evaluated?",
        reference_answer="Regularization includes residual/embedding dropout (P_drop = 0.1 base, 0.3 big EN-DE, 0.1 big EN-FR), label smoothing (epsilon_ls = 0.1), and checkpoint averaging (last 5 for base, last 20 for big). Table 3 variations (A)-(E) varied attention head count/dims, key size d_k, model dimensions (N, d_model, d_ff), dropout/label smoothing rates, and learned vs sinusoidal positional embeddings.",
        expected_pages=[8, 9],
    ),
    EvalQuestionInput(
        question_id="q30",
        category="Distributed information",
        question="Where is the authors' codebase hosted, and what future research directions are proposed across Sections 4 and 7?",
        reference_answer="The code is hosted at https://github.com/tensorflow/tensor2tensor (Page 10, with tensor2tensor also credited on Page 1). Future work proposes restricted self-attention over neighborhood size r for very long sequences (Section 4), extending Transformers to non-text modalities like images, audio, and video, and making generation less sequential (Section 7).",
        expected_pages=[1, 7, 10],
    ),
]
