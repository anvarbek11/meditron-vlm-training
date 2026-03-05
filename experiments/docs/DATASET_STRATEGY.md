# Dataset Strategy Analysis for Meditron VLM Training

## Progressive Training Plan

### Rationale
Based on Ayman research findings, the key risks in medical VLM fine-tuning are:
1. **Catastrophic forgetting** - Model loses general reasoning ability
2. **Domain overfitting** - The "bee problem" where model sees tumors everywhere
3. **Task-format mismatch** - Training on descriptions but evaluating on MCQ

Our progressive strategy mitigates these risks by:
- Starting simple to establish baselines
- Gradually adding complexity
- Including general vision data to prevent forgetting

---

## Phase 1: PMC-VQA Only (Baseline)

**Config**: exp1_pmcvqa_only.yaml

**Datasets**:
- PMC-VQA: ~50K samples, MCQ VQA format, Medical visual Q&A baseline

**Rationale**:
- PMC-VQA is MCQ format -> matches GMAI evaluation format
- Establishes baseline medical VQA performance
- Simple single-dataset run to verify training pipeline

**Expected Outcome**:
- Medical VQA accuracy: Improve from base ~45-50%
- Risk: Possible overfitting to PMC-VQA specific patterns

**Success Criteria**:
- GMAI accuracy >= 50%
- No significant degradation on general images

---

## Phase 2: PMC-VQA + MedTrinity

**Config**: exp2_pmcvqa_medtrinity.yaml

**Datasets**:
- PMC-VQA: ~50K, MCQ VQA, Medical Q&A
- MedTrinity (3 parts): ~300K, Conversations, Medical reasoning

**Rationale**:
- MedTrinity adds conversational medical reasoning
- Diverse medical imaging modalities (X-ray, CT, MRI, ultrasound)
- Still purely medical -> maximizes domain knowledge

**Expected Outcome**:
- Better generalization across medical imaging types
- Improved medical reasoning (not just pattern matching)
- Risk: Still no general vision -> bee problem possible

---

## Phase 3: PMC-VQA + MedTrinity + LLaVA (Anti-Forgetting)

**Config**: exp3_pmcvqa_medtrinity_llava.yaml

**Datasets**:
- PMC-VQA: ~50K, 100% weight
- MedTrinity: ~300K, 100% weight
- LLaVA-Instruct: ~624K, **20% weight** (anti-forgetting)

**Rationale**:
- LLaVA-Instruct at 20% preserves general vision capability
- This is the CRITICAL anti-forgetting mix
- Based on Ayman finding that general data prevents "bee problem"

**Expected Outcome**:
- Medical performance maintained or improved
- General capability preserved (bee = bee, not tumor)
- Best balance of specialization vs generalization

**Success Criteria**:
- GMAI accuracy >= 52%
- General probe accuracy >= 80%
- Hallucination rate < 10%

---

## Phase 4: Full Multimodal Mix

**Config**: exp4_full_multimodal.yaml

**Datasets**:
- PMC-VQA: ~50K, MCQ VQA
- BUSI: ~780, Ultrasound (breast)
- DDTI: ~3.6K, Ultrasound (thyroid)
- MedTrinity (3 parts): ~300K, Conversations
- LLaVA-Instruct: ~624K (20%), General VQA
- Pixmo-Anything: ~101K (20%), Object identification

**Expected Outcome**:
- Best overall medical performance
- Strong on specific modalities (ultrasound)
- Preserved general reasoning

---

## Dataset Mixing Ratios

Recommended Proportions (Phase 4):
- Medical VQA: ~50% (PMC-VQA dominant)
- Medical Imaging: ~30% (BUSI, DDTI, MedTrinity)
- General Vision: ~20% (LLaVA, Pixmo)

Why 20% General Data:
- Below 10%: High risk of catastrophic forgetting
- Above 30%: Dilutes medical specialization
- 20%: Sweet spot for balance (from Ayman research)

---

## Experiment Comparison

| Experiment | Datasets | General Data | Expected GMAI | Risk |
|------------|----------|--------------|---------------|------|
| exp1 | PMC-VQA | 0% | 50-52% | Medium |
| exp2 | +MedTrinity | 0% | 52-54% | High |
| exp3 | +LLaVA 20% | 20% | 52-55% | LOW |
| exp4 | Full mix | 20% | 53-56% | Low-Med |

RECOMMENDATION: Phase 3 (exp3) is likely the best balance.
