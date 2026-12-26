# Free GPU & Compute Grant Guide for Independent Open-Science AI Labs (`I&Others`)

Curated list of compute grant programs verified for **open-source AI research** — grouped clearly by whether independent / unaffiliated researchers can apply directly.

---

## 1. Best Fit for Independent Researchers (No University Required)

| Program | Hardware / Credits | Open-Source Requirement | Application / Portal |
| --- | --- | --- | --- |
| **Google TPU Research Cloud (TRC)** | Free temporary Cloud TPU quotas (v4/v5e slices; pay only tiny VM/GCS costs) | Open-source code, blog/paper, feedback to Google | https://sites.research.google/trc |
| **Kaggle Free Quota** | **T4 × 2** (32 GB total VRAM, **~30+ hrs/wk**) + **TPU v5e-8** (~20 hrs/wk separate pool); max 12h GPU / 9h TPU per session | Public/private notebooks (phone verification required) | https://www.kaggle.com |
| **Hugging Face ZeroGPU / Community GPU Grants** | Dynamic **RTX Pro 6000** (48–96 GB VRAM) for public Gradio Spaces demos | Open-source research demo / model weights on HF | Open a Discussion on your Gradio Space titled *"Apply for a GPU community grant: Academic / Open-Source project"* |
| **Prime Intellect Fast Compute Grants** | **$500 – $100,000** compute credits | Open-source AI, alternative architectures, decentralized/reproducible training | https://www.primeintellect.ai |

---

## 2. Requires University / Academic Affiliation (Partner with a Faculty Member / Lab)

If you collaborate with a Turkish university lab or advisor, these unlock significantly larger GPU budgets:

| Program | Credits / Hardware | Notes |
| --- | --- | --- |
| **TÜBİTAK ULAKBİM — TRUBA** | Free standard pool + prioritized ARDEB/BAP project access (**H100 / H200 / A100** queues) | e-Devlet + YÖKSİS registration; contact `trubadestek@tubitak.gov.tr` · https://portal.truba.gov.tr |
| **NVIDIA Academic Grant Program** | Up to **30,000 H100 GPU-hours** or dev kits (quarterly cycle, 6-mo window) | Full-time faculty at PhD-granting institution required |
| **Google Cloud Research Credits** | Up to **$5,000** (faculty/postdoc/non-profit) / **$1,000** (PhD) | Non-profit research lab or accredited university |
| **AWS Cloud Credits for Research** | Up to **$5,000** (students), variable/uncapped (faculty) | Accredited research institution |
| **Modal Academic Grants** | Up to **$10,000 – $20,000** serverless H100/B200 credits | Graduate students, labs, academic researchers |
| **Lambda Labs Research Credits** | Up to **$5,000** cloud GPU credits | Aimed at peer-reviewed AI/ML conference submissions |

*(RunPod and Modal also offer startup credits for incorporated early-stage teams.)*

---

## 3. Ready-to-Send English Outreach / Grant Proposal Template

Use this when applying to **Google TRC**, **Prime Intellect**, **Hugging Face Community GPU Grants**, or pitching a university advisor for **TRUBA / NVIDIA / Modal**:

```text
Subject: Open-Science Compute Grant Request: ANJ-1.1 — Calibrated Block-Diffusion & Complex-Phase Turkish LMs

Hello <Team Name>,

I am the independent researcher leading I&Others (GitHub: https://github.com/I-and-Others/anj-1),
an open-science project studying non-standard ~50M-parameter Turkish language models under strictly
matched data, parameter, and evaluation budgets (MITNC-1.0 license).

What we have already completed and verified openly:
- Built a decontaminated 1B-token Turkish pre-training corpus (0 / 9,030 exact 16-token probe hits
  against HakemBench v1.0 and all 7 TR-Eval benchmarks).
- Trained 4 matched 50M-parameter models from scratch on 1B tokens on A100-40GB:
  classic_ar (val_loss 3.3257), block_mdlm (4.7708), tucker_3d (4.7808), and complex_phase (4.8031).
- Evaluated all 4 (Base + 30K Instruct SFT) against the 3.64x larger ufakzeka-1 (182.5M) on the
  exact same zero-shot harness with zero training on test sets:
  - 50.1M block_mdlm beat 182.5M ufakzeka-1-base on Belebele-TR acc_norm (30.56% vs 29.67%).
  - All three 50M diffusion variants achieved substantially lower HakemBench noul calibration error
    (ECE 0.136–0.148) than both 50M AR (0.201) and 182.5M ufakzeka-1 (0.219), with complex_phase
    ranking #1 in both Base (0.1364) and Instruct (0.1564).
- Developed training-free WFC + confidence-drop backtracking decoding that cuts bigram repetition
  from 0.56 to 0.00 on 1B block-diffusion outputs.

What compute we need for ANJ-1.1 (exact, modest scope):
- Hypothesis 1: Attention-only ComplexLinear inside block_mdlm across 3 random seeds (50M x 1B tokens)
  plus HakemBench permutation/paraphrase robustness probes (~12–15 A100-40GB GPU-hours).
- Hypothesis 2: Lightweight learned WFC backtracking verifier head (~2–4 A100-40GB GPU-hours).

All code, training logs, evaluation scripts, weights, and negative results will be published openly
on GitHub and Hugging Face under I&Others (`i-and-others`).

Repository & full report: https://github.com/I-and-Others/anj-1/blob/master/reports/final_report.md
Interactive visualizer: https://i-and-others.github.io/anj-1/reports/anj1_interactive.html
Hugging Face org: https://huggingface.co/i-and-others

Thank you for your consideration and support for open, reproducible small-LM research.

Best regards,
Muhammet Arslan
I&Others
```

---

## 4. Turkish Faculty / TRUBA Collaboration Draft (Short Version)

```text
Konu: Açık Bilim Türkçe Blok-Difüzyon Araştırması (ANJ-1.1) — TRUBA / Akademik İş Birliği Talebi

Merhaba Hocam,

Bağımsız olarak yürüttüğüm I&Others / ANJ-1 projesi kapsamında, sıfır benchmark sızıntılı
(0 / 9.030) 1B Türkçe veri ve eşit 50M parametre bütçesiyle klasik AR, blok difüzyon, Tucker 3D
ve karmaşık faz girişimli (ComplexLinear) dil modellerini eğittik ve tüm kod/raporları açık
kaynak yayınladık: https://github.com/I-and-Others/anj-1

Aynı zero-shot değerlendirme kodunda 50M blok difüzyon modellerimiz, 3,64x büyük ufakzeka-1-base
(182,5M) modeline kıyasla Belebele-TR okuma anlamada %30,56 vs %29,67 ve HakemBench olasılık
kalibrasyonunda (ECE) 0.136 vs 0.219 elde etti.

ANJ-1.1 aşamasında (dikkat-katmanı-bazlı ComplexLinear'ın 3 farklı seed ve permütasyon probe'larıyla
doğrulanması + öğrenilmiş WFC geri-izleme başlığı) ortak bir makale ve TRUBA / akademik GPU
başvurusu için iş birliği yapmak isterseniz detayları paylaşmaktan memnuniyet duyarım.

Saygılarımla,
Muhammet Arslan
I&Others
```
