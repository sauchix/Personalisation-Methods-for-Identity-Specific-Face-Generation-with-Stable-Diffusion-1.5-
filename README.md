## IdentitySpecificDiffusion

## Link to Report PDF

[Personalisation_Methods_for_Identity_Specific_Face_Generation_with_Stable_Diffusion_1_5_Report.pdf (PDF)](A%20Comparative%20Evaluation%20of%20Personalisation%20Methods%20for%20Identity%20Specific%20Face%20Generation%20with%20Stable%20Diffusion%201%205%20Report.pdf)

## Abstract

Identity-specific face generation, producing diverse,
realistic images of a target individual from one or few reference
photographs, remains a fundamental challenge in personalised
diffusion modelling. We implement and evaluate four personali-
sation approaches built upon a Stable Diffusion v1.5 UNet fine-
tuned on CelebA-HQ: DreamBooth full fine-tuning, LoRA and
DoRA low-rank adaptation, and Textual Inversion. Our central
finding is counterintuitive: DreamBooth, which updates all 860
million UNet parameters, achieves lower identity preservation
than LoRA and DoRA, which update only 3-10 million adapter
weights. We attribute this to global weight modification encoding
reference-specific photographic context alongside identity, and
to joint text encoder fine-tuning degrading prompt adherence.
Textual Inversion performs worst across all metrics, confirming
that a 768-dimensional token embedding cannot capture the com-
plexity of a human face. Per-prompt analysis reveals a consistent
cross-method trade-off between identity preservation and prompt
adherence, with accessory and scene prompts producing higher
CLIP-T but lower FRS across all methods.
