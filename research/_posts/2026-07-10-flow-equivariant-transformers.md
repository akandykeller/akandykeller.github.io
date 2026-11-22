---
layout: post
title: "Flow Equivariant Transformers"
sitemap: false
comments: true
venue: "ICML '26"
award: "Workshop"
citation: "I. Khaliliya and <strong>T. A. Keller</strong> (2026). <i>Flow Equivariant Transformers</i>. Workshop on Weight-Space Symmetries at ICML. Extended manuscript: <i>Flow Equivariant Vision Transformer</i>."
paper_url: "https://openreview.net/forum?id=lXTPf5HDHy"
research_group: "Time-Parameterized Symmetries"
---
![Self-attention applied to a stationary peak and a moving peak.](/assets/img/research/fet/self-attention.png){:.lead width="1101" height="801" loading="lazy"}
Self-attention combines features from different times. For a moving peak, those features arrive at different positions, so changing the velocity changes the output shape.
{:.figcaption}

How should a transformer's prediction change when the same scene is viewed from a moving frame? We build attention that aligns tokens in a common moving frame before combining them. This gives the model an exact relation between predictions at different velocities and lets it generalize to velocities it never saw in training. The extended vision-transformer manuscript applies the construction to patch-based inputs and evaluates both visual motion and physical fields governed by partial differential equations.
{:.note title="Summary"}

Ibrahim Khaliliya and **T. Anderson Keller**
{:.note title="Authors"}

[Flow Equivariant Transformers](https://openreview.net/forum?id=lXTPf5HDHy) · [ICML 2026 Workshop on Weight-Space Symmetries](https://www.weightsymmetry.com/)
{:.note title="Workshop Paper"}

[Flow Equivariant Vision Transformer on OpenReview](https://openreview.net/forum?id=H3tGeoIeXY) · Submitted to ICLR 2027
{:.note title="Extended Manuscript"}
