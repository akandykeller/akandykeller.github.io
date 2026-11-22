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

Many sequences exhibit a geometric ‘flow’ structure that both relates time steps within the sequence via a time-parameterized Lie-group action, and relates sequences to one another via the Lie algebra of the underlying flow. In this work, we illustrate how Transformers do not inherently respect this type of flow structure, causing otherwise related sequences to be processed as unrelated inputs, i.e., the same sequence viewed from different moving reference frames may be seen entirely differently. We then introduce a provably Flow Equivariant Transformer and demonstrate empirically that it achieves the generalization benefits expected of geometric inductive biases.
{:.note title="Abstract"}

Ibrahim Khaliliya and **T. Anderson Keller**
{:.note title="Authors"}

[Flow Equivariant Transformers](https://openreview.net/forum?id=lXTPf5HDHy) · Accepted at the [ICML 2026 Workshop on Weight-Space Symmetries](https://www.weightsymmetry.com/)<br>
[Flow Equivariant Vision Transformer](https://openreview.net/forum?id=H3tGeoIeXY) · Under review at ICLR 2027
{:.note title="Full Paper"}

[Download the code from the ICLR submission’s supplementary material (ZIP)](https://openreview.net/attachment?id=H3tGeoIeXY&name=supplementary_material)
{:.note title="Code"}
