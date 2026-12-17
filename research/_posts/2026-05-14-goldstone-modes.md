---
layout: post
title: "Spontaneous symmetry breaking and Goldstone modes for deep information propagation"
sitemap: false
comments: true
venue: "ICLR '27"
publication_year: 2027
publication_order: 1
citation: "N. Iqbal*, <strong>T. A. Keller*</strong>, Y. Song, T. Miyato, and M. Welling (2027). <i>Spontaneous symmetry breaking and Goldstone modes for deep information propagation</i>. Accepted at ICLR 2027."
paper_url: "https://arxiv.org/abs/2605.14685"
research_group: "Modeling Spatiotemporal Neural Dynamics"
---
![Fashion-MNIST test accuracy versus depth for generic, U(1)-equivariant, and O(4)-equivariant networks.](/assets/img/research/goldstone/accuracy-by-depth.png){:.lead width="979" height="603" loading="lazy"}
On Fashion-MNIST, the O(4)-equivariant network retains about 86% test accuracy from 20 to 100 hidden layers. The network without this symmetry reaches chance near 50 layers.
{:.figcaption}

In physical systems, whenever a continuous symmetry is spontaneously broken, the system possesses excitations called Goldstone modes, which allow coherent information propagation over long distances and times. In this work, we study deep neural networks whose internal layers are equivariant under a continuous symmetry and may therefore support analogous Goldstone-like degrees of freedom. We demonstrate, both analytically and empirically, that these degrees of freedom enable coherent signal propagation across depth and recurrent iterations, providing a mechanism for stable information flow without relying on architectural stabilizers such as residual connections or normalization. In feedforward networks, this results in improved trainability and representational diversity across layers. In recurrent settings, we demonstrate the same mechanism is valuable for long-term memory by propagating information over recurrent iterations, thereby improving performance of RNNs and GRUs on long-sequence modeling tasks.
{:.note title="Abstract"}

Nabil Iqbal\*, **T. Anderson Keller**\*, Yue Song, Takeru Miyato, and Max Welling. \*Equal contribution.
{:.note title="Authors"}

[Read the manuscript on arXiv](https://arxiv.org/abs/2605.14685) · Accepted at ICLR 2027
{:.note title="Full Paper"}

[Code on GitHub](https://github.com/nabiliqbal/ssb-goldstone-deep-info-prop)
{:.note title="Code"}
