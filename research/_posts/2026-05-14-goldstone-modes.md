---
layout: post
title: "Spontaneous symmetry breaking and Goldstone modes for deep information propagation"
sitemap: false
comments: true
venue: "arXiv '26"
award: "Preprint"
citation: "N. Iqbal*, <strong>T. A. Keller*</strong>, Y. Song, T. Miyato, and M. Welling (2026). <i>Spontaneous symmetry breaking and Goldstone modes for deep information propagation</i>. arXiv:2605.14685."
paper_url: "https://arxiv.org/abs/2605.14685"
research_group: "Modeling Spatiotemporal Neural Dynamics"
---
![Fashion-MNIST test accuracy versus depth for generic, U(1)-equivariant, and O(4)-equivariant networks.](/assets/img/research/goldstone/accuracy-by-depth.png){:.lead width="979" height="603" loading="lazy"}
On Fashion-MNIST, the O(4)-equivariant network retains about 86% test accuracy from 20 to 100 hidden layers. The network without this symmetry reaches chance near 50 layers.
{:.figcaption}

How can a signal survive a hundred neural network layers or recurrent updates? In physics, spontaneously breaking a continuous symmetry creates directions in which a system can move without a restoring force. We show analytically and experimentally that neural networks with continuous internal symmetries can use analogous directions to carry information. Deep feedforward networks retain more diverse representations across layers, and recurrent networks preserve information on long-sequence tasks. The mechanism works even in networks without residual connections or normalization.
{:.note title="Summary"}

Nabil Iqbal\*, **T. Anderson Keller**\*, Yue Song, Takeru Miyato, and Max Welling. \*Equal contribution.
{:.note title="Authors"}

[Read the preprint on arXiv](https://arxiv.org/abs/2605.14685) · [Code on GitHub](https://github.com/nabiliqbal/ssb-goldstone-deep-info-prop)
{:.note title="Paper and Code"}
