---
layout: post
title: "Motion Equivariant Convolutional LSTM: When Motion Becomes a Gauge Symmetry"
sitemap: false
comments: true
venue: "arXiv '26"
award: "Preprint"
citation: "V. Hosseinzadeh, <strong>T. A. Keller</strong>, and M. Puthawala (2026). <i>Motion Equivariant Convolutional LSTM: When Motion Becomes a Gauge Symmetry</i>. arXiv:2610.28771."
paper_url: "https://arxiv.org/abs/2610.28771"
research_group: "Time-Parameterized Symmetries"
---
![Hidden states tracking a handwritten eight at constant and changing velocity.](/assets/img/research/motion-lstm/memory-transport.png){:.lead width="1326" height="420" loading="lazy"}
When a digit changes direction, transporting memory by its current velocity keeps earlier observations aligned with the digit.
{:.figcaption}

A convolutional LSTM stores its memory on a fixed grid. When an object moves, the model must learn how to reconnect its new position with what it saw earlier. Our motion equivariant LSTM estimates the motion between frames and transports its memory before each update. The transport can change at every step, extending flow equivariance from constant velocities to time-dependent motions. We test the model on future-frame prediction, recognizing digits defined by motion, and action recognition under camera shake. It improves on matched-size convolutional and flow equivariant baselines and generalizes to motions and prediction horizons absent from training.
{:.note title="Summary"}

Vahid Hosseinzadeh, **T. Anderson Keller**, and Michael Puthawala
{:.note title="Authors"}

[Read the preprint on arXiv](https://arxiv.org/abs/2610.28771)
{:.note title="Full Paper"}
