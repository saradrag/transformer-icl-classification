# Softmax ≥ Linear: Transformers may learn to classify in-context by kernel gradient descent

**Authors:**  
Sara Dragutinović<sup>1</sup> · Andrew M. Saxe<sup>2,\*</sup> · Aaditya K. Singh<sup>2,\*</sup>  
<sup>1</sup>Department of Computer Science, University of Oxford  
<sup>2</sup>Gatsby Computational Neuroscience Unit, University College London  
\*Equal senior authorship  

**Paper:** [Softmax ≥ Linear: Transformers may learn to classify in-context by kernel gradient descent](https://github.com/saradrag/transformer-icl-classification)  
**Correspondence:** sara.dragutinovic@cs.ox.ac.uk  

---

## Abstract

The remarkable ability of transformers to learn new concepts solely by reading examples within the input prompt—termed *in-context learning (ICL)*—is a crucial aspect of intelligent behavior. 
Here, we focus on understanding the learning algorithm transformers use to learn from context. Existing theoretical work, often based on simplifying assumptions, has primarily focused on *linear* self-attention and *continuous regression* tasks, finding that transformers can learn in-context by gradient descent.  
Given that transformers are typically trained on discrete and complex tasks, we bridge the gap from this existing work to the setting of **classification**, with **non-linear** (importantly, **softmax**) activation. We find that transformers still learn to perform gradient descent in-context—though on functionals in the kernel feature space and with a context-adaptive learning rate in the case of softmax attention.  
These theoretical findings suggest a greater adaptability to context for softmax attention, which we empirically verify and study through ablations.  
Overall, we hope this enhances theoretical understanding of in-context learning algorithms in more realistic settings, pushes forward our intuitions, and enables further theory bridging to larger models.

---

## Setup

Clone the repository:

```bash
git clone https://github.com/saradrag/transformer-icl-classification.git
cd transformer-icl-classification
```

Create a conda environment and install dependencies:

```bash
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
pip install --upgrade "jax[cuda12_pip]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
pip install numpy scipy matplotlib tqdm h5py argparse nptyping equinox optax wandb tqdm
```

## Running the Code

Scripts are organized for reproducibility and clarity. To reproduce key results, edit the `TODO`s in `main.py, all_paper_runs.py` and `paper_results.ipynb`. After running `all_runs.py` script, you can visualize all the paper plots with `paper_results.ipynb`.

## Acknowledgment

This repository builds upon and extends Aaditya Singh’s [icl-dynamics](https://github.com/aadityasingh/icl-dynamics).