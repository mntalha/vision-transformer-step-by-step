# Vision Transformer, step by step

A tiny Vision Transformer (ViT), built from scratch in NumPy, that does **three jobs at once** on small pictures of shapes: **classification** (what is in the image?), **object detection** (where is each object?) and **segmentation** (which pixels belong to which shape?). Follow one image through every layer, see every number, and find out how a transformer made for sentences reads pictures.

This is the companion of [**Transformer, step by step**](https://github.com/mntalha/transformer-step-by-step), which does the same for a GPT-style language model. Everything that is the same is kept the same, so you can see exactly what changes when the words become image patches.

**▶ Three interactive walkthroughs**, each one self-contained file with no JavaScript and no installation:

| Page | What you follow |
|---|---|
| [**The forward pass**](https://mntalha.github.io/vision-transformer-step-by-step/vit_steps.html) | one image through every layer: pixels → patches → rows → 2 encoder blocks → three heads, in 26 steps with four zoom-level drawings |
| [**Training**](https://mntalha.github.io/vision-transformer-step-by-step/vit_training.html) | three losses, Hungarian matching for the boxes, the backward pass through the shared encoder, Adam, 2,500 steps: 13 steps |
| [**Inference**](https://mntalha.github.io/vision-transformer-step-by-step/vit_inference.html) | new images: one pass, then the class, the mask and the boxes; why there is no loop and no KV cache: 8 steps |

You can also download [`vit_steps.html`](vit_steps.html), [`vit_training.html`](vit_training.html) or [`vit_inference.html`](vit_inference.html) and open it in any browser.

![The Vision Transformer in this repository: an 8×8 image is cut into 16 patches, three learned rows are added, two encoder blocks mix the 19 rows, and three heads read the class, the boxes and the mask](images/architecture.png)

## Contents

- [What is in this repository](#what-is-in-this-repository)
- [Using the interactive pages](#using-the-interactive-pages)
- [Run it yourself](#run-it-yourself)
- [How a Vision Transformer works, in depth](#how-a-vision-transformer-works-in-depth)
  1. [From a sentence to an image: what changes](#1-from-a-sentence-to-an-image-what-changes)
  2. [The whole machine](#2-the-whole-machine)
  3. [Pixels and patches](#3-pixels-and-patches-steps-13)
  4. [Patch embedding](#4-patch-embedding-step-4)
  5. [The extra rows: [CLS], [DET1], [DET2]](#5-the-extra-rows-cls-det1-det2-step-5)
  6. [Positions](#6-positions-step-6)
  7. [The encoder block: attention without a mask](#7-the-encoder-block-attention-without-a-mask-steps-720)
  8. [Head 1: classification](#8-head-1-classification-step-22)
  9. [Head 2: object detection](#9-head-2-object-detection-steps-2324)
  10. [Head 3: segmentation](#10-head-3-segmentation-step-25)
  11. [Training](#11-training)
  12. [Inference](#12-inference)
  13. [Training vs inference](#13-training-vs-inference)
  14. [The shapes, step by step](#14-the-shapes-step-by-step)
  15. [From this toy to real models](#15-from-this-toy-to-real-models)
  16. [What this toy simplifies](#16-what-this-toy-simplifies)
- [Further reading](#further-reading)

## What is in this repository

| File | What it does |
|---|---|
| [`vit_steps.html`](vit_steps.html) | The forward pass: four drawings of the model (the whole ViT, an encoder block, multi-head attention, the three heads) and 26 steps with **Back** and **Next**. Pick [CLS], a [DET] row or any patch to follow it through every table. |
| [`vit_training.html`](vit_training.html) | Training: the loop, a forward ↓ / backward ↑ drawing, the three losses, matching, the gradients, Adam and the loss curves. |
| [`vit_inference.html`](vit_inference.html) | Inference: one pass and three readouts on new images, plus how good the model is on 300 test images. |
| [`tiny_vit.py`](tiny_vit.py) | The model and its data, in about 500 lines of NumPy: the shape images, patches, the encoder, the three heads, the losses with Hungarian matching, **backpropagation** (`backward`), **Adam training** (`train`), `predict` and `evaluate`. `forward()` returns a trace that keeps every intermediate table, so you can inspect or debug any step. |
| [`vit_explorer.py`](vit_explorer.py) | Draws images, patches and tables of numbers as SVG and builds the three pages with plain HTML and CSS. In a notebook, `show_steps`, `show_image` and `show_looks` display them inline. |
| [`vit_visuals.py`](vit_visuals.py) | Matplotlib pictures for this README; `python vit_visuals.py` redraws them. |
| [`vit_start_here.ipynb`](vit_start_here.ipynb) | A notebook that rebuilds every step with a few lines of NumPy, trains the model and shows the pages inline. |
| [`test_tiny_vit.py`](test_tiny_vit.py) | Checks the patches, the matching, backpropagation against finite differences, and that training lowers every loss. |
| [`images/`](images) | The README images. |

## Using the interactive pages

- **Start with the overview.** It explains the whole structure in a few sentences.
- **Four drawings, one model.** **A** is the whole ViT. **B** zooms into one encoder block. **C** zooms into multi-head attention, where Q, K and V live. **D** zooms into the three heads.
- **Press Next ▶.** The blue boxes show where the current step happens in every drawing at once, finished parts of A turn green, and the Next button names the step that comes next. Click any box or numbered circle to jump to it.
- **Follow one row.** Under the drawings, pick `[CLS]`, `[DET1]`, `[DET2]` or a patch in the little 4×4 grid. Its row gets a yellow outline in every table, and the attention steps draw **where that row looks** on the image, in orange.
- **Every step shows the real numbers:** the tables before and after, the operation, how the shape changes and the Python expression that returns that table.
- **Training page:** blue = forward pass, **orange** = backward pass, green = weights being updated.

## Run it yourself

```bash
git clone https://github.com/mntalha/vision-transformer-step-by-step.git
cd vision-transformer-step-by-step
pip install -r requirements.txt
python vit_explorer.py      # trains the model (about a minute) and rebuilds the three pages
python vit_visuals.py       # trains it again and redraws the README images
python -m pytest            # optional: the checks in test_tiny_vit.py (needs pytest)
```

```python
from tiny_vit import CLASSES, TinyViT, datasets, evaluate, predict, train

train_set, test_set = datasets()               # 2,000 training images, 300 test images
model = TinyViT()                              # random but reproducible weights (seed 0)
trace = model.forward(test_set[4].image)       # keeps every intermediate table
print(trace.patches.shape, trace.embeddings.shape)            # (16, 4) (19, 12)
print(trace.blocks[0].attention.heads[0].weights.shape)       # (19, 19): every row looks at every row

history = train(model, train_set)              # 2,500 steps of forward → losses → backward → Adam
answer = predict(model.forward(test_set[4].image))
print(CLASSES[answer.label], [(d.row, CLASSES[d.label]) for d in answer.detections])   # plus [(0, 'plus'), (1, 'plus')]
print(evaluate(model, test_set))               # accuracy 0.993, mean IoU 0.96, recall 0.87, precision 0.88
```

In Jupyter or VS Code, open [`vit_start_here.ipynb`](vit_start_here.ipynb), or `from vit_explorer import show_steps` and `show_steps(model, test_set[4])`. To watch the arithmetic as it happens, set a breakpoint in `attention_head` in `tiny_vit.py` and debug any call to `model.forward(...)`.

---

## How a Vision Transformer works, in depth

### 1. From a sentence to an image: what changes

A Vision Transformer is the transformer from language models with a different front and back end. The middle, the stack of blocks, is the same.

| | GPT-style language model | Vision Transformer (this repository) |
|---|---|---|
| Input | a sentence, cut into tokens | an image, cut into **patches** |
| A token's first vector | a row looked up in an embedding table | the patch's pixels **× W_patch** |
| Extra rows | none | **[CLS]**, and here also **[DET1]**, **[DET2]** |
| Attention mask | causal: a word may not look ahead | **none**: every patch sees every patch |
| Output | the last row → the next word | [CLS] → class · [DET] rows → objects · every patch row → its pixels |
| Use | one word per pass, in a loop, with a KV cache | **one pass** per image |
| Training answers | the text itself (the next word) | made by people: classes, boxes, masks |

| | This repository | ViT-Base/16 |
|---|---|---|
| Image | 8×8, grayscale | 224×224, color |
| Patch | 2×2 pixels = 4 numbers | 16×16×3 = 768 numbers |
| Patches | 16 | 196 |
| Numbers per row, `d_model` | 12 | 768 |
| Heads per block × numbers per head | 2 × 6 | 12 × 64 |
| Blocks | 2 | 12 |
| Feed-forward size | 24 | 3,072 |
| Weights | 3,276 | 86 million |

### 2. The whole machine

```mermaid
flowchart TB
    img["image · (8, 8)"] --> patches["cut into 16 patches, flatten · (16, 4)"]
    patches --> emb["× W_patch · (16, 12)"]
    emb --> extra["+ [CLS], [DET1], [DET2] rows · (19, 12)"]
    extra --> pos["+ position vectors · (19, 12)"]
    pos --> b1["encoder block 1 · (19, 12)"]
    b1 --> b2["encoder block 2 · (19, 12)"]
    b2 --> ln["layer norm, split the rows"]
    ln -->|"row 0"| cls["× W_class, softmax → class"]
    ln -->|"rows 1–2"| det["× W_det_class, softmax → class or no object; MLP, sigmoid → box"]
    ln -->|"rows 3–18"| seg["× W_seg → 4 pixels × 4 classes each → mask (8, 8)"]
```

> **The one idea to hold on to.** Inside the model, the image is a **table with one row per token**: 1 [CLS] row, 2 [DET] rows and 16 patch rows, with 12 numbers each, `(19, 12)`. Every block takes this table and returns a table of exactly the same shape. Only the heads at the end read it out, and each kind of row is read by its own head.

### 3. Pixels and patches (steps 1–3)

![The image, its patch grid, the 16 patches pulled apart and the patch table](images/patches.png)

A grayscale image is a table of numbers, one per pixel: here 0 is white and 1 is black. The ViT idea is to treat an image like a sentence: cut it into small squares, the **patches**, and let each patch play the role of a word. With 2×2 patches, the 8×8 image becomes a 4×4 grid of 16 patches, numbered left to right, then top to bottom. Each patch is read like a book (↖ ↗ ↙ ↘) into 4 numbers, giving the **patch table**, `(16, 4)`: one row per patch, like one row per word.

ViT-Base does the same with 16×16-pixel patches of a 224×224 color photo: 14×14 = 196 patches of 16 × 16 × 3 = 768 numbers. Hence the paper's title, *An Image is Worth 16x16 Words*.

### 4. Patch embedding (step 4)

```text
patch vectors = patch table · W_patch      # (16, 4) · (4, 12) → (16, 12)
```

A language model looks up each word's vector in an embedding table, because words come from a fixed vocabulary. Patches don't, so ViT **multiplies** every patch row by one learned matrix instead. Every patch uses the same `W_patch`. Libraries write this as a convolution whose kernel size and stride are the patch size; it is the same multiplication.

### 5. The extra rows: [CLS], [DET1], [DET2] (step 5)

Three learned rows are put in front of the patch rows. They are the same for every image, and they don't contain any pixels; their job is to **collect** information from the patches through attention, so that a head can read an answer from them at the end:

- **[CLS]** answers *what kind of shape is this?* This is exactly how the original ViT classifies images.
- **[DET1]** and **[DET2]** each report **one object**: a class (or *no object*) and a box. This is the idea of [DETR](https://arxiv.org/abs/2005.12872)'s *object queries* and [YOLOS](https://arxiv.org/abs/2106.00666)'s detection tokens: a fixed number of rows, each one free to find one object.
- The **patch rows** keep their place, and each one reports the classes of its own pixels: segmentation.

Real models usually do one job each. Doing all three in one model shows that the encoder is the same and only the rows you read and the small head on top change.

### 6. Positions (step 6)

```text
x = tokens + position vectors              # (19, 12) + (19, 12) → (19, 12)
```

Attention compares rows by their content, so without help it would treat a shuffled image the same as the original. Every row therefore adds its own learned **position vector**. Nobody tells the model that patch 5 is next to patch 6; it learns it. After training, neighboring patches have more similar position vectors than distant ones, as in the ViT paper: the average cosine similarity is 0.37 between neighbors and 0.02 between all other pairs.

![Cosine similarity between each patch's learned position vector and the others: neighbors tend to be similar](images/positions.png)

### 7. The encoder block: attention without a mask (steps 7–20)

Every encoder block is the GPT block from the companion repository: *normalize → multi-head attention → add back*, then *normalize → feed-forward → add back*. Inside attention, every head makes its own Q, K and V:

```text
Q = x_norm · W_q[h]          # (19, 12) · (12, 6) → (19, 6): what each row is looking for
K = x_norm · W_k[h]          # (19, 6): how each row describes itself
V = x_norm · W_v[h]          # (19, 6): what each row hands over
weights = softmax(Q · Kᵀ / √6)                 # (19, 19): every row's percentages over all 19 rows
output  = weights · V                          # (19, 6)
```

The one difference from a language model: **there is no mask.** A word may not look at the words after it, because they haven't been written yet. An image is all there at once, so every row may look at every row: patch 0 can look at patch 15, and [CLS] can look at everything. The heads run side by side with their own weights; their outputs are glued into `(19, 12)` and mixed with `W_o`. The feed-forward network then works on every row alone: 12 → 24 → ReLU → 12.

After training, the special rows have learned where to look, though not perfectly. Averaged over the 146 test images with two objects, each [DET] row puts more of its block-2 attention on the patches of the object it reports than on the other object's: [DET1] 24% vs 16%, [DET2] 39% vs 19%. On the same images, [CLS] puts 76% of its block-1 attention on patches that contain part of a shape. It is a tendency, not a rule. In the image below, [DET1] clearly prefers its plus (29% vs 9%), while [DET2] looks at both pluses about equally (24% on its own, 27% on the other) and still draws the right box. Attention maps are a useful hint, not a full explanation: every row also carries what it collected in block 1.

![Where [CLS], [DET1] and [DET2] look in block 2, averaged over the heads, next to the model's answers](images/attention.png)

### 8. Head 1: classification (step 22)

```text
scores = final_rows[0] · W_class       # the [CLS] row: (12,) · (12, 3) → 3 scores
p      = softmax(scores)               # square, plus, bar
```

Only the [CLS] row is used. It could answer because, in every block, it collected information from the patches.

### 9. Head 2: object detection (steps 23–24)

```text
class scores = final_rows[1:3] · W_det_class        # (2, 12) · (12, 4): square, plus, bar, no object
box          = sigmoid(ReLU(final_rows[1:3] · W_box_in) · W_box_out)    # (2, 4): center x, center y, width, height
```

Each [DET] row gives a class, or **no object**, and a box: its center, width and height as fractions of the image (× 8 for pixels). The box comes from a small MLP, as in DETR, and a sigmoid keeps it between 0 and 1. There are always 2 rows; when an image has one object, one row says *no object*. At inference, the rows that say *no object* are dropped. Unlike classic detectors, no duplicate removal (non-maximum suppression) is needed, because training matched each object to exactly one row (section 11).

### 10. Head 3: segmentation (step 25)

```text
pixel scores = final_rows[3:] · W_seg       # (16, 12) · (12, 16) → (16, 16): each patch's 4 pixels × 4 classes
put every patch's pixels back in place      # → (8, 8, 4)
softmax over the 4 classes of each pixel, take the most likely → the mask (8, 8)
```

Every patch row predicts the classes of its own pixels: background, square, plus or bar. Real ViT segmenters such as SETR and Segmenter make one prediction per 16×16 patch and enlarge it to the image size (upsampling); that is why their raw outlines follow the patch grid, and why better decoders exist.

### 11. Training

Each training example is an image with three answers: its class, its mask and a box for every object. Our 2,000 training images are generated with their answers; real datasets are labeled by people (ImageNet: 1.28 million photos with 1 of 1,000 classes; COCO: 118,000 photos with boxes and outlines).

One training step:

1. **Forward pass** of a batch of 32 images.
2. **Three losses**, added together:
   - *classification*: `−log p(right class)` from the [CLS] head;
   - *segmentation*: `−log p(right class)` for every pixel, averaged over the 64 pixels;
   - *detection*: first **match** the [DET] rows with the objects, then a class loss for every row (a matched object's class, or *no object*) plus a box loss, `5 × |box − right box|` summed over the 4 numbers, for every matched row.
3. **Backward pass.** Each head turns its loss into a gradient at its own rows (row 0, rows 1–2, rows 3–18). Below that point, the encoder is shared, so the three tasks' gradients **add up** in every weight, down to `W_patch`, the [CLS] and [DET] rows and the position table.
4. **Update** with **Adam**, the optimizer used to train ViTs: it keeps running averages of each weight's gradient and squared gradient and steps by their ratio. The learning rate starts at 0.01 and shrinks to 0 along a cosine curve.

**Hungarian matching.** The [DET] rows have no fixed order, so which row should learn which object? Try every way to pair rows with objects and keep the cheapest, where the cost of a pair is `−p(the object's class) + 5 × |box − right box|`. This is the matching of DETR; with 2 rows there are only 2 pairings to try. Because the best pairing is chosen anew in every step, the rows are free to specialize: in 84% of the test images with two objects, [DET1] ends up taking the upper object.

`train(model, train_set)` repeats this 2,500 times (80,000 images, about 40 passes over the training set) and takes about a minute:

![The four losses during training, on a log scale](images/training.png)

The pixel and class losses fall fastest; the boxes are the slowest, as in real detection transformers. The tests check `backward` against finite differences for every weight table.

### 12. Inference

```python
trace = model.forward(image)       # one pass
answer = predict(trace)            # the class, the mask and the [DET] rows that found something
```

Inference is short: **one forward pass**, then each head's output becomes an answer: the most likely class; the most likely class of every pixel; and every [DET] row whose most likely class is not *no object*, with its box. There is **no loop and no KV cache**: a language model writes one word per pass and caches every word's keys and values to avoid recomputing them, but a ViT gets the whole image at once.

On the first 12 test images (not hand-picked; dashed gray = the right boxes):

![The model's answers for 12 test images: class, mask colors and boxes](images/predictions.png)

On all 300 test images, which the model never trained on:

| Task | Measure | Result |
|---|---|---|
| Classification | images with the right class | 99.3% |
| Segmentation | pixels with the right class | 99.4% |
| Segmentation | mean IoU over the 4 pixel classes | 0.96 |
| Detection | objects found with the right class and IoU ≥ 0.5 (recall) | 86.8% |
| Detection | boxes that are right (precision) | 88.2% |

**IoU** (intersection over union) is the overlap of two areas divided by the area covered by either. Real benchmarks use the same ideas: top-1 accuracy on ImageNet, mean IoU on ADE20K, average precision on COCO.

### 13. Training vs inference

| | Training | Inference |
|---|---|---|
| Input | batches of images with their right answers | one new image |
| Forward pass | the same | the same |
| Afterwards | three losses → backward pass → Adam update | read the answers: argmax, drop *no object* |
| Weights | change every step | fixed |
| Hungarian matching | yes, to score the [DET] rows | no |
| Loop or KV cache | no | no |

### 14. The shapes, step by step

| Step | What happens | Shape afterwards |
|---|---|---|
| 1 | the image | `(8, 8)` |
| 2–3 | cut into 16 patches of 2×2, flatten each | `(16, 4)` |
| 4 | × `W_patch` | `(16, 12)` |
| 5 | put [CLS], [DET1], [DET2] on top | `(19, 12)` |
| 6 | add the position vectors | `(19, 12)` |
| 7 | layer norm | `(19, 12)` |
| 8 | **every head** makes Q, K and V | `(19, 6)` each |
| 9–10 | **every head** scores every pair (no mask), softmax | `(19, 19)` per head |
| 11 | **every head** mixes its V rows | `(19, 6)` per head |
| 12–14 | glue the heads, × `W_o`, add back | `(19, 12)` |
| 15–17 | layer norm, 12 → 24 → ReLU → 12, add back | `(19, 12)` |
| 18–20 | block 2: the same with its own weights | `(19, 12)` |
| 21 | layer norm, split the rows | `(1, 12)` + `(2, 12)` + `(16, 12)` |
| 22 | [CLS] → class probabilities | `(3,)` |
| 23–24 | [DET] rows → class probabilities and boxes | `(2, 4)` and `(2, 4)` |
| 25 | patch rows → pixel probabilities → mask | `(8, 8, 4)` → `(8, 8)` |

### 15. From this toy to real models

| | This toy | ViT-Base/16 | DETR | YOLOS | SETR, Segmenter |
|---|---|---|---|---|---|
| Job | all three | classification | detection | detection | segmentation |
| Image → rows | 2×2 patches | 16×16 patches | a CNN's feature map | 16×16 patches | 16×16 patches |
| Extra rows | [CLS], 2 × [DET] | [CLS] | 100 object queries, in a decoder | 100 [DET] tokens | none (Segmenter: one per class) |
| Readout | 3 small heads | [CLS] → 1,000 classes | class + box per query | class + box per [DET] token | per patch → upsampled mask |
| Matching | Hungarian | — | Hungarian | Hungarian | — |

The recipe is the same everywhere: cut the image into patches, turn them into rows, let attention mix the rows, and read the answer from the right rows.

### 16. What this toy simplifies

- Tiny grayscale images of three synthetic shapes, at most 2 objects, all of one class per image.
- No biases in the linear layers, and layer norm without a learned gain or bias.
- ReLU instead of GELU; no dropout, no data augmentation, no weight decay.
- Detection uses the class and L1 box losses of DETR but not its GIoU loss, and the *no object* class is not down-weighted.
- One encoder trained on three jobs at once, which real systems rarely do; DETR also has a decoder between the encoder and the heads.
- The segmentation head predicts every pixel directly instead of upsampling a coarse patch grid.

## Further reading

- Dosovitskiy et al., 2020, [*An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*](https://arxiv.org/abs/2010.11929): the Vision Transformer.
- Carion et al., 2020, [*End-to-End Object Detection with Transformers*](https://arxiv.org/abs/2005.12872): DETR, object queries and Hungarian matching.
- Fang et al., 2021, [*You Only Look at One Sequence*](https://arxiv.org/abs/2106.00666): YOLOS, detection with [DET] tokens in a plain ViT.
- Zheng et al., 2021, [*Rethinking Semantic Segmentation from a Sequence-to-Sequence Perspective with Transformers*](https://arxiv.org/abs/2012.15840): SETR.
- Strudel et al., 2021, [*Segmenter: Transformer for Semantic Segmentation*](https://arxiv.org/abs/2105.05633).
- Vaswani et al., 2017, [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762): the original Transformer.
- The companion repository, [*Transformer, step by step*](https://github.com/mntalha/transformer-step-by-step): the same machinery for language, with a KV cache.
