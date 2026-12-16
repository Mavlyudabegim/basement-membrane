# 1.12 AI-Powered Basement Membrane Segmentation and Quantification

**Challenge by the Charité – Universitätsmedizin Berlin** · ML in Microscopy Hackathon 2026

Contacts: Sara Timm (sara.timm@charite.de), Christoph Koch (christoph.koch@hu-berlin.de)

## The challenge

Develop a proof of concept for the automated segmentation of basement membranes in electron micrographs of human
lung tissue, and for their morphological analysis. Beyond the segmentation we are particularly interested in
quantifying structural features: **thickness, continuity, local interruptions and irregularities**.

The goal is to develop an AI model that can:

1. reliably detect basement membranes,
2. segment them at pixel level,
3. quantify their thickness and continuity,
4. identify interruptions and structural irregularities, and
5. potentially discover previously unrecognised morphological patterns.

**The central question:** can artificial intelligence learn not only to recognise basement membranes, but also to
quantify their structural changes automatically and reveal new morphological patterns across different organs?

- **Input:** conventional transmission electron microscopy (TEM) images and three-dimensional serial block-face
  scanning electron microscopy (SBF-SEM) data of biological tissue, starting with human lung tissue.
- **Expected output:** automated segmentation of basement membranes and a quantitative analysis of their thickness,
  continuity and morphological features, potentially revealing patterns that have not been recognised before.

**You do not need a background in biology or histology to take part.** The essential point is that the basement
membrane is a thin, anatomically defined structure that can be identified in electron micrographs by its
**location, shape and electron density**. The sections below give the background.

## 1. What is a basement membrane?

The basement membrane is a specialised, thin layer of extracellular matrix (ECM) that separates and connects cells
with the surrounding tissue. It gives structural support, anchors cells to the underlying tissue and forms an
important interface between tissue compartments.

Its structure and composition change in many diseases: it may become thickened, thinned, irregular or
discontinuous. In cancer, the disruption of the basement membrane is the decisive criterion for the transition from
carcinoma in situ to invasive carcinoma: as long as the tumour cells stay confined to the epithelium and the
basement membrane is intact, no invasive growth has occurred.

The term *basement membrane* comes from light microscopy. At the ultrastructural level seen in electron microscopy
it consists of two main components:

- the **basal lamina**, made of the *lamina rara* (also called *lamina lucida*) and the *lamina densa*, and
- the **fibroreticular lamina** (*lamina fibroreticularis*), which lies beneath the basal lamina and connects it to
  the surrounding connective tissue.

## 2. What does a basement membrane look like in electron microscopy?

In transmission electron microscopy (TEM) the basement membrane usually appears as a thin, elongated band along the
basal surface of cells. Three ultrastructural components are classically distinguished:

| Layer | Appearance in TEM | Position |
|---|---|---|
| Lamina rara / lamina lucida | relatively electron-lucent (bright) | next to the cell surface |
| Lamina densa | darker, electron-dense and fairly compact | beneath the lamina rara |
| Lamina fibroreticularis (reticular lamina) | more fibrous; appearance and thickness vary with the tissue | beneath the basal lamina, joining it to the connective tissue |

How visible and distinct these layers are depends on the tissue type and on how the sample was prepared for
electron microscopy.

> **Important**
> 1. In many electron micrographs the basal lamina is the most readily identifiable part of the basement membrane;
>    the fibroreticular lamina may be indistinct or hard to separate from the surrounding connective tissue.
> 2. Not all three components are clearly visible in every image. Their appearance depends on the tissue, sample
>    preparation, staining and resolution. Often the basement membrane appears as a single dark band rather than
>    three distinguishable layers.

Schematic drawings and further micrographs of the layers can be found in:

- Junqueira, L. C., Carneiro, J. (1986). Epithelgewebe. In: *Histologie*. Springer, Berlin, Heidelberg.
  [doi:10.1007/978-3-662-07782-5_6](https://doi.org/10.1007/978-3-662-07782-5_6) — a schematic of the layers
  (lamina rara externa, lamina densa, lamina rara interna, lamina fibroreticularis, collagen fibres) as seen in light
  and electron microscopy.
- Vaccaro, C. A., Brody, J. S. (1981). Structural features of alveolar wall basement membrane in the adult rat lung.
  *J. Cell Biol.* 91(2 Pt 1): 427–437. [doi:10.1083/jcb.91.2.427](https://doi.org/10.1083/jcb.91.2.427),
  PMID 7198126, [PMC2111956](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC2111956/) — Figure 1 shows the alveolar
  and capillary basement membranes of the alveolar wall and their layers at high magnification.

## 3. Where are basement membranes found?

Basement membranes occur throughout the body, wherever epithelial or endothelial cells meet the underlying
connective tissue. Their thickness, composition and ultrastructural appearance vary with the organ and tissue type.

For this challenge the **human lung** is particularly relevant. In the lung, basement membranes are especially thin
in the **blood–air barrier**, where they help keep the diffusion distance short enough for efficient gas exchange.
There the basement membranes of the alveolar epithelium and of the capillary endothelium lie close together and
often fuse, forming a particularly thin basement membrane.

### Lung: the alveolar basement membrane

The lungs contain millions of tiny air sacs, the alveoli, in which oxygen and carbon dioxide are exchanged between
air and blood. A basement membrane lies beneath the alveolar epithelial cells, and another beneath the endothelial
cells lining the adjacent capillaries. At the thinnest parts of the blood–air barrier these two basement membranes
can merge into a single shared layer.

![Figure 1](figure1_lung_basal_lamina.jpg)

**Figure 1. A representative electron micrograph from the challenge's image pool.** Left: overview of an alveolar
septal region of a human lung (scale bar 1000 nm). The region outlined in red is shown enlarged on the right (scale
bar 500 nm), where the two components of the basal lamina are visible: the electron-lucent lamina rara and the
electron-dense lamina densa (arrowheads).

## 4. Points to keep in mind when developing the AI

- **Not every dark line is a basement membrane.** Other structures, such as collagen fibres and cell membranes, can
  look similar.
- **Anatomical context helps** to identify the right structure.
- Basement membranes naturally **vary in thickness and appearance** between organs.
- **Image quality, contrast, magnification and sample preparation** all influence the segmentation.
- **Start with the basal lamina.** For a first segmentation it can help to focus on the basal lamina, which is
  usually easier to identify than the whole basement membrane; the fibroreticular lamina may be hard to separate
  from the surrounding connective tissue.

## 5. The data

The challenge provides conventional TEM images and SBF-SEM data of human lung tissue:

| Parameter | TEM | SBF-SEM |
|---|---|---|
| Imaging technique | Conventional TEM | Serial block-face SEM (SBF-SEM) |
| Image dimensions | 2048 × 2105 px | 4638 × 4068 px |
| Pixel size (x / y) | 15.61 nm | 7 nm |
| Spatial sampling | 64.06 px/µm | 142.86 px/µm |
| Physical dimensions | 31.97 × 32.86 µm | 32.47 × 28.48 µm |
| Section thickness | approx. 70 nm | approx. 70 nm |
| Image type | 8-bit greyscale | 8-bit greyscale |
| File size | 4.1 MB | 18 MB |

Pixels are square: one pixel is 15.61 nm × 15.61 nm in the TEM images and 7 nm × 7 nm in the SBF-SEM images, so
thickness measurements in nanometres need the pixel size of each modality.

### File format

Please use the example Jupyter notebook in this upload to see how to load the data and extract images and masks from them (not all images have masks stored with them). 

## Contact

Sara Timm, Charité – Universitätsmedizin Berlin, sara.timm@charite.de
