# Third-party software and data

WasteVision includes its editable application source and a private Windows x64
CPython runtime. The included software retains its respective copyright and
license notices. Dependency versions are recorded in `requirements.lock.txt` and
`runtime/BUILD_INFO.json`. Full notices supplied by wheels remain in each
package's `*.dist-info` directory and, where supplied, its `licenses` directory.

| Component | License / source |
| --- | --- |
| CPython 3.12.10 | Python Software Foundation license; `runtime/LICENSE.txt`; https://www.python.org/downloads/release/python-31210/ |
| Microsoft Visual C++ v14 minimum runtime 14.52.37029 | Microsoft software license terms; `runtime/MSVC-LICENSE.txt` and the original `runtime/MSVC-LICENSE.docx`; app-local DLLs extracted from Microsoft's signed official redistributable, source and SHA256 in `runtime/BUILD_INFO.json`. These files have their own terms and are not licensed under the application's AGPL. |
| Ultralytics 8.3.221 and YOLO11 model implementation / pretrained weights | GNU Affero General Public License v3.0 (AGPL-3.0), or a separately obtained Ultralytics Enterprise license; https://github.com/ultralytics/ultralytics and https://www.ultralytics.com/license |
| PyTorch 2.7.1 CPU | BSD-style license and bundled third-party notices; https://github.com/pytorch/pytorch |
| torchvision 0.22.1 CPU | BSD-3-Clause and bundled third-party notices; https://github.com/pytorch/vision |
| NumPy | BSD-3-Clause and included third-party notices; https://numpy.org/ |
| SciPy | BSD-3-Clause and included third-party notices; https://scipy.org/ |
| OpenCV Python | Apache-2.0 and bundled third-party notices; https://github.com/opencv/opencv-python |
| Pillow | MIT-CMU / HPND and included third-party notices; https://python-pillow.org/ |
| Matplotlib, bundled DejaVu fonts | Matplotlib license and font-specific notices; https://matplotlib.org/ |
| PyYAML | MIT; https://pyyaml.org/ |
| Requests | Apache-2.0; https://requests.readthedocs.io/ |
| Other transitive dependencies | See installed distribution metadata, license files, and `requirements.lock.txt`. |

The application is distributed with source under AGPL-3.0 to match its use of
Ultralytics. AGPL obligations, including applicable source availability
requirements, continue to apply when redistributing or modifying this package.
An Enterprise license is a separate arrangement and is not included here.

## Dataset and images

TACO (Trash Annotations in Context) is by Pedro F. Proença, Pedro Simões,
and contributors: https://github.com/pedropro/TACO and http://tacodataset.org/.
Its code, annotations, and individual images can have different terms. Retain
the dataset's original attribution and per-image license/source information
distributed with the prepared data. Do not assume the software license grants
rights to all images. See the dataset manifest and attribution files for the
specific images included in this package.

The v3 extension uses TACO's `annotations_unofficial.json`, containing upstream
human-submitted labels without central review. Referenced photographs include
files retrieved from OpenLitterMap-hosted
`olm-s3.s3.eu-west-1.amazonaws.com` URLs. Local quality control used model-assisted
review of supplied target crops and geometric/category checks. This review does
not establish independent human verification or exhaustive scene annotation:
incorrect or incomplete labels and unlabeled target objects can remain. Original
source/download URLs and available per-image license IDs are retained in
`data/dataset/provenance.json`; photograph rights and attribution remain specific
to each source image.

The fetched upstream TACO annotation metadata does not supply a complete,
verified per-image license record. Source URLs and available attribution are
retained; their presence alone does not establish redistribution rights.
Check the rights for the images you intend to redistribute. The application,
runtime, training code, and trained weights can be supplied separately from
the optional image dataset.

Reference: Pedro F. Proença and Pedro Simões, "TACO: Trash Annotations in
Context for Litter Detection," 2020, https://arxiv.org/abs/2003.06975.

## V4 additional dataset sources and annotation changes

### PackWISE v2

PackWISE: *Packaging Waste Instance Segmentation Dataset for Model Training and Evaluation*, L. Roming, S. Rueger, M. Kalb and F. Beutler (2025), is available from the author's [Fraunhofer Fordatis record](https://fordatis.fraunhofer.de/handle/fordatis/463.2). The included source README specifies [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). It credits packaging samples supplied by Lobbe RSW GmbH in Iserlohn, Germany, within the BMFTR-funded K3I-Cycling project (033KI201).

WasteVision changes the source data organization and annotations: source COCO bounding boxes are projected into the three canonical classes and normalized YOLO format; shared-Probe/recording groups replace the publisher's random frame split; training/validation photos are resized to 2048 pixels while test JPEG bytes are retained. A uniform split-blind semantic audit by two AI agents covers 882 candidate annotations and excludes 33 clearly incompatible object annotations while retaining ambiguous material cases under the publisher's label. This is AI-assisted curation of publisher annotations, not independent human material verification. These are local dataset adaptations, not publisher-endorsed annotations. Original source identities, the source archive hash, exclusions and output label hashes are retained with provenance. No new photograph is claimed for a generated crop or augmentation.

Retain the source attribution, source URL, CC BY 4.0 link, source README and a description of these adaptations when redistributing the PackWISE-derived dataset. Dataset licensing is separate from the licenses of the application, model code, weights and bundled runtime.

### WaRP-D

WaRP-D is provided by the [AIRI-Institute/WaRP project](https://github.com/AIRI-Institute/WaRP). Its official README links the original [Kaggle distribution by parohod](https://www.kaggle.com/datasets/parohod/warp-waste-recycling-plant-dataset), whose preserved metadata identifies the dataset license as **CC0: Public Domain** ([CC0 legal text](https://creativecommons.org/publicdomain/zero/1.0/)). The repository itself contains no separate LICENSE file; the creator-linked metadata receipt is the basis for this dataset-license statement. A third-party mirror's license was not used as substitute authorization.

Reference: Dmitry Yudin, Nikita Zakharenko, Artem Smetanin, Roman Filonov, Margarita Kichik, Vladislav Kuznetsov, Dmitry Larichev, Evgeny Gudov, Semen Budennyy and Aleksandr Panov, *Hierarchical waste detection with weakly supervised segmentation in images from recycling plants*, Engineering Applications of Artificial Intelligence 128 (2024), 107542, [doi:10.1016/j.engappai.2023.107542](https://doi.org/10.1016/j.engappai.2023.107542).

WasteVision retains selected original detection images and adapts their real bounding boxes to the canonical plastic-bottle/food-and-drink-can scope. Capture-day/site grouping, duplicate quarantine and conservative whole-frame exclusions are local preparation steps. Ordinary paper/cardboard is unannotated in this source, so WaRP rows require class 2 classification-loss masking during training and bottle/can-only supplementary evaluation. Preserve the source README, creator-linked license metadata receipt, original annotation identities, transformations, exclusion receipts and file hashes with redistribution of these prepared files.

A uniform split-blind semantic review of all 383 retained WaRP can annotations by the two AI agents found no clear incompatible product, so it changed no labels or frozen hashes. This does not establish independent human annotation verification. Reference-label review across held-out crops was explicitly permitted before V4 training; model test predictions and scores remained excluded from candidate/checkpoint ranking. A separate declared main-test veto determines publication acceptance after selection.

These V4 source-license receipts apply to the identified new datasets. They do not replace or cure incomplete photograph-rights information in historical TACO material; the earlier TACO notice and per-image provenance remain applicable.


## V5 additional dataset sources and annotation changes

These notices add to the existing V4 notices. They do not replace software or model licensing, per-image provenance, or the historical TACO rights limitations above. Only the identified prepared subsets are added; raw development archives and quarantined files are not part of the accepted training dataset.

### CLICK Trash Dataset, Mendeley Data version 2

**Manjit Baishya (2026), CLICK Trash Dataset, version 2, Mendeley Data, [doi:10.17632/htcvvz6fm2.2](https://doi.org/10.17632/htcvvz6fm2.2)**. Source: [publisher dataset record](https://data.mendeley.com/datasets/htcvvz6fm2/2). The preserved publisher metadata identifies the archive and [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) license. The publisher notes that separately identified third-party content can require additional permission. No publisher endorsement is implied.

The admitted archive has SHA256 `902fd9665e3ca84222540ed5071d6a6d114ec09e785c2f174509b28fbd2e2d42` and publisher file ID `811798c3-3f08-4101-ad81-1d2564c91446`. The actual source is publisher version 2, irrespective of the source COCO metadata's `info.version` string. An unfinished license placeholder and conflicting older DOI in repository documentation are not the redistribution basis.

WasteVision adaptations: source COCO object boxes are projected to the three canonical classes and normalized YOLO coordinates; ambiguous or incompatible taxonomy cases receive documented annotation exclusions or whole-image quarantine; same-capture export variants and missing-EXIF files are excluded; capture-day groups replace the publisher's random split; train/validation images are resized to a 2048-pixel maximum side; test JPEG bytes remain unchanged. The admitted subset has 733 photographs (440 train, 146 validation, 147 test). Taxonomy review is AI-assisted and does not establish independent human material or completeness verification. These local adaptations are not publisher-endorsed annotations.

Retain this attribution, the publisher URL, CC BY 4.0 link, indication of adaptations, source license metadata, original image/annotation identities, frozen grouping and curation records, and output hashes when redistributing the CLICK-derived dataset.

### Drinking Waste Classification, official Kaggle version 2

**Arkadiy Serezhkin, [Drinking Waste Classification](https://www.kaggle.com/datasets/arkadiyhacks/drinking-waste-classification), version 2**. Preserved metadata from the creator's official Kaggle distribution identifies the license as **CC0: Public Domain** ([CC0 text](https://creativecommons.org/publicdomain/zero/1.0/)). The creator acknowledges image contributions from **Gary Thung and Mindy Yang's TrashNet**; this provenance acknowledgment is retained. Creator metadata and original source identities remain with the prepared data.

WasteVision selects the 1,059-photo can branch for training only, retains its real source detection boxes, maps them to canonical food/drink cans, clips 35 source boxes to image bounds, and records AI-assisted whole-frame/source-label review. Classification-only whole-image boxes are not invented. Many photographs show repeated views of the same physical cans; distinct image files are not independent object instances. Bottle/can supervision is known; paper/cardboard completeness is unknown and is masked during training. This source adds no independent validation/test cohort and provides no model-accuracy guarantee.

### D.Waste / Post-Event Waste, official Kaggle version 3

**Suman Kunwar, Post-Event Waste: Real-World 7-Class Detection, version 3**. Sources: [official creator Kaggle distribution](https://www.kaggle.com/datasets/sumn2u/posteventwaste) and [D.Waste dataset page](https://www.dwaste.live/dataset/). Preserved creator/distribution metadata identifies [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/). No creator endorsement is implied.

WasteVision adaptations: select 50 training photographs from the 59-frame source; exclude nine whole frames; remove two source Metal boxes depicting a plastic bottle and a glass bottle; retain 233 reviewed food/drink-can boxes using source coordinates clipped to image bounds; project to canonical class 1 and normalized YOLO format; retain ten can-negative photos. Only can coverage is declared known following AI-assisted source-label review. Both bottle and paper/cardboard labels remain unknown and are masked during training. Broad source material classes are not treated as complete three-class annotations. No missing individual boxes are fabricated from group annotations.

The adapted D.Waste annotation subset/projection is made available under **CC BY-SA 4.0**. Retain the creator attribution, source links, CC BY-SA 4.0 link, indication of these changes, preserved source metadata, source identities, review/exclusion records, and output hashes. Follow the license's attribution and ShareAlike terms for sharing this adapted material. This statement applies to the identified D.Waste-derived material; it does not change the licenses of unrelated datasets or bundled software. The source photographs retain their source CC BY-SA 4.0 notice. Review is AI-assisted, not independent human certification.

### Preservation of earlier notices

All existing V4 notices, including PackWISE attribution, the creator-linked WaRP license basis, and the historical TACO per-image rights limitations, remain applicable. The above receipts identify the new source distributions and local adaptations; their presence does not certify rights for unrelated historical images. Dataset counts describe prepared source photos and supervision, rather than measured V5 recognition accuracy.



## Optional NVIDIA CUDA runtime

The optional `runtime-gpu/` environment contains Python3.12.10 for Windows x64, PyTorch2.7.1+cu128 and torchvision0.22.1+cu128. The original `runtime/` CPU environment remains separate. No system Python, pip installation, CUDA Toolkit or compiler is needed for this application's normal inference and training workflows. GPU operation requires compatible NVIDIA hardware and an installed compatible NVIDIA driver; the driver is not included.

PyTorch is distributed under its BSD3-Clause license together with the third-party notices supplied by the wheel. Preserve the complete files at `runtime-gpu/Lib/site-packages/torch-2.7.1+cu128.dist-info/LICENSE` and `NOTICE`. torchvision's complete license is at `runtime-gpu/Lib/site-packages/torchvision-0.22.1+cu128.dist-info/LICENSE`. Existing Python, MSVC and other dependency notices also remain in the copied environment.

The runtime includes NVIDIA CUDA12.8 application libraries and cuDNN9.7.1.26. NVIDIA components remain under their own applicable licenses; they are not relicensed under the application's or PyTorch's license. The corresponding official license documents and cuDNN acknowledgments are archived at:

- `runtime-gpu/licenses/NVIDIA-CUDA-12.8-EULA.html` — https://docs.nvidia.com/cuda/archive/12.8.0/eula/index.html
- `runtime-gpu/licenses/NVIDIA-cuDNN-9.7.1-EULA.html` — https://docs.nvidia.com/deeplearning/cudnn/backend/v9.7.1/reference/eula.html
- `runtime-gpu/licenses/NVIDIA-cuDNN-9.7.1-ACKNOWLEDGEMENTS.html` — https://docs.nvidia.com/deeplearning/cudnn/backend/v9.7.1/reference/acknowledgements.html

These application libraries are included as dependencies of WasteVision. Static development `.lib` archives and transient Python bytecode are omitted. File SHA256 manifests record the shipped runtime bytes and archived legal documents.
