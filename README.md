# object-detection-from-scratch

An object detector written from scratch in PyTorch and trained from scratch on a laptop, with the code that scores
it written out too: overlap, non-maximum suppression and average precision, each checked against a slower version
of itself. It finds the heads of cats and dogs in photographs and says which is which.

On photographs it never saw it reaches an average precision of 94.3% at the usual overlap of one half, and 62.4%
averaged over overlaps from 0.5 to 0.95. On mosaics of four photographs, where the heads are half the size and
four to a scene, it reaches 83.9% and 44.5%. The network has 0.8 million parameters, no pretrained weights, and
trains in a few minutes. What made it work was not the network: cropping and relighting the training photographs
is worth 19 points, and a detector never shown a small head finds a third of them.

## Results

![Precision against recall for cat and dog heads; average precision against the overlap required; average
precision with one thing changed at a time; and four ways of turning the output into boxes](docs/overview.png)

The data is the 3,686 photographs of the Oxford-IIIT Pet dataset that have a box round the animal's head, at 128 by
128 pixels: 2,800 to train on, 300 to choose settings, and 586 for the scores below (191 cat heads and 395 dog
heads). A head is typically 51 pixels across. The mosaics are 300 scenes built from the test photographs, 1,200
heads at half that size.

| | Single photographs | Mosaics of four |
|---|---|---|
| Average precision at overlap 0.5 | **94.3%** | **83.9%** |
| at overlap 0.75 | 73.6% | 43.6% |
| averaged over overlaps 0.5 to 0.95 | **62.4%** | **44.5%** |
| Cat heads, at 0.5 | 95.5% | 86.1% |
| Dog heads, at 0.5 | 93.1% | 81.7% |
| Heads found with overlap 0.5 or more | 95.9% | 89.8% |
| ... the smaller half of the heads | 92.8% | 83.3% |
| ... the larger half | 99.0% | 96.2% |

**One thing changed at a time.** Average precision at overlap 0.5, and averaged over 0.5 to 0.95:

| Detector | Single: at 0.5 | Single: 0.5 to 0.95 | Mosaics: at 0.5 | Mosaics: 0.5 to 0.95 |
|---|---|---|---|---|
| As built | **94.3%** | **62.4%** | **83.9%** | **44.5%** |
| No cropping or relighting in training | 74.9% | 40.2% | 60.7% | 26.7% |
| Never shown a mosaic in training | 90.4% | 56.7% | 39.5% | 17.8% |
| Centres snapped to the middle of a cell | 93.4% | 58.6% | 83.2% | 39.7% |
| A quarter of the training photographs | 83.7% | 49.1% | 71.0% | 34.2% |

**Turning the output into boxes,** on the mosaics:

| How | Average precision at 0.5 | 0.5 to 0.95 | Boxes a scene |
|---|---|---|---|
| Peaks of the centre map, the 20 best | 83.9% | 44.5% | 10.3 |
| Every cell, the 100 best | 63.2% | 37.2% | 71.6 |
| Every cell, then non-maximum suppression at 0.3 | 84.5% | 44.7% | 11.1 |
| ... at 0.5 | 84.4% | 44.8% | 16.2 |
| ... at 0.7 | 82.8% | 45.0% | 34.6 |

**Against two things that are not this detector,** on the single photographs:

| | Average precision at 0.5 |
|---|---|
| This detector, cat heads | 95.5% |
| OpenCV's ready-made cat-face cascade, on the photographs at full size | 23.9% |
| The average training box, drawn on every photograph | 2.1% |

- **Cropping and relighting the training photographs matters most.** With 2,800 photographs the network memorises
  them: without the random crops and lighting it reaches 74.9% where the full recipe reaches 94.3%.
- **A detector finds the sizes it was shown.** Trained on single photographs only, it still scores 90.4% on single
  photographs and 39.5% on mosaics, where it finds 32% of the smaller heads. Mixing mosaics into training costs
  nothing on single photographs and takes the mosaics to 83.9%.
- **Where in its cell a centre lies matters for tight boxes, not loose ones.** The output grid is 4 pixels wide.
  Without the learned offset the score at overlap 0.5 hardly moves (93.4% against 94.3%), but averaged up to 0.95
  it falls from 62.4% to 58.6%, and from 44.5% to 39.7% on the mosaics, where 4 pixels is a larger share of a head.
- **Peaks do the work of non-maximum suppression.** Keeping only cells that beat their eight neighbours gives
  83.9%; taking every cell and suppressing overlapping boxes gives 84.5%. Doing neither gives 63.2%, because the
  same head is then reported by several cells, and each repeat counts as a miss.
- **The score depends heavily on the overlap asked for.** 94.3% at one half, 73.6% at three quarters and 10.3% at
  0.9. At this size an overlap of 0.9 allows a box to be about 3 pixels out in all.
- **A quarter of the photographs** gives 83.7% and 49.1%: more data would still help.
- **The ready-made cascade is far behind, with a caveat.** It was built for faces seen from the front and marks the
  face, where this dataset marks the whole head, so some of its right answers overlap by less than half. At an
  overlap of 0.3 it reaches 39.3%.

## How it works

1. **The detector** ([`detect/model.py`](detect/model.py)) has no anchor boxes, in the manner of CenterNet (Zhou
   et al., 2019). A small convolutional network goes down to a sixteenth of the resolution, to see a whole head,
   and back up to a quarter, to place it. For every cell of that 32 by 32 grid it outputs how likely the cell
   holds the centre of a cat's head and of a dog's, how wide and tall the head is, and where in the cell the
   centre lies.
2. **Training targets** ([`detect/boxes.py`](detect/boxes.py)). Each head puts a 1 at its centre cell and a bell
   round it, wider for larger heads, so that near misses are penalised less. The centre maps are trained with a
   focal loss (Lin et al., 2017), which keeps the thousand empty cells from drowning the few full ones; size and
   offset are trained only at the centres.
3. **Scenes** ([`detect/data.py`](detect/data.py)). Almost every photograph has exactly one head, which would make
   a poor test of a detector. Half the training scenes are mosaics of four photographs at half size. Every
   photograph is also mirrored at random, cropped to a random window of 60% to 100% of each side, and relit.
4. **From maps to boxes.** A cell counts if no neighbour of the same class scores higher; the 20 best are kept.
   Non-maximum suppression is implemented as well, to compare.
5. **Scoring** ([`detect/metrics.py`](detect/metrics.py)). Detections of a class are taken from the most to the
   least confident; each is a hit if it overlaps a not-yet-claimed true box by enough, and a miss otherwise.
   Average precision is the area under the resulting precision-recall curve. Everything is scored on the CPU.

## Limits

- **One kind of object at one or two scales.** Heads of pets, one to a photograph or four to a mosaic. The mosaics
  crowd the scene without ever overlapping two heads, which real crowds do.
- **128 pixels a side, stretched.** Photographs are resized without keeping their shape.
- **No pretrained weights and 2,800 photographs.** A detector fine-tuned from a large pretrained network would do
  better; none is compared here.
- **Each detector trained once.** Differences of a point or so between rows are within what a second seed might
  move.
- **The comparison with the cascade is rough,** for the reason given above.

## Run it

Python 3.9 or later.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
```

The tests need no data. To train, download `images.tar.gz` and `annotations.tar.gz` of the
[Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) (about 800 MB) and unpack them into
`../datasets/oxford-pets`, so that `images/` and `annotations/xmls/` sit there.

```bash
python3 train.py --run main        # or no-jitter, single-only, no-offset, quarter; under ten minutes each
python3 evaluate.py                # every trained run, and the baselines
python3 scripts/plot.py
```

## Tests

23 tests. Boxes: overlap on known boxes and against counting pixels; suppression against a plain loop, and keeping
classes apart; decoding undoing the targets; targets peaking only at centres; peaks dropping a centre's neighbours.
Scoring: average precision worked by hand; one thing found twice counting once; perfect and empty detectors; a
shifted box passing loose thresholds only; confident misses costing more than unsure ones. Scenes: reading an
annotation file; the split sharing no photograph; a mosaic putting each box on its own square; mirroring and
jitter moving boxes with the picture; batches and fixed scenes. The network: its output maps; the loss being lowest
at the right answer; learning to find squares; saving; the schedule and the runs.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). The Oxford-IIIT Pet dataset is by Parkhi, Vedaldi, Zisserman and Jawahar (2012) and
is not included; no photograph from it appears in this repository.
