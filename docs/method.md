(method)=
# Method

The pipeline has four stages: the playing grid is located in the photograph, mapped to a fronto-parallel image, each of the 64 squares is cut out and classified, and the labels are assembled into a FEN string in the correct orientation. Only the classifier is learned; the geometric stages have no trained parameters, so their failures can be inspected directly ({numref}`fig-detection`).

## Board detection

After Gaussian smoothing (5 × 5 kernel) of the grey-level image, the Canny detector [@canny1986] with hysteresis thresholds 50 and 150 produces an edge map, and the progressive probabilistic Hough transform [@matas2000] extracts straight segments supporting lines $\rho = x\cos\theta + y\sin\theta$ [@duda1972]. The accumulator is quantised to 1 px and 1°, a line needs 60 votes, segments shorter than 4 % of the image size are discarded and gaps of up to 1 % are bridged.

A chessboard produces two families of nine regularly spaced lines, so it is where segments are densest. The segments are drawn into an empty image and dilated with a disc of 3 % of the image size, enough to join neighbouring grid lines but not the board with the surroundings. Of the connected components, the one containing the largest total segment length is taken as the board, and a quadrilateral is fitted to its convex hull by Douglas–Peucker simplification with a tolerance increased from 1 % to 10 % of the perimeter until four vertices remain. This quadrilateral includes the board's printed border and is only a first approximation.

It is refined in a coarsely rectified 800 × 800 px view. Summing the absolute horizontal Sobel response over rows gives a profile $p(x)$ with a peak at every vertical grid line, and likewise for the horizontal lines. The regular grid is modelled as a comb of nine teeth with start $a$ and length $L$, fitted by exhaustive search:

```{math}
:label: eq-comb
(a^*, L^*) = \arg\max_{a, L} \left[ \frac{1}{9}\sum_{i=0}^{8} \tilde{p}\left(a + \frac{i}{8}L\right) - \frac{1}{8}\sum_{i=0}^{7} p\left(a + \frac{2i+1}{16}L\right) \right],
```

where $\tilde p$ is the profile after a grey-level dilation of width 7, which tolerates a drift of ±3 px. The first term rewards edge energy on the teeth, the second penalises energy between them, so the comb cannot lock onto the board border, which has a strong edge but no regular structure behind it. The fitted combs give the grid corners in the coarse view, which are mapped back to the photograph by the inverse coarse homography. The result is the four corners $\mathbf{c}_0,\dots,\mathbf{c}_3$ of the playing grid, ordered clockwise from the upper-left one.

:::{figure} figures/detection.jpg
:label: fig-detection
:width: 100%

Board detection on a ChessReD photograph. Left: Hough segments (yellow), the quadrilateral fitted to the densest segment region (blue), the refined grid (green) and the square centres (red). Right: the Canny edge map.
:::

## Rectification and square crops

The four corners define the homography $\mathbf{H}$ that maps the board plane to a square image [@hartley2004]:

```{math}
:label: eq-homography
\lambda \begin{pmatrix} u \ v \ 1 \end{pmatrix} = \mathbf{H} \begin{pmatrix} x \ y \ 1 \end{pmatrix}, \quad \mathbf{H} \in \mathbb{R}^{3 \times 3}, \quad h_{33} = 1,
```

whose eight unknowns are determined exactly by four point correspondences. The grid is mapped to an 800 × 800 px square (100 px per board square) with a margin of 50 px filled by border replication. Each square is cut out as a window of side $100\,s$ px centred on it, where the crop scale $s \in [1, 2]$ is a parameter. The homography rectifies only the board plane: everything above it, that is every piece, is stretched away from the camera, and on oblique views the top of a piece can appear two squares behind its base ({numref}`fig-rectification`). A larger window captures more of the own piece but also more of the pieces behind it. Detection and warping (about 0.9 s per photograph on a CPU) do not depend on $s$ and are cached, so different crop scales cost only re-slicing.

:::{figure} figures/rectification.jpg
:label: fig-rectification
:width: 100%

The photograph of {numref}`fig-detection` after rectification (left) and its 64 crops at $s = 1.2$ (right). Tall pieces in the back ranks extend over two or three squares.
:::

## Orientation

Corner $\mathbf{c}_0$ is the upper-left corner of the image and may be any of a1, a8, h1 or h8. Let $k \in \{0,1,2,3\}$ be the number of clockwise quarter turns from the standard view (a8 upper left, white at the bottom) to the image order; labels and predictions are related by rotating the 8 × 8 label matrix by $k$ quarter turns.

*During preparation* of ChessReD the bounding boxes are known. The base point of each piece, at the horizontal centre and 90 % of the height of its box, is mapped into grid coordinates by the homography from the detected grid to $[0,8]^2$, and its integer part gives the square in image order. For each $k$ the fraction of pieces whose square agrees with the annotation is computed and the best $k$ is chosen. If its agreement is below 60 %, the grid is considered wrong and the photograph is excluded from training; otherwise the corners are shifted cyclically so that $\mathbf{c}_0$ is a8 ({numref}`fig-orientation-check`). The custom photographs all have $k = 2$.

*At inference* $k$ is estimated. In the standard view a square in row $r$ and column $c$ is light when $r+c$ is even, so comparing the mean brightness of the two square parities, measured in small patches at the square corners, decides between $k \in \{0,2\}$ and $k \in \{1,3\}$. Of the two candidates, the one with the larger difference between the mean rank of the black and of the white pieces is chosen. This rule is exact near the opening and can fail in endgames.

:::{figure} figures/orientation_check.jpg
:label: fig-orientation-check
:width: 100%

Four ChessReD boards photographed from different sides, after preparation, with the annotated position drawn on them (white pieces in red, black in blue). In each, a8 is in the upper-left corner.
:::

## Square classifier

Each crop is resized to 64 × 64 px and classified into 13 classes (empty and six piece types in two colours) by a small convolutional network with 0.80 million parameters ({numref}`tbl-cnn`). Pooling the final feature map to 4 × 4 rather than to a single value preserves the coarse spatial layout of the crop, where for example a king and a queen differ. An ImageNet-pretrained ResNet-18 [@he2016] with a new output layer is available as an alternative.

:::{table} Architecture of the square classifier for a 64 × 64 px input.
:label: tbl-cnn

| Layer | Output size | Parameters |
|---|---|---|
| 4 × [conv 3 × 3, batch norm, ReLU, max-pool 2 × 2] | 128 × 4 × 4 | 241,184 |
| Flatten, FC 2048 to 256, ReLU, dropout 0.4 | 256 | 524,544 |
| FC 256 to 128, ReLU, dropout 0.3 | 128 | 32,896 |
| FC 128 to 13 | 13 | 1,677 |
:::

The classes are strongly imbalanced, so the cross-entropy loss weights class $c$ by

```{math}
:label: eq-weights
w_c = \frac{13\, n_c^{-1/2}}{\sum_{j=1}^{13} n_j^{-1/2}},
```

where $n_c$ is the number of training crops of the class. Full inverse-frequency weighting would make one queen crop worth more than a hundred empty squares and destabilises training. Training uses AdamW [@loshchilov2019] (weight decay $10^{-4}$) and a one-cycle learning-rate schedule [@smith2019] with a peak of $2\cdot10^{-3}$ for 30 epochs, or $5\cdot10^{-4}$ for 15 epochs when a trained model is fine-tuned; a batch holds all 64 crops of four photographs, and the epoch with the highest validation accuracy on occupied squares is kept.

## Data augmentation

Augmentation should reproduce variation that test photographs contain and training photographs lack, without changing the class. Two levels are compared ({numref}`tbl-augmentation`). The *basic* level models the pipeline's own errors: the grid is never exact, so each crop is shifted by up to a tenth of a square, and illumination varies within and between photographs, so brightness and contrast are changed. Each crop is also rotated by a random multiple of 90°, because at inference the crops are cut before $k$ is known and a piece may lean in any of four directions.

The *full* level adds variation between cameras and chess sets. A horizontal flip together with the quarter turns produces all eight symmetries of the square and leaves the class unchanged, since pieces are mirror-symmetric and a knight is seen facing either way. Scaling the window by ±10 % models different piece sizes and errors in the size of the grid; blur and noise model defocus, motion and sensor noise in poor light.

Colour needs care, because it determines half of the label. The colour change is drawn once per photograph and applied to all of its crops, as a different set under a different light would be. It rotates the hue, scales the saturation and multiplies the channels by gains of unit mean. Hue and saturation are changed in the HSV representation, which keeps the value $V = \max(R, G, B)$, so the difference in lightness between the two sides survives while the set takes another colour ({numref}`fig-augmentation`). A set whose sides differ in hue but not in lightness cannot be learned this way: a crop is classified in isolation, and such a set would need a colour reference taken from the whole board.

:::{table} Augmentation of the training crops. Intensities are in $[0, 1]$; blur is measured at the 64 × 64 px input.
:label: tbl-augmentation

| Transformation | Range | Drawn per | Level | Models |
|---|---|---|---|---|
| Shift | ±10 px (0.1 square) | crop | basic | grid error |
| Rotation | multiple of 90° | crop | basic | unknown orientation $k$ |
| Gain, offset | $[0.7, 1.3]$, $[-0.1, 0.1]$ | crop | basic | illumination |
| Horizontal flip | probability 0.5 | crop | full | viewpoint |
| Scale of window | $[0.9, 1.1]$ | crop | full | piece and grid size |
| Gaussian blur | probability 0.5, $\sigma \in [0.3, 1.2]$ px | crop | full | defocus, motion |
| Gaussian noise | $\sigma \in [0, 0.04]$ | crop | full | sensor noise |
| Hue rotation | ±180° | photograph | full | colour of set and board |
| Saturation | factor $[0.6, 1.4]$ | photograph | full | colour of set and board |
| Channel gains | $[0.85, 1.15]$, mean 1 | photograph | full | colour of the light |
:::

:::{figure} figures/augmentation.jpg
:label: fig-augmentation
:width: 100%

Crops of a ChessReD photograph at $s = 1.2$ (left) and the same crops after one draw of the full augmentation at the network input size (right). The cream pieces have turned violet; the light and dark sides remain distinct.
:::
