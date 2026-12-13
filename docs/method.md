(method)=
# Method

The pipeline has four stages. It finds the playing grid in the photograph, warps the board to a top-down view, classifies the 64 squares and turns the labels into a FEN string in the right orientation. Only the classifier is learned. The geometric stages have no trained parameters, so each of their failures can be seen in an intermediate image ({numref}`fig-detection`).

:::{figure} figures/detection.jpg
:label: fig-detection
:width: 100%

Board detection. Left: Hough segments (yellow), board region (blue), refined grid (green) and square centres (red). Right: Canny edges.
:::

## Board detection

The board is where straight edges are densest, since it contributes two families of nine parallel lines. The Canny detector finds the edges in the photograph, and the Hough transform finds straight segments among them. The segments are drawn into an empty image and thickened until neighbouring grid lines merge. The region with the largest total segment length is taken as the board, and a quadrilateral is fitted to its outline.

This quadrilateral still includes the printed border around the playing area, so it is refined. The photograph is warped to a rough top-down view, and the edge strength in each column is summed into a profile with a peak at every vertical grid line. A *comb* of nine equally spaced teeth is then slid and stretched along this profile until its teeth sit on the peaks and the gaps between the teeth fall on empty board. The gaps are important, because they stop the comb from locking onto the border, which has a strong edge but no regular lines behind it. The same fit on the rows gives the horizontal grid lines, and together they give the four corners of the playing grid.

## Top-down view and square crops

The four corners define a homography, a perspective warp that maps the board to a square top-down image. Each square is then cut out with a margin around it and scaled to 64 × 64 px. The *crop scale* $s$ sets the margin: at $s = 1.2$ the window is 1.2 times the side of a square. The warp is exact only for the board plane. Everything above it is stretched away from the camera, so on an oblique view the top of a tall piece falls one or two squares behind its base ({numref}`fig-rectification`).

:::{figure} figures/rectification.jpg
:label: fig-rectification
:width: 100%

The photograph of {numref}`fig-detection`, rectified and cut into crops at $s = 1.2$. Tall pieces reach into the squares behind them.
:::

## Orientation

The detected grid starts at an arbitrary corner, so the board may appear turned by a quarter, half or three-quarter turn. Training and inference find the turn differently.

*In training*, the piece boxes of ChessReD2K are known. The foot of every box is projected onto the detected grid, and the turn that puts most pieces on their annotated squares is chosen ({numref}`fig-orientation`). If no turn puts at least 60 % of the pieces on their squares, the grid itself must be wrong, and the photograph is left out of training.

:::{figure} figures/orientation_check.jpg
:label: fig-orientation
:width: 100%

Four ChessReD photographs, oriented with a8 at the upper left. Each annotation letter (white pieces red, black blue) sits on the base of its piece.
:::

*At inference* no boxes exist. In the standard view the corner square a8 is light, so the colours of the squares show whether the board is turned sideways. Whether it is upside down is decided by the *rank rule*: the white pieces should stand closer to rank 1. This rule holds in the opening and middle game but can fail in endgames. In the custom set the camera never moves, so the turn is fixed.

## Square classifier and training

Each crop is classified into 13 classes: empty, or one of six piece types in two colours. The classifier is a small convolutional network with four convolutional blocks and 0.8 million parameters. Its last layers still see a coarse map of the crop rather than a single summary, so the network can use where in the crop the top of a piece is.

Empty squares outnumber those of either queen class by more than 100 to 1, so rare classes get a larger weight in the loss. The network is trained for 30 epochs, and the epoch that labels the most pieces correctly on validation is kept.

Two levels of augmentation are compared ({numref}`tbl-augmentation`). The *basic* level imitates the pipeline's own errors: a slightly misplaced grid, uneven light and an unknown quarter turn. The *full* level also imitates other cameras and chess sets. Its colour change may, for example, turn the whole set violet, but it always keeps white and black pieces apart.

:::{table} Training-time augmentation of the square crops.
:label: tbl-augmentation

| Transformation | Level | Imitates |
|---|---|---|
| Small shift | basic | grid error |
| Quarter turn | basic | unknown orientation |
| Brightness and contrast | basic | illumination |
| Horizontal flip | full | viewpoint |
| Zoom | full | piece and grid size |
| Blur and noise | full | focus, sensor |
| Colour change, per photograph | full | colour of set and light |
:::
