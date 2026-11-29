(data)=
# Data

## Custom dataset with a known trajectory

The custom dataset consists of 75 photographs (886 × 886 px) of one board taken by a camera fixed above it, so the board appears almost fronto-parallel. It is seen from black's side, with h1 in the upper-left corner of every image. To avoid manual annotation, the pieces were moved according to a fixed rule and the labels were generated from it.

The twelve piece types (black pawn, rook, knight, bishop, queen and king, then the same white pieces) form a chain that travels along a boustrophedon path: a8 to h8, h7 to a7, a6 to h6 and so on to a1. In photograph $n$ piece $i$ of the chain stands on path position $n-1-i$, if that position lies on the board. The first photograph shows only the black pawn on a8, the last only the white king on a1, and the sequence has $64 + 12 - 1 = 75$ photographs in which every piece type visits every square exactly once ({numref}`fig-custom`). The positions are not legal chess positions, which does not matter for square classification.

:::{figure} figures/custom.jpg
:label: fig-custom
:width: 100%

Photograph 40 of the custom dataset (left) and its 64 square crops at scale $s = 1.2$ (right). The chain of pieces stands on ranks 4 and 5, the fourth and fifth rows of crops from the top, because the board is seen from black's side.
:::

The photographs are split at random by photograph into 53 for training and 22 for validation. Consecutive photographs differ in only a few squares, so validation accuracy on empty squares is optimistic; for occupied squares it is meaningful, because each (piece, square) pair occurs only once.

## ChessReD

ChessReD [@masouris2024] contains 10,800 photographs of 100 games taken with three phones from viewpoints all around the board. Each photograph is annotated in COCO format with the square and category of every piece. Only the 2,078 photographs of the ChessReD2K subset also have piece bounding boxes, which the orientation step of {ref}`method` needs, so this subset is used here with its official split into 1,442 training, 330 validation and 306 test photographs. The split is made by game (14, 3 and 3 games). The positions range from the opening to sparse endgames: on the validation split 71 % of the squares are empty, pawns are half of the pieces and queens only 4 %.

One detail is worth recording. The copy of the dataset used here stores the images at 1024 × 1024 px, while the bounding boxes refer to the original 3024 or 3072 px images and must be scaled by the ratio of the widths; otherwise every box falls outside the board.

Both datasets are converted to the same form, a table that maps each photograph to the piece placement of its FEN string, for example `rp6/8/8/8/8/8/8/8` for the second custom photograph.
