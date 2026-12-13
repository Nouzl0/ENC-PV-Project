(data)=
# Data

The project used two datasets in turn ({numref}`tbl-datasets`). A small custom dataset was used to build and debug the pipeline. The public ChessReD dataset came later; it trained the classifier and made a comparison with published results possible.

:::{table} The two datasets and their role in the project.
:label: tbl-datasets

| | Custom set | ChessReD2K | ChessReD (full) |
|---|---|---|---|
| Photographs | 75 | 2,078 | 10,800 |
| Games | – | 20 | 100 |
| View | from above | phones, all around the board | phones, all around the board |
| Labels | generated from a fixed movement | position, piece boxes, board corners | position |
| Split | 53 train / 22 validation | 1,442 / 330 / 306 | 6,479 / 2,192 / 2,129 |
| Used for | developing the pipeline | training and validation | testing |
:::

## Custom set: labels for free

The custom set was recorded at the start of the project, before any classifier existed. A camera fixed above one board took 75 photographs. Nobody annotated the photographs by hand. Instead, the pieces followed a fixed movement. The twelve piece types form a chain that crawls along the board row by row, one square per photograph. The label of every photograph therefore follows from its number, and every piece type visits every square exactly once ({numref}`fig-custom`).

:::{figure} figures/custom.jpg
:label: fig-custom
:width: 100%

Photograph 40 of the custom set and its 64 square crops. The chain occupies ranks 4 and 5.
:::

With this design, labelling errors were impossible, which was ideal for debugging the geometry. It has two weaknesses, though. The positions are not legal chess positions, and neighbouring pieces always come in the same order, so a large crop can identify a piece by its neighbours. The photographs were split at random into 53 for training and 22 for validation.

## ChessReD: real photographs

ChessReD [@masouris2024] contains 10,800 photographs of 100 games taken with three phones from all sides and heights. Every photograph is labelled with its position, and the split into training, validation and test photographs is made by game. Only the ChessReD2K subset of 2,078 photographs from 20 games also has a bounding box for every piece. The training in this report needs these boxes to orient the board (see {ref}`method`), so the classifier is trained and selected on ChessReD2K. The system is tested on the full test split of 2,129 photographs, which contains the 306 ChessReD2K test photographs and is the test set of Masouris and van Gemert.

All ChessReD photographs show the same chess set and board. On the ChessReD2K validation split 71 % of the squares are empty and half of the pieces are pawns, while queens make up only 4 %.
