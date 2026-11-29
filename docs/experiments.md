(experiments)=
# Experiments

## Protocol and metrics

The results in this and the next section are for the reference configuration of {ref}`method` (crop scale $s = 1.2$, small CNN, basic augmentation, fixed seed), trained on a single machine with an Intel Arc GPU, which limited the number of experiments. On ChessReD2K the official training split was used without the 52 photographs rejected during preparation (1,390 remain), and the epoch was selected on the validation split (321 of 330 photographs). The custom model uses the random 53/22 split.

*Validation* measures the classifier alone on crops from the cached, correctly oriented boards. *Testing* runs the complete system on photographs never used for training or model selection: the board is detected from scratch, the orientation is estimated automatically for ChessReD and fixed for the custom set, and the predicted position is compared with the annotation. For ChessReD this is the official ChessReD2K test split (306 photographs), including those rejected during preparation, since a deployed system cannot reject them; the custom set has no test split, so its validation photographs are used.

*Square accuracy* is the fraction of squares labelled correctly. Since about 70 % of the squares are empty, *piece-square accuracy*, the fraction of occupied squares recognised correctly, is also given. *Exact-board accuracy* is the fraction of photographs whose whole position is correct, the strictest metric and the one that matters to a user, and the mean number of *wrong squares per photograph* is what a user would have to correct by hand.

## Classifier on validation data

{numref}`tbl-validation` summarises the validation results. For the ChessReD model ({numref}`fig-curves`) the piece-square accuracy is still rising slightly after 30 epochs.

:::{table} Validation accuracy of the square classifier (crop scale 1.2, small CNN).
:label: tbl-validation

| Dataset | Train / val photographs | Epochs | Square accuracy | Piece-square accuracy |
|---|---|---|---|---|
| ChessReD2K | 1,390 / 321 | 30 | 0.980 | 0.936 |
| Custom | 53 / 22 | 30 | 0.921 | 0.484 |
| Custom | 53 / 22 | 50 | 0.906 | 0.381 |
:::

:::{figure} figures/curves_chessred.png
:label: fig-curves
:width: 85%

Training of the ChessReD2K model: training loss (left) and validation accuracy over all and over occupied squares (right).
:::

On ChessReD occupancy and colour are almost never wrong: of 20,544 validation squares, 39 empty squares were classified as occupied and 9 occupied ones as empty, and only 8 of 5,912 pieces got the wrong colour. Nearly all errors are confusions of type within one colour. The weakest classes are the black queen (recall 0.78), the black knight (0.83) and the white queen (0.84), and 80 of the 381 wrong piece squares (21 %) are queen–king confusions; pawns have a recall above 0.96. The custom model recognises occupancy and colour without error, but the type of piece only in 38–48 % of cases, and training for 50 instead of 30 epochs made it worse, a sign of overfitting.

## Complete system on test data

On ChessReD a board was found in all 306 test photographs, but in 14 of them (4.6 %) the grid is wrong ({numref}`tbl-test`). These are exactly the 14 test photographs that preparation had rejected, which confirms that the agreement criterion identifies incorrect grids. Each has between 27 and 62 wrong squares ({numref}`fig-test-errors`), and together they cause 692 of the 1,013 wrong squares (68 %).

:::{table} Whole-system results on held-out photographs (detection, orientation and classification).
:label: tbl-test

| Test set | Photographs | Exact board | Square accuracy | Piece-square accuracy | Wrong squares per photograph |
|---|---|---|---|---|---|
| ChessReD2K test, all | 306 | 0.461 | 0.948 | 0.909 | 3.31 |
| ChessReD2K test, correct grid | 292 | 0.483 | 0.983 | 0.955 | 1.10 |
| Custom validation (50-epoch model) | 22 | 0.045 | 0.906 | 0.381 | 6.05 |
:::

:::{figure} figures/test_errors.png
:label: fig-test-errors
:width: 95%

Wrong squares per ChessReD2K test photograph, for photographs with a correct grid (left) and with an incorrectly detected grid (right).
:::

With a correct grid the system recognises 48 % of the positions without error, 79 % with at most one and 87 % with at most two wrong squares. The automatic orientation failed on 2 of these 292 boards, both turned by 180° and both endgames with six pieces, where the rank rule is expected to fail; the colour test never failed. The remaining errors come from the classifier and have the structure seen in validation ({numref}`fig-confusion-test`): 54 empty squares taken as occupied, 20 missed pieces, 3 colour errors and 247 type confusions, 40 of them queen–king. That the test accuracy on occupied squares (0.955) exceeds the validation accuracy (0.936) reflects the different games in the two splits and shows that, with a single training run, differences of one or two points should not be over-interpreted.

:::{figure} figures/confusion_test_chessred.png
:label: fig-confusion-test
:width: 70%

Confusion matrix of the complete system on the ChessReD2K test split (rows: annotation, columns: prediction).
:::

On the custom set the board was found and correctly oriented in all 22 photographs, and the whole-system results equal the validation results of the same model: the classifier is the only source of error.

## Training design

Three choices of the training procedure are compared on the validation splits; the test split is used once, for the configuration selected there. On the custom set every configuration is trained with three seeds and the mean and standard deviation are reported; on ChessReD one run per configuration was affordable. The metric is piece-square accuracy.

**Augmentation and fine-tuning.** If the full augmentation helps, it should help most where training and test data differ: on the small custom set, and when a model trained on ChessReD is applied without retraining to the custom photographs, which show another set, board and viewpoint. The same table compares training the custom model from random weights with fine-tuning the ChessReD model (full augmentation, $s = 1.2$), which tests how much of the type recognition learned from 1,390 photographs transfers to another set ({numref}`tbl-augmentation-results`).

:::{table} Validation piece-square accuracy for the two augmentation levels (custom set: mean ± standard deviation over three seeds).
:label: tbl-augmentation-results

| Training data | Initialisation | Evaluated on | Basic | Full |
|---|---|---|---|---|
| ChessReD2K | random | ChessReD2K | pending | pending |
| ChessReD2K | random | custom (no custom training) | pending | pending |
| custom | random | custom | pending | pending |
| custom | ChessReD model | custom | pending | pending |
:::

**Crop scale.** The scale $s$ trades the part of the own piece inside the window against clutter from neighbouring squares ({numref}`fig-rectification`). On the oblique ChessReD views pieces lean into the squares behind them, so an optimum above $s = 1$ is expected there and a weaker dependence on the custom set, photographed from above. The values $s \in \{1.0, 1.2, 1.5, 1.8\}$ are compared ({numref}`tbl-scale`); the largest leaves room for the shift within the 50 px margin. With the full augmentation the window varies by ±10 % around the nominal scale.

:::{table} Validation piece-square accuracy against crop scale (custom set: mean ± standard deviation over three seeds).
:label: tbl-scale

| Crop scale $s$ | ChessReD2K, full | Custom, basic | Custom, full |
|---|---|---|---|
| 1.0 | pending | pending | pending |
| 1.2 | pending | pending | pending |
| 1.5 | pending | pending | pending |
| 1.8 | pending | pending | pending |
:::
