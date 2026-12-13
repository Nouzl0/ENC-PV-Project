(experiments)=
# Experiments

## Protocol and metrics

The complete system is evaluated with the four metrics of {cite:t}`masouris2024`, so that its numbers can be put side by side with theirs:

- *wrong squares per board*, the mean number of squares a user would have to correct;
- *boards without error*, the share of photographs whose whole position is right;
- *boards with at most one error*, the same with one correction allowed;
- *square error rate*, the share of all squares labelled wrongly.

Roughly 70 % of all squares are empty and easy, so the classifier alone is also measured by its *piece-square accuracy*, the share of occupied squares labelled correctly. On the test split, the standard metrics are reported as well. *Precision*, *recall* and their harmonic mean *F1* come from the confusion matrix, and the area under the ROC curve (*AUC*) from the network's class probabilities.

*Validation* measures the classifier on crops of correctly oriented ChessReD2K boards and selects the model. *Testing* runs the complete system, from board detection to the FEN string, on photographs not used before. Each test was run once, after all choices had been made.

The custom set has no separate test split. Its 22 validation photographs both selected and evaluated the model, so its figures are optimistic. Custom configurations were trained with three seeds and are reported as mean ± standard deviation. ChessReD2K runs take two hours each, so each configuration was trained once. With the size of the validation set, differences of less than about one point between two runs are within noise.

## Step 1: the custom set

The custom set showed that the geometric part of the pipeline works. On all 22 validation photographs the board was found and the grid was correct, and the classifier trained on the custom set made no occupancy or colour error there ({numref}`fig-confusion`, right). Yet it labelled just 32 % of the pieces correctly and did not get a single board fully right. With 553 occupied training crops, about 46 per piece type, seen from directly above, the network learned where pieces are and which side they belong to, but not which piece they are. For that, real training data was needed, and this is where ChessReD came in.

## Step 2: comparison with the end-to-end network

{numref}`tbl-comparison` sets the system next to the two systems that Masouris and van Gemert evaluated on the same 2,129 test photographs. Its columns are the four metrics defined above; the last row covers only the 306 ChessReD2K test photographs.

:::{table} The complete system next to the results of {cite:t}`masouris2024` on the same 2,129 test photographs. Best value per column in bold.
:label: tbl-comparison

| System | Without error | ≤ 1 error | Wrong squares | Square error |
|---|--:|--:|--:|--:|
| Chesscog, modular | 2.3 % | 7.8 % | 42.87 | 73.6 % |
| ResNeXt, end-to-end | 15.3 % | 25.9 % | **3.40** | **5.3 %** |
| This report, modular | **38.0 %** | **67.0 %** | 3.66 | 5.7 % |
| This report, ChessReD2K subset (306) | 48.4 % | 79.1 % | 3.16 | 4.9 % |
:::

Per board, the modular system is well ahead. It recognises 38.0 % of the boards without error, two and a half times the 15.3 % of the end-to-end ResNeXt, and 67.0 % with at most one error, against 25.9 %. Per square, it falls slightly behind and gets 5.7 % of all squares wrong, against 5.3 %, or 3.66 wrong squares per board against 3.40.

Both statements hold because the two systems lose their squares in different places ({numref}`fig-mistakes`). The modular system makes no error at all on many boards, but on a few boards it makes dozens. In the right panel this appears as two groups. Most boards have at most 12 wrong squares, while a separate group has between 13 and 64.

:::{figure} figures/fig_mistakes.png
:label: fig-mistakes
:width: 100%

Left: share of boards with at most $k$ wrong squares; markers are the published values. Right: wrong squares per board on the full test split.
:::

## Where the squares are lost

**Wrong grids.** On the ChessReD2K test photographs it is known which grids are wrong, because the orientation check of {ref}`method` rejects them. A board was found in all 306 photographs, but in 14 of them (4.6 %) the grid is wrong. Each of these has 27 to 61 wrong squares, while no photograph with a correct grid has more than 12. Outside ChessReD2K there are no piece boxes, so on the full test split a board with more than 12 wrong squares is counted as a wrong grid. This rule marks 104 boards (4.9 %), which hold 61 % of all wrong squares. In both examples of {numref}`fig-failures` the detector settled on a patch of textured carpet instead of the board.

:::{figure} figures/fig_failures.jpg
:label: fig-failures
:width: 100%

Two wrongly detected grids, colours as in {numref}`fig-detection`. The carpet texture produces more segment length than the board.
:::

**Orientation.** A further 38 boards (1.8 %) are read largely correctly but rotated. They hold 8.6 % of the wrong squares. In 37 of them the board is turned by 180°, the case the rank rule decides, and these boards hold a median of 9.5 pieces against 20 on the whole test split. As expected, the rule breaks down on sparse endgames.

**Classification.** Grid and orientation failures together affect 6.7 % of the boards but cause 70 % of the wrong squares. Below, these are called *failed boards*, and the remaining 1,987 boards are *well-detected*. On the well-detected boards the square error rate is 1.8 %, 40.8 % of the boards are without error and 71.8 % have at most one wrong square. Most of their 2,333 wrong squares, 1,903, have the right colour but the wrong piece type ({numref}`fig-confusion`). Queen and king are mixed up most often, on 402 squares, which is 20 % of the wrongly labelled pieces. Validation shows the same pattern, with 18 % queen–king confusions.

:::{figure} figures/fig_confusion.png
:label: fig-confusion
:width: 100%

Confusion matrices, rows normalised to 100 %. Left: well-detected boards of the full test split. Right: custom validation set, model trained on the custom set.
:::

## Standard metrics

Each square of the output FEN is either a piece or empty, which gives the classic binary confusion matrix ({numref}`fig-binary`). Over all 2,129 test photographs, failed boards included (left), the recall is 0.971: the system finds 97.1 % of the pieces. The precision is 0.930: 93.0 % of the squares it marks as occupied hold a piece. Together they give an F1 of 0.950. Most of these errors trace back to the failed boards. On the well-detected boards (right), only 282 of the 3,213 false positives and 104 of the 1,277 false negatives remain, and the F1 rises to 0.995.

:::{figure} figures/fig_binary.png
:label: fig-binary
:width: 100%

Each square of the output FEN as piece (positive) or empty (negative), shares per row. Left: all test photographs. Right: well-detected boards.
:::

{numref}`tbl-metrics` splits the output into the 13 classes. Its first columns measure the classifier alone, on the well-detected boards. The classifier's accuracy over their 127,168 squares is 98.2 %, and its F1 averaged over the 13 classes is 0.928. Empty squares and pawns, the most frequent classes, reach an F1 of at least 0.975, while knights, bishops and queens sit around 0.90. The weakest class is the black queen, with an F1 of 0.837. Of the 255 squares wrongly labelled as black queen, 195 actually hold the black king. The last column gives the F1 of the complete system on all photographs. Its mean over the 13 classes falls to 0.852, because the failed boards cost every class.

:::{table} Per-class metrics on the 1,987 well-detected test boards. Support: squares of the class. System F1: complete system on all 2,129 boards.
:label: tbl-metrics

| Class | Precision | Recall | F1 | Support | System F1 |
|---|--:|--:|--:|--:|--:|
| Empty | 0.999 | 0.997 | 0.998 | 85,617 | 0.975 |
| White pawn | 0.977 | 0.974 | 0.975 | 10,924 | 0.929 |
| White rook | 0.930 | 0.964 | 0.947 | 2,798 | 0.892 |
| White knight | 0.901 | 0.898 | 0.900 | 1,900 | 0.860 |
| White bishop | 0.908 | 0.913 | 0.910 | 2,153 | 0.853 |
| White queen | 0.876 | 0.921 | 0.898 | 1,077 | 0.856 |
| White king | 0.967 | 0.936 | 0.951 | 1,987 | 0.901 |
| Black pawn | 0.981 | 0.978 | 0.980 | 10,800 | 0.939 |
| Black rook | 0.943 | 0.944 | 0.944 | 2,881 | 0.885 |
| Black knight | 0.882 | 0.909 | 0.896 | 2,056 | 0.835 |
| Black bishop | 0.907 | 0.922 | 0.914 | 1,946 | 0.765 |
| Black queen | 0.785 | 0.895 | 0.837 | 1,042 | 0.780 |
| Black king | 0.936 | 0.884 | 0.909 | 1,987 | 0.605 |
| Mean, 13 classes | 0.922 | 0.933 | 0.928 | 127,168 | 0.852 |
| Mean, 12 pieces | 0.916 | 0.928 | 0.922 | 41,551 | 0.842 |
:::

The ROC curves of {numref}`fig-roc` rank all squares by the probability that the network gives to one class. Every AUC is above 0.998, but mainly because almost all negatives are empty squares, which are easy to reject; the logarithmic axis shows the differences. At a false positive rate of $10^{-3}$, the network finds 78 % of the black queens but at least 89 % of the other queens and kings.

:::{figure} figures/fig_roc.png
:label: fig-roc
:width: 100%

One-vs-rest ROC curves of the twelve piece classes on the same boards as {numref}`tbl-metrics`. Logarithmic false positive axis.
:::

## Design choices: crop scale and augmentation

Two design choices were compared on validation data ({numref}`fig-design`). The crop scale had no reliable effect on ChessReD2K. The four runs with full augmentation lie between 0.918 and 0.927 piece-square accuracy, a spread within the noise. On the custom set larger crops were better. That result says little, because there the neighbours of a piece are always the same pieces of the chain, so a larger crop can identify a piece by its neighbours rather than by its shape.

The full augmentation made validation accuracy worse in every case. At $s = 1.2$ it cost 1.4 points on ChessReD2K, more than the noise, and 4 to 10 points on the custom set. In both cases training and validation photographs show the same chess set, camera and light, so the network spends effort on variation that the validation photographs never show. The selected model therefore uses the basic augmentation at $s = 1.2$ and reaches 0.941 piece-square accuracy on validation.

:::{figure} figures/fig_design.png
:label: fig-design
:width: 100%

Validation piece-square accuracy against crop scale for both augmentation levels.
:::

## Transfer to another chess set

The custom set shows a different chess set, from a different viewpoint, so it tests whether the ChessReD2K classifier transfers ({numref}`tbl-transfer`). It does not. Applied without custom training, both ChessReD2K models label most pieces as pawns and recognise at most 12 % of the pieces. The full augmentation helps only where it was meant to. It removes most colour errors, but the piece types are still confused. Fine-tuning the ChessReD2K model on the custom training photographs made occupancy and colour perfect, but the result was less accurate than training from scratch. All runs in {numref}`tbl-transfer` use $s = 1.2$.

:::{table} Piece-square accuracy on the 22 custom validation photographs. Custom training: mean ± standard deviation over three seeds.
:label: tbl-transfer

| Starting point | Custom training | Basic augmentation | Full augmentation |
|---|---|--:|--:|
| ChessReD2K model | none | 0.079 | 0.121 |
| random weights | 53 photographs | 0.310 ± 0.013 | 0.273 ± 0.016 |
| ChessReD2K model | 53 photographs | 0.239 ± 0.015 | 0.226 ± 0.023 |
:::
