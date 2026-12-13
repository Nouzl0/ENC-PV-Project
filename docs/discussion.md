(discussion)=
# Discussion

## Modular versus end-to-end

On the same test photographs, the modular system wins per board but loses per square ({numref}`tbl-comparison`). Both results follow from how the errors are distributed. In the modular system, geometry is all or nothing. When the grid and the orientation are correct, every crop shows the right square, and the classifier only has to recognise one piece at a time. On these well-detected boards it is right on almost every square. When the grid or the orientation is wrong, the whole board is lost. The errors therefore pile up on a few failed boards, the separate group in the right panel of {numref}`fig-mistakes`, and they lower the occupancy F1 from 0.995 to 0.950 ({numref}`fig-binary`).

The end-to-end network has no such all-or-nothing step. It finds the board and its orientation without a separate stage, and its numbers suggest that its errors are spread more evenly. With 3.40 wrong squares per board on average, only 15.3 % of its boards are without error. For a user who corrects the result by hand, this difference matters too. A board with a wrong grid looks wrong at a glance and can be photographed again, while a scattered error must be searched for.

## How fair is the comparison?

Both systems were tested on the same 2,129 photographs with the same metrics. Several other differences remain, and most of them favour the end-to-end network:

- **Training data.** The ResNeXt was trained on 6,479 photographs of 60 games, the classifier here on 1,390 photographs of 14 games.
- **Model size.** The ResNeXt has 88.8 million parameters, the classifier here 0.8 million.
- **Labels.** The modular system needs piece boxes to orient its training photographs, which only ChessReD2K provides. The end-to-end network trains on positions alone and can use all of ChessReD.
- **Test subset.** The ChessReD2K test subset of three games is easier than the full split: 48.4 % against 38.0 % of boards without error. Results on the subset alone overstate the system.
- **Published numbers.** The ResNeXt and Chesscog results are taken from the paper and were not reproduced. Differences in how a metric is computed would go unnoticed.

The comparison therefore shows what the two designs achieve as built, not which one is better at equal resources. It does show that board detection need not limit the modular design as much as the Chesscog result suggested. The detector here yields a usable grid on about 95 % of the full test photographs, while Chesscog found the board in 34 %.

## Why queens and kings are confused

Queen and king remain the classifier's main weakness, and the black queen has the lowest F1 and the lowest ROC curve ({numref}`tbl-metrics`, {numref}`fig-roc`). A homography rectifies only the board plane, so the top of a tall piece is projected one or two squares behind its base ({numref}`fig-rectification`). Queen and king are the two tallest pieces and differ mainly at the top, which is exactly the part that leaves the crop. Larger crops did not help ({numref}`fig-design`), probably because a larger window adds the neighbouring pieces as much as the top of its own piece. A crop that extends only away from the camera, in the direction in which pieces lean, would address the cause; {cite:t}`wolflein2021` use such crops.

## Why the custom set was hard

The custom set was meant to get the project started, and it did its job, debugging the geometry without a single manual label. As training data, however, it was too small and too unusual. Seen from directly above, all pieces are round silhouettes that differ only in small details of their tops, and 46 examples per piece type do not teach those details. The ChessReD2K model does not help either, because it learned pieces from oblique views. Augmentation can vary the appearance of the examples that exist, but it cannot supply shapes that are missing.

## Limitations and our own faults

- **Texture fools the board detector.** The detector picks the region with the most segment length, and a finely textured carpet produces more segment length than a chessboard ({numref}`fig-failures`). We noticed this failure only during the final evaluation, too late to change the detector. Scoring candidate regions by the regularity of their lines, for example with the comb used to refine the grid, would likely remove most of these failures.
- **A simple orientation rule.** The rank rule fails in endgames. The letters and digits printed along the edges of most boards would be a more reliable cue.
- **Little training data.** We trained only on the 1,390 usable ChessReD2K training photographs. The other 5,037 photographs of the ChessReD training split could have been oriented by a first model and added to training.
- **Single runs and short training.** Each ChessReD2K configuration was trained once, so differences below about one point are not resolved. The selected model was still improving at its last epoch, so longer training would probably help.
- **Optimistic custom results.** The custom validation photographs both selected and evaluated the model, and the chain design lets large crops recognise pieces by their neighbours.
- **One chess set.** ChessReD contains a single chess set and board. Transfer to another set was tested only on the custom set, where it failed.
