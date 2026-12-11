(related-work)=
# Related work

Published systems split into two families. A *modular* system finds the board, cuts the image into 64 squares and classifies each square. An *end-to-end* system maps the whole photograph to the 64 labels with one network.

{cite:t}`czyzewski2020` and {cite:t}`wolflein2021` build modular systems and treat the board as the hard part. Wölflein and Arandjelović's Chesscog finds the board with Hough lines and a RANSAC search over candidate grids. Two networks then decide whether a square is occupied and, if so, which piece it holds. Their crops grow towards the back of the board, so that tall pieces stay inside. Trained on synthetic images, Chesscog works almost without error on its own synthetic test set and adapts to a new chess set from two photographs.

{cite:t}`masouris2024` question the modular design. They publish ChessReD, a dataset of real phone photographs, and train a ResNeXt-101 network that classifies all 64 squares directly from the whole image. On the ChessReD test split Chesscog finds the board in only 34 % of the photographs and recognises 2.3 % of the positions without error. The end-to-end network needs no board detection and recognises 15.3 % ({numref}`tbl-approaches`).

:::{table} Three approaches to chess position recognition. Results on the full ChessReD test split as reported by {cite:t}`masouris2024`.
:label: tbl-approaches

| | Chesscog | ResNeXt | This report |
|---|---|---|---|
| Design | modular | end-to-end | modular |
| Board detection | Hough lines, RANSAC | none | Hough segment density, comb fit |
| Classifier | two CNNs per square | one CNN on the whole image | one small CNN per square |
| Parameters | – | 88.8 million | 0.8 million |
| Orientation | not determined | learned from the image | square colours and piece ranks |
| Training data | synthetic, 2 real photos | 6,479 ChessReD photos | 1,390 ChessReD2K photos |
| Boards without error | 2.3 % | 15.3 % | see {numref}`tbl-comparison` |
:::

This report returns to the modular design and asks whether a better board detector makes it competitive with the end-to-end network on the same test photographs.
