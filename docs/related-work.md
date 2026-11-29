(related-work)=
# Related work

Recognising a chess position from a photograph is usually decomposed into localising the board, assigning image regions to the 64 squares and classifying the content of each square. Published systems differ mainly in how much of this decomposition they keep explicit.

Czyzewski, Laskowski and Wasik [@czyzewski2020] treat board localisation as the hard part. Their detector iterates line detection, lattice-point classification and a geometric fit until a consistent grid is found, and copes with clutter, partial occlusion and strong perspective; pieces are then recognised on the rectified board. Wölflein and Arandjelović [@wolflein2021] keep the same structure and quantify every stage. Board corners are found from Hough lines clustered into two families and a RANSAC-style search over candidate homographies; each square is classified first as empty or occupied and then by piece type, with crops whose size depends on the square's position so that tall pieces in the back ranks stay inside the crop. Trained on synthetic renderings and fine-tuned on a few photographs of a new chess set, their system reaches a per-square error well below 1 %.

Masouris and van Gemert [@masouris2024] question the decomposition itself. They publish the Chess Recognition Dataset (ChessReD) of 10,800 smartphone photographs of 100 real games, and show that a single network regressing the 64 square labels from the whole image outperforms their re-implementation of a modular pipeline, mainly because the latter fails at board detection on oblique views.

The present work lies between these positions. It keeps an explicit geometric front end built from the Canny detector [@canny1986] and the Hough transform [@duda1972] in its progressive probabilistic form [@matas2000], and learns only the classification of square crops. It uses the ChessReD2K subset of ChessReD, so its results are comparable in spirit, but not directly, to those of [@masouris2024].
