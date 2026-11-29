(conclusion)=
# Conclusion

A modular system was built that recovers the piece placement of a chess position from a single photograph. The board is located and rectified with classical operators (edge detection, the probabilistic Hough transform, a comb fit to the edge profile and a homography), and a convolutional network with 0.8 million parameters classifies the 64 square crops. Training photographs are oriented by projecting the annotated pieces onto the detected grid, which also identifies incorrect grids.

On the ChessReD2K test split the system classifies 94.8 % of the squares correctly and recognises 46 % of the positions without error. When the grid is correct, which holds for 95 % of the photographs, half of the positions are exact, four out of five have at most one wrong square, and the orientation fails only on two sparse endgames; the 5 % of photographs with an incorrect grid cause two thirds of all wrong squares. Colour is practically never confused, and the dominant classification error is the queen–king confusion caused by the projection of tall pieces into neighbouring squares. The custom dataset verified the geometric pipeline without a failure but was too small to teach the classifier the pieces of another set.

The breakdown points to the next steps: a board detector more selective in the presence of background patterns, crops that follow the projection of the pieces, and fine-tuning on the target chess set.
