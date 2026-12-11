(conclusion)=
# Conclusion

This project built a modular system that reads a chess position from one photograph. A custom dataset with labels generated from a fixed movement of the pieces served to develop the pipeline, and the public ChessReD dataset served to train and test it.

On the full ChessReD test split the system recognises 38.0 % of the boards without error, against 15.3 % for the end-to-end network of Masouris and van Gemert and 2.3 % for the modular Chesscog. Per square it is slightly behind the end-to-end network, with 5.7 % of the squares wrong against 5.3 %. The difference comes from where the modular system loses its squares. On 93 % of the boards the grid and orientation are right, and 98.2 % of their squares are correct, with a mean F1 of 0.928 over the 13 classes. The other 7 % cause 70 % of the wrong squares.

The end-to-end network had more training data and a hundred times more parameters. The comparison therefore shows that the modular design is competitive, not that it is better at equal resources. The error analysis also shows what limits the modular system and points to three improvements. The board should be chosen by the regularity of its lines rather than their total length. Each square should be cropped in the direction in which the pieces lean. Training should use all of ChessReD, with a first model orienting the photographs.
