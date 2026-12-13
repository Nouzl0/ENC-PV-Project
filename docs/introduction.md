(introduction)=
# Introduction

A chess position is fully described by what stands on each of the 64 squares. A program that reads it from an ordinary phone photograph, as a FEN string (the standard text notation of a position), would let players record games without an electronic board. Real photographss make this hard: the board is seen in perspective, tall pieces hide their neighbours, and light and chess sets vary.

Published methods take one of two routes. A **modular** method first finds the board and then classifies each square on its own. An **end-to-end** method lets one large network predict all 64 squares from the whole photograph. On the ChessReD dataset of real photographs, {cite:t}`masouris2024` found the end-to-end network far ahead, mainly because the modular method missed the board in two thirds of the photographs.

This project builds a modular method with a stronger board detector. It was developed on a **small custom dataset** whose labels follow from a fixed movement of the pieces, then trained and tested on **ChessReD**. Three questions guide the report:

1. How often does it read the whole position correctly, compared with the end-to-end network?
2. Where does the modular method lose its squares?
3. What limits the modular method?
