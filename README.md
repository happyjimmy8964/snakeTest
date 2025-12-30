# SnakeNEAT
AI learns to play Snake with NEAT in Python.

The game is based on this tutorial [video](https://www.youtube.com/watch?v=5tvER0MT14s&t=102s).

## Demo
I modified this project referencing this [video](https://youtu.be/ium0AketzD0).

## How to Run

### Training (`snake.py`)
The directory contains several `neat-checkpoint-xxx` files (training data).
*   **Start from scratch:** Delete all `neat-checkpoint-xxx` files, then run `snake.py`.
*   **Resume training:** Keep the `neat-checkpoint-xxx` files. Run `snake.py` to continue from the saved checkpoints.

### Testing (`play.py`)
After training, run `play.py` to watch the AI play using the best model saved in `best.pickle`.

*   **Note:** The AI may sometimes trap itself. This is likely due to a lack of global vision in the current implementation.

## Useful Links
*   <a href ="https://neat-python.readthedocs.io/en/latest/neat_overview.html#neat-overview-label
">NEAT-Python Library</a>
*   <a href ="http://nn.cs.utexas.edu/downloads/papers/stanley.cec02.pdf
">NEAT Algorithm</a>

## Libraries Used
*   NEAT-Python
*   Pygame
*   OS
