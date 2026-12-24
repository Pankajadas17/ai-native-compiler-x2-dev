# Reference embedding values

Float outputs of mapped layers from the team's own tools (one file per layer): a CSV with columns `y,x,c0,c1,...` or
an `.npy` of shape H x W x K. Check a layer on the X2 crossbars against one with

    uv run --with ai-edge-litert==2.4.1 --with pillow --with opencv-python-headless x2c compare yolo26n --embedding config/embeddings/yolo26n_layer0.csv

or on GitHub: run = compare, embedding = the file's path. A file named `<model>_layer<N>.npy` (or `.csv`, N from 0) is also
checked by `x2c flow --hardware` against the weights file for the chip (`hardware/CHECKS.md`). Note with each file which model file, picture, resize
(stretch or letterbox) and layer it came from.
