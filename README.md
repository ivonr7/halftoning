# Halftoning
This repository implements the halftoning algorithm for a variety of backends in Python using the array API.
Both gray level half toning and color half toning is supported through two different functions ```gray2halftone``` and ```rgb2halftone``` tone.

# Example Usage
```python
from skimage impot data
from halftoning.halftone import rgb2halftone, gray2halftone 
img = data.cat()
halftoned = rgb2halftone(img, 7, anisotropy = True | False)

```
# Documentation
The algorithm is detailed in a marimo notebook both for color and grey images [![Open in molab](https://molab.marimo.io/molab-shield.svg)](https://molab.marimo.io/notebooks/nb_FTDg67Gy1tdKJuLKzNnTJc)

# Implementation Details
This implementation supports multiple backends leveraging the array API. These functions can run on Cupy GPU arrays as well as NumPy based CPU arrays. Support is limited by the Scipy NdImage subroutines that are used to downsample the image And rotate the channels. To enable set ```SCIPY_ARRAY_API=1``` before running your code. Some initial testing of the speedup is below


## Initial Testing: 
Cpu Time for 1000 frames at 512x512 took 79.2768375730011 seconds
Gpu Time for 1000 framesat 512x512 took  3.7686387279973133 seconds