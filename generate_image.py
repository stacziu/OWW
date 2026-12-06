import numpy as np
import matplotlib.pyplot as plt

width = 4000
height = 4000

results = np.fromfile("src/mandelbrot.bin", dtype=np.int32)
results = results.reshape((height, width))

plt.imshow(results, cmap="magma", interpolation="nearest")
plt.axis("off")
plt.savefig("mandelbrot.png", dpi=300, bbox_inches="tight", pad_inches=0)
plt.show()
