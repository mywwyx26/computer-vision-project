import os
import numpy as np
import matplotlib.pyplot as plt
import tifffile

file_path = "_1_MMStack_Default.ome.tif"
fps = None  # set to your frame rate (e.g. 30) to plot time in seconds

# Read one frame at a time so large videos don't fill up memory
with tifffile.TiffFile(file_path) as tif:
    brightness = []
    for i, page in enumerate(tif.pages):
        try:
            brightness.append(page.asarray().mean())
        except Exception as e:
            print(f"Stopped at frame {i}: {e}")
            break

brightness = np.array(brightness)
print(f"Read {len(brightness)} frames")

if fps:
    x = np.arange(len(brightness)) / fps
    x_label = "Time (s)"
else:
    x = np.arange(len(brightness))
    x_label = "Frame"

plt.figure(figsize=(12, 5))
plt.plot(x, brightness, linewidth=1)
plt.xlabel(x_label)
plt.ylabel("Mean pixel intensity")
plt.title(f"Overall brightness: {os.path.basename(file_path)}")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("brightness_over_time.svg")