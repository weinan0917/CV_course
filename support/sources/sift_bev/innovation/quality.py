"""A single DoG contrast criterion for the two-dimensional structure in a BEV."""
import numpy as np
import cv2


def texture_threshold(image, window=31):
    """High threshold on blank areas/single edges, low on supported 2D structure."""
    if window < 3 or window % 2 == 0:
        raise ValueError("Expected odd window >= 3")
    im = image.astype(np.float32) / 255
    dx = cv2.Sobel(im, -1, 1, 0, scale=1/8)
    dy = cv2.Sobel(im, -1, 0, 1, scale=1/8)

    def mean(values):
        return cv2.boxFilter(values, -1, (window, window))

    a, b, c = mean(dx*dx), mean(dy*dy), mean(dx*dy)
    # The geometric mean of tensor eigenvalues is zero for a rank-one patch.
    evidence = np.sqrt(np.maximum(0., a*b-c*c))
    return .020 + .20 * np.exp(-evidence / .00026)
