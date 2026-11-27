import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import cv2
import numpy as np
import pytest

from thinreg.model import Project, write_png


@pytest.fixture
def image_group(tmp_path):
    origin = tmp_path / "Origin"
    origin.mkdir()
    rng = np.random.default_rng(17)
    image = rng.integers(30, 160, (256, 320, 3), dtype=np.uint8)
    image = cv2.GaussianBlur(image, (3, 3), .6)
    for _ in range(150):
        x, y = rng.integers([5, 5], [315, 251])
        color = tuple(int(v) for v in rng.integers(0, 256, 3))
        cv2.circle(image, (int(x), int(y)), int(rng.integers(2, 9)), color, -1)
    image[80:100, 100:120] = 0  # Real black is valid data.
    affine = cv2.getRotationMatrix2D((160, 128), 9, 1.01)
    affine[:, 2] += [5, -4]
    matrix = np.vstack([affine, [0, 0, 1.]])
    source = cv2.warpPerspective(image, np.linalg.inv(matrix), (320, 256))
    write_png(origin / "sample_2.png", image)
    write_png(origin / "sample_3.png", source)
    project = Project("test", export_root=str(tmp_path / "Registered"))
    count, errors = project.import_files([str(p) for p in origin.glob("*.png")])
    assert count == 2 and not errors
    project.save(tmp_path / "project.irproj")
    group = project.groups[0]
    group.parameters.auto_bridge = False
    return project, group, matrix
