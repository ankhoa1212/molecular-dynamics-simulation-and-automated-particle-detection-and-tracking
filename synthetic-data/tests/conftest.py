import numpy as np
import pytest

from synthetic_data.library import Library, LibrarySpec, build

# A small stand-in library grid: unit tests don't need the full build's resolution.
SMALL = LibrarySpec(
    n_particle=1.59,
    n_medium=1.33,
    bead_radius_um=1.0,
    pixel_um=0.045,
    collection_na=0.98 * 1.33,
    wavelengths_um=(0.575,),
    depths_um=(-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5),
    condenser_nas=(0.7,),
    offsets_na=(0.0, 0.1, 0.2),
    tilt_spacing_na=0.05,
    canvas_px=384,
    crop_px=121,
)


@pytest.fixture(scope="session")
def raw_library():
    """As ``build-library`` stores it: bead centres on the crop centre, no spot sweep."""
    return Library(SMALL, build(SMALL))


@pytest.fixture(scope="session")
def small_library(raw_library):
    return raw_library.prepared(0.0)
