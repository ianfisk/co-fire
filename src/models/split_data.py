import numpy as np
import rasterio
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, TensorDataset

from constants import DEFAULT_TILE_SIZE, DEFAULT_BATCH_SIZE, CE_LOSS_IGNORE_INDEX

# 1: train
# 2: val
# 3: test
PATTERN = np.array([[1, 1, 1],
                    [1, 2, 3]], dtype="uint8")


class MaskedTesseraDataset(Dataset[tuple[Tensor, ...]]):
    """
    Dataset wrapping tensors like `TensorDataset`, but with an added mask.

    Pixels not selected by the mask are zeroed out in `X` and the labels are set
    to `CE_LOSS_IGNORE_INDEX` in `y` so the accuracy is ignored in `performance.py`.
    """

    def __init__(self, pixel_mask: Tensor, X: Tensor, y: Tensor) -> None:
        assert X.shape[0] == y.shape[0], \
            "X and y must match in the first dimension"
        assert pixel_mask.shape == y.shape, \
            "mask must be in shape (num_tiles, tile_size, tile_size)"

        self.pixel_mask = pixel_mask
        self.X = X
        self.y = y

    def __getitem__(self, index) -> tuple[Tensor, Tensor]:
        return (
            self.X[index] * self.pixel_mask[index].unsqueeze(0),
            torch.where(self.pixel_mask[index], self.y[index], CE_LOSS_IGNORE_INDEX)
        )

    def __len__(self):
        return self.X.shape[0]


def load_surface_fuel_data(
    embeds_file: str,
    target_file: str,
    tile_size=DEFAULT_TILE_SIZE
) -> tuple[dict[int, int], DataLoader, DataLoader, DataLoader]:
    """
    Returns:
    - idx_to_class: Dictionary mapping a target label index back to its
      original numeric value.
    - Each split feature matrix has shape:
        (num_tiles_in_split, bands, tile_size, tile_size)
    - And target matrix:
        (num_tiles_in_split, tile_size, tile_size)
      wrapped in a DataLoader.

    Each target_matrix contains indices of surface fuels. E.g., a value of 0
    corresponds to surface fuel code 99, which is "bare ground". This mapping
    is done because nn.CrossEntropyLoss expects values in the range [0, num_categories).
    """
    # X and y are assumed to be spatially aligned.
    with rasterio.open(embeds_file) as src:
        X = src.read()                 # (bands, rows, cols)
    with rasterio.open(target_file) as src:
        y_orig = src.read().squeeze()  # (rows, cols)

    # Map fuel categories to indices for nn.CrossEntropyLoss.
    classes, y = np.unique(y_orig, return_inverse=True)
    idx_to_class = dict(enumerate(classes))
    assert y.shape == y_orig.shape

    # Full embeddings have NaN values. Map them to 0.0, but ignore them
    # in loss calculations.
    bad_pixels = ~np.isfinite(X).all(axis=0)
    y[bad_pixels] = CE_LOSS_IGNORE_INDEX
    X = np.where(np.isfinite(X), X, 0.0)

    train_X, val_X, test_X = tile_data(X, tile_size)
    train_y, val_y, test_y = tile_data(y, tile_size)

    train = to_data_loader(train_X, train_y, shuffle=True)
    val = to_data_loader(val_X, val_y)
    test = to_data_loader(test_X, test_y)

    return idx_to_class, train, val, test


def tile_data(arr: np.ndarray, tile_size: int = DEFAULT_TILE_SIZE):
    """
    Split the given `arr` into feature tiles. One row (tile) of the returned arr is one
    "sample" used to train our neural nets.

    This crops `arr` to an AOI that is evenly divisible by tile dimension (trimming off the
    right and bottom edge), then partitions into train/val/test tiles. Input `arr` can be
    2 or 3 dimensional, with the last two dimensions being (rows, cols).

    Returns:
        tiled_arr of shape `(num_tiles, bands, tile_size, tile_size)` if the
        input array was 3D, or `(num_tiles, tile_size, tile_size)` for 2D input.
    """
    dimension = len(arr.shape)
    assert dimension == 2 or dimension == 3, "arr must be 2D or 3D ([bands,] rows, cols)"

    if dimension == 2:
        arr = arr[None, :, :]

    bands, rows, cols = arr.shape
    n_rows = rows // tile_size
    n_cols = cols // tile_size
    cropped_data = arr[:, :n_rows * tile_size, :n_cols * tile_size]

    tiles = (cropped_data.reshape(bands, n_rows, tile_size, n_cols, tile_size)
               .transpose(1, 3, 0, 2, 4)
               .reshape(-1, bands, tile_size, tile_size))

    tile_r = np.arange(n_rows).reshape(-1, 1) % PATTERN.shape[0]
    tile_c = np.arange(n_cols).reshape(1, -1) % PATTERN.shape[1]

    # (total_tiles,) to form [1, 1, ..., 2, 3, 1, 1, ..., 2, 3, ...]
    tile_split = PATTERN[tile_r, tile_c].ravel()

    train = tiles[tile_split == 1]
    val = tiles[tile_split == 2]
    test = tiles[tile_split == 3]

    return train.squeeze(), val.squeeze(), test.squeeze()


def to_data_loader(
    X: np.ndarray,
    y: np.ndarray,
    shuffle: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE
) -> DataLoader:
    # nn.CrossEntropyLoss expects longs.
    dataset = TensorDataset(torch.tensor(X), torch.tensor(y).long())
    return DataLoader(dataset, shuffle=shuffle, batch_size=batch_size)
