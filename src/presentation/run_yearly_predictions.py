"""
Generate yearly maps of surface fuels for 2022, 2023, 2024, and 2025
from the trained models.

Run from the root of the repo:
    python -m src.presentation.run_yearly_predictions
"""

import numpy as np
from geotessera import GeoTesseraZarr
import rasterio
from pathlib import Path
import torch
from torch import nn, Tensor
from torch.utils.data import DataLoader, TensorDataset

from ..models.unet import UNet, UNetParams
from .fuel_rendering import surface_fuel_map_to_png, save_fuel_legend

device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

# Foco: (West, South, East, North)
# https://bboxfinder.com/#40.500000,-105.500000,40.900000,-104.800000
FOCO_BBOX = (-105.5, 40.5, -104.8, 40.9)
INFERENCE_TILE_SIZE = 64
DATA_DIR_PREFIX = Path("./data")
TARGET_DATA = DATA_DIR_PREFIX / "surface_fuels_aligned.tif"
MODEL = DATA_DIR_PREFIX / "unet_3_2_full.pth"
MODEL_PARAMS = UNetParams(
                embed_dim=128,
                num_categories=30,
                first_layer_num_channels=128,
                depth=2,
                use_batch_norm=True,
            )


def generate_surface_fuel_prediction(years: tuple[int], gt: GeoTesseraZarr):
    download_embeddings_if_needed(years, gt)
    model = load_model(MODEL, UNet(MODEL_PARAMS))
    run_predictions(model, years)


@torch.no_grad()
def run_predictions(model: nn.Module, years: tuple[int]):
    model.eval()

    labels, transform, crs = read_geo_tif(TARGET_DATA)
    labels = labels.squeeze()

    # Indices <-> fuel categories to reverse map model output.
    classes = np.unique(labels)
    idx_to_surface_fuel_cat = dict(enumerate(classes))
    assert len(idx_to_surface_fuel_cat) == MODEL_PARAMS.num_categories
    idx_to_fuel_code_lookup = torch.zeros(len(idx_to_surface_fuel_cat),
                                          dtype=torch.int16, device=device)
    for idx, surface_fuel_code in idx_to_surface_fuel_cat.items():
        idx_to_fuel_code_lookup[idx] = surface_fuel_code

    for year in years:
        print(f"\n--- Predicting {year} ---")
        year_map = predict_year(model, year, idx_to_fuel_code_lookup)
        save_geo_tif(year_map.cpu().numpy(), transform, crs, file_name=prediction_file_name(year))


def predict_year(model: nn.Module, year: int, idx_to_fuel_code_lookup: Tensor) -> Tensor:
    """
    Predict surface fuels over our AOI. The returned map will be a little smaller
    than original embeddings: it is slightly a cropped to evenly divisible tiles area
    around FoCo.

    Returns: (bands, cropped_rows, cropped_tiles)
    """
    model = model.to(device)

    print(f"Reading embeddings for year {year}.")
    embeddings, *_ = read_geo_tif(embedding_file_name(year))  # (bands, rows, cols)
    tiled_embeds, n_rows, n_cols = prepare_embeddings_for_model(embeddings)
    data_loader = DataLoader(TensorDataset(tiled_embeds), batch_size=512)

    batch_preds = []
    for (batch_X,) in data_loader:
        batch_X = batch_X.to(device)

        print(f"Predicting batch {len(batch_preds) + 1}")
        y_pred: Tensor = model(batch_X)     # (batch, num_categories, tile_sz, tile_sz)
        predictions = y_pred.argmax(dim=1)  # (batch, tile_sz, tile_sz)
        predicted_surface_fuel_codes = idx_to_fuel_code_lookup[predictions].cpu()

        batch_preds.append(predicted_surface_fuel_codes)

    print(f"Concatenating full map for year {year}.")
    all_predictions = torch.cat(batch_preds, dim=0)  # (num_tiles, tile_sz, tile_sz)
    full_map = unpatch_tiles(all_predictions, n_rows, n_cols)
    print(f"Full map shape: {full_map.shape}")

    return full_map


def prepare_embeddings_for_model(
        embeddings: np.ndarray,
        tile_size = INFERENCE_TILE_SIZE
) -> tuple[Tensor, int, int]:
    """
    Tile embeddings for input into our neural nets, not necessarily in the same
    tile size as used for train/val/test splits.

    Returns: (num_tiles, bands, tile_size, tile_size)
    """
    bands, rows, cols = embeddings.shape
    n_rows = rows // tile_size
    n_cols = cols // tile_size
    cropped_data = embeddings[:, :n_rows * tile_size, :n_cols * tile_size]

    tiles = (cropped_data.reshape(bands, n_rows, tile_size, n_cols, tile_size)
               .transpose(1, 3, 0, 2, 4)
               .reshape(-1, bands, tile_size, tile_size))
    return torch.tensor(tiles), n_rows, n_cols


def unpatch_tiles(tiles: Tensor, n_rows: int, n_cols: int) -> Tensor:
    """
    Undo tiling on 3 or 4D tiles:
    (num_tiles, [bands,] tile_size, tile_size) -> (bands, cropped_rows, cropped_cols)
    A `band` dimension is always added to align with our existing geotiffs that always
    have this dimension.
    """
    dimension = len(tiles.shape)
    if dimension == 3:
        tiles = tiles.unsqueeze(1)

    _, bands, tile_size, _ = tiles.shape

    return (tiles.reshape(n_rows, n_cols, bands, tile_size, tile_size)
                .permute(2, 0, 3, 1, 4)
                .reshape(bands, n_rows * tile_size, n_cols * tile_size))


def download_embeddings_if_needed(years: tuple[int], gt: GeoTesseraZarr):
    for year in years:
        file_name = embedding_file_name(year)
        if Path(file_name).exists():
            print(f"Skipping {year} download: embeddings already exist.")
            continue

        print(f"\n--- Downloading {year} embeddings ---")
        foco_embeddings, foco_transform, foco_crs = gt.read_region(FOCO_BBOX, year=year)
        print("Loaded embeddings, transform, and CRS:", foco_embeddings.shape, foco_transform, foco_crs)
        save_geo_tif(np.permute_dims(foco_embeddings, axes=(2, 0, 1)), foco_transform,
            foco_crs, file_name=file_name)


def prediction_file_name(year: int):
    return DATA_DIR_PREFIX / f"{year}_prediction.tif"


def embedding_file_name(year: int):
    return DATA_DIR_PREFIX / f"{year}_foco_bbox_full.tif"


def save_geo_tif(multiband_image: np.ndarray, transform, crs, file_name: Path):
    """
    `multiband_image` should have the shape: (bands, height, width)

    This creates 256x256 tiles internal to the GeoTIFF for each band dimension.
    """

    print(f"saving multiband_image of shape: {multiband_image.shape}")
    bands, height, width = multiband_image.shape

    with rasterio.open(file_name,
                        mode="w",
                        driver="GTiff",
                        crs=crs,
                        transform=transform,
                        width=width,
                        height=height,
                        count=bands,
                        dtype=multiband_image.dtype,
                        tiled=True,
                        blockxsize=256,
                        blockysize=256,
                        compress="deflate",
                        zlevel=6) as dst:
        dst.write(multiband_image)


def read_geo_tif(file_name: Path):
    """Returns: data of shape (bands, height, width), transform, CRS"""
    with rasterio.open(file_name, mode="r") as src:
        src_arr = src.read()

    return src_arr, src.transform, src.crs


def load_model(params_file: Path, empty_model: nn.Module) -> nn.Module:
    empty_model.load_state_dict(torch.load(params_file, weights_only=True))
    return empty_model


if __name__ == "__main__":
    gt = GeoTesseraZarr(cache_dir=DATA_DIR_PREFIX)  # v1.1 dClimate Icechunk store

    years = (2022, 2023, 2024, 2025)
    generate_surface_fuel_prediction(years, gt)

    # Convert tifs to PNGs.
    for year in years:
        surface_fuel_map_to_png(prediction_file_name(year), DATA_DIR_PREFIX / f"{year}_prediction.png")

    surface_fuel_map_to_png(TARGET_DATA, DATA_DIR_PREFIX / f"2022_target_data.png")
    save_fuel_legend(DATA_DIR_PREFIX / "surface_fuel_legend.png")
