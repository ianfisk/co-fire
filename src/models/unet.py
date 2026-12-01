import torch
from torch import nn, Tensor
from typing import NamedTuple

class UNetParams(NamedTuple):
    embed_dim: int
    depth: int
    first_layer_num_channels: int = 16
    num_categories: int = 1
    use_batch_norm: bool = False

    def __str__(self):
        return f"UNet(layer1={self.first_layer_num_channels}, depth={self.depth})"


class UNet(nn.Module):
    def __init__(self, args: UNetParams):
        super().__init__()
        # (start, layer1, ..., layerN, bottom)
        # Depth of 2 and start dim of 16 yields layer channels of: [128, 16, 32, 64]
        channels = [
            args.embed_dim,
            *[
                args.first_layer_num_channels * 2 ** i
                for i in range(args.depth)
            ]
        ]
        print("UNet channels [embed_dim, first_layer_num_channels, ...]:", channels)

        self.norm = nn.BatchNorm2d(args.embed_dim) if args.use_batch_norm else None
        self.down_layers = nn.ModuleList()
        up_layers = []
        for i in range(len(channels) - 2):
            in_ch = channels[i]
            out_ch = channels[i + 1]
            self.down_layers.append(UNetDownLayer(in_ch, out_ch))
            up_layers.append(UNetUpLayer(out_ch * 2, out_ch))
        up_layers.reverse()  # Arrange in order of travel.
        self.up_layers = nn.ModuleList(up_layers)

        self.bottleneck = DoubleConv(channels[-2], channels[-1])
        self.head = nn.Conv2d(args.first_layer_num_channels, args.num_categories, kernel_size=1)

    def forward(self, X: Tensor):
        """
        Input: (batch, embed_dim, tile_rows, tile_cols)
        Output: (batch, num_categories, tile_rows, tile_cols)

        NOTE: nn.CrossEntropyLoss expects logits to be the second dimension.
        """
        if self.norm is not None:
            X = self.norm(X)

        skip_conn_results = []
        for down in self.down_layers:
            X, conv_result = down(X)
            skip_conn_results.append(conv_result)

        X = self.bottleneck(X)

        for down_result, up_layer in zip(skip_conn_results[::-1], self.up_layers):
            X = up_layer(X, down_result)

        return self.head(X)


class UNetDownLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels)
        self.downsample = nn.MaxPool2d(kernel_size=2)

    def forward(self, X):
        X = self.conv(X)
        return self.downsample(X), X


class UNetUpLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, X, skip_connection_X):
        # Input: (batch, embed_dim, tile_rows, tile_cols)
        # Channels reduced by half, then concatenating the skip-connection
        # matrix brings dimensions back up to in_channels.
        # No cropping needed because of padding=1 in the convolutions, which
        # prevents the dimension of input images from being reduced.
        X = self.upsample(X)
        X = torch.cat((skip_connection_X, X), dim=1)
        X = self.conv(X)
        return X


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, padding_mode='reflect'),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, padding_mode='reflect'),
            nn.ReLU(),
        )

    def forward(self, X):
        return self.net(X)


if __name__ == "__main__":
    import argparse
    from split_data import load_surface_fuel_data
    from constants import SEED
    from grad_descent_train_eval import ExperimentRunner

    parser = argparse.ArgumentParser(
        description="Train our best UNet configuration (model 3_2 in hyperparam tuning).")
    parser.add_argument("embeds_file", help="Path to embeddings file")
    parser.add_argument("target_file", help="Path to target data file")
    parser.add_argument("-o", "--output_weights_file", default="unet_final_full.pth",
                        help="File to save output weights to (default: unet_final_full.pth)")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using {device} device.")

    (
        idx_to_surface_fuel_cat,
        full_train_loader,
        full_val_loader,
        full_test_loader
    ) = load_surface_fuel_data(args.embeds_file, args.target_file)
    batch_X, batch_y = next(iter(full_train_loader))
    print("Loaded batch_X.shape, batch_y.shape:", batch_X.shape, batch_y.shape)
    print("Number of training batches  :", len(full_train_loader.dataset))
    print("Number of validation batches:", len(full_val_loader.dataset))
    print("Number of test batches      :", len(full_test_loader.dataset))

    num_surface_fuel_labels = len(idx_to_surface_fuel_cat)
    print(f"Number of surface fuel categories in AOI: {num_surface_fuel_labels}\n")

    # Settings from model 3_2 in hyperparam_tuning/unet.ipynb
    runner = (
        ExperimentRunner(UNet)
            .with_lr(0.001)
            .with_patience(20)
            .with_epochs(200)
            .with_data(full_train_loader, full_val_loader)
            .use_adam()
            .add_experiments(
                UNetParams(
                    embed_dim=128,
                    num_categories=num_surface_fuel_labels,
                    first_layer_num_channels=128,
                    depth=2,
                    use_batch_norm=True,
                ),
            )
    )
    runner_results = runner.run(verbosity=1)

    print("\nRunner results:")
    print(runner_results)

    print("\nSaving state dictionary to", args.output_weights_file)
    model = runner.experiment_results[0].model
    torch.save(model.state_dict(), args.output_weights_file)
