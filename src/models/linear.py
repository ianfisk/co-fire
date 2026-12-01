import torch
from torch import nn, Tensor
from typing import NamedTuple

class FireLinearParams(NamedTuple):
    embed_dim: int
    num_categories: int = 1
    use_batch_norm: bool = False

    def __str__(self):
        return f"Lin(d={self.embed_dim}, out={self.num_categories})"


class FireLinear(nn.Module):
    def __init__(self, args: FireLinearParams):
        super().__init__()
        self.norm = nn.BatchNorm2d(args.embed_dim) if args.use_batch_norm else None
        self.net = nn.Linear(args.embed_dim, args.num_categories)

    def forward(self, X: Tensor):
        """
        Input: (batch, embed_dim, tile_rows, tile_cols)
        Output: (batch, num_categories, tile_rows, tile_cols)

        NOTE: nn.CrossEntropyLoss expects logits to be the second dimension.
        """
        if self.norm is not None:
            X = self.norm(X)

        X = X.permute(0, 2, 3, 1)
        logits = self.net(X)
        return logits.permute(0, 3, 1, 2)

if __name__ == "__main__":
    import argparse
    from split_data import load_surface_fuel_data
    from constants import SEED
    from grad_descent_train_eval import ExperimentRunner

    parser = argparse.ArgumentParser(
        description="Train our best linear configuration (model 3_1 in hyperparam tuning).")
    parser.add_argument("embeds_file", help="Path to embeddings file")
    parser.add_argument("target_file", help="Path to target data file")
    parser.add_argument("-o", "--output_weights_file", default="linear_final_full.pth",
                        help="File to save output weights to (default: linear_final_full.pth)")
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

    # Settings from model 3_1 in hyperparam_tuning/linear.ipynb
    runner = (
        ExperimentRunner(FireLinear)
            .with_lr(0.001)
            .with_patience(10)
            .with_epochs(200)
            .use_adam()
            .with_data(full_train_loader, full_val_loader)
            .add_experiments(
                FireLinearParams(
                    embed_dim=128,
                    num_categories=num_surface_fuel_labels,
                    use_batch_norm=True,
                )
            )
    )
    runner_results = runner.run(verbosity=1)

    print("\nRunner results:")
    print(runner_results)

    print("\nSaving state dictionary to", args.output_weights_file)
    model = runner.experiment_results[0].model
    torch.save(model.state_dict(), args.output_weights_file)

