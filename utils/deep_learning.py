from __future__ import annotations
from typing import Callable
import pandas as pd
from pandas import DataFrame, Series
import numpy as np
from numpy.typing import NDArray
import torch
from torch import Tensor
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence


class TurbidityDataset(Dataset):
    def __init__(
        self,
        site_nos: list[str],
        x_dfs: list[DataFrame],
        y_dfs: list[DataFrame],
        attr_df: DataFrame,
        x_min: DataFrame,
        x_max: DataFrame,
        y_min: DataFrame,
        y_max: DataFrame,
        event_ids: list[int],
    ) -> None:
        self.site_nos: list[str] = site_nos
        self.event_dfs: list[DataFrame] = x_dfs
        self.y_dfs: list[DataFrame] = y_dfs
        self.attr_df: DataFrame = attr_df.sort_index()
        self.x_min: DataFrame = x_min
        self.x_max: DataFrame = x_max
        self.x_min_dict: dict[str, Series] = { # type: ignore
            site_no: row for site_no, row in x_min.iterrows()
        }
        self.x_max_dict: dict[str, Series] = { # type: ignore
            site_no: row for site_no, row in x_max.iterrows()
        }  # type: ignore
        self.y_min: DataFrame = y_min
        self.y_max: DataFrame = y_max
        self.y_min_dict: dict[str, Series] = { # type: ignore
            site_no: row for site_no, row in y_min.iterrows()
        }  # type: ignore
        self.y_max_dict: dict[str, Series] = { # type: ignore
            site_no: row for site_no, row in y_max.iterrows()
        }  # type: ignore
        self.c_min: Series = attr_df.min()
        self.c_max: Series = attr_df.max()
        self.c_attr_norm: DataFrame = (attr_df - self.c_min) / (self.c_max - self.c_min)
        self.event_ids: list[int] = event_ids

        # ==== Construct tensors with data now ==== #
        self.x_tensors: list[Tensor] = []
        self.y_tensors: list[Tensor] = []

        # Forcing tensors
        for site_no, x_df, y_df in zip(self.site_nos, self.event_dfs, self.y_dfs):
            try:
                x_df = x_df.interpolate(method="linear").astype(float)
                x_df = (x_df - self.x_min_dict[site_no]) / (
                    self.x_max_dict[site_no] - self.x_min_dict[site_no]
                )
                y_df = (y_df - self.y_min_dict[site_no]) / (
                    self.y_max_dict[site_no] - self.y_min_dict[site_no]
                )
                x_np: NDArray = x_df.to_numpy()
                y_np: NDArray = y_df.to_numpy()

                x_pt: Tensor = torch.from_numpy(x_np)
                y_pt: Tensor = torch.from_numpy(y_np)

                self.x_tensors.append(x_pt)
                self.y_tensors.append(y_pt)
            except TypeError as tp:
                print(x_df.head())
                raise tp

        # Normalize the attribute tensors
        self.c_attrs_pt: dict[str, Tensor] = {}
        for site_no, row in self.c_attr_norm.iterrows():
            self.c_attrs_pt[site_no] = torch.from_numpy(row.to_numpy())  # type: ignore

    def __len__(self) -> int:
        return len(self.site_nos)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor, Tensor, int]:
        site_no: str = self.site_nos[idx]
        x_seq: Tensor = self.x_tensors[idx].to(torch.float32)
        y_seq: Tensor = self.y_tensors[idx].to(torch.float32)
        c_attr: Tensor = self.c_attrs_pt[site_no].to(torch.float32)
        seq_len: int = x_seq.shape[0]

        return x_seq, y_seq, c_attr, seq_len

    @staticmethod
    def load() -> TurbidityDataset:
        """
        Load this dataset from the disk
        """
        raise NotImplementedError()


class Lstm(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 16,
        num_layers: int = 1,
        output_size: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.hidden_size: int = hidden_size
        self.num_layers: int = num_layers

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )

        # Fully connected layer to map LSTM output to our desired output size
        self.linear = nn.Linear(hidden_size, output_size)

    def forward(self, x: Tensor, lengths: Tensor) -> Tensor:
        """
        Processes the full sequence and returns a prediction for each time step.
        """
        # lstm_out shape: (batch_size, seq_len, hidden_size)
        lstm_out, _ = self.lstm(x)

        # Apply the linear layer to every time step
        # predictions shape: (batch_size, seq_len, output_size)
        predictions = self.linear(lstm_out)

        return predictions


class CnnLstm(nn.Module):
    def __init__(
        self,
        input_size: int,
        cnn_out_channels: int = 32,
        kernel_size: int = 3,
        hidden_size: int = 16,
        num_layers: int = 1,
        output_size: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.hidden_size: int = hidden_size
        self.num_layers: int = num_layers

        # 1D Convolutional layer
        self.cnn = nn.Conv1d(
            in_channels=input_size,
            out_channels=cnn_out_channels,
            kernel_size=kernel_size,
            padding="same",  # Keeps sequence length the same
        )
        self.relu = nn.ReLU()

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=cnn_out_channels,  # Input is now from the CNN
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )

        # Fully connected layer
        self.linear = nn.Linear(hidden_size, output_size)

    def forward(self, x: Tensor, lengths: Tensor) -> Tensor:
        """
        Processes the full sequence through CNN and then LSTM.
        """
        # CNN expects (batch, channels, seq_len)
        x = x.permute(0, 2, 1)
        cnn_out = self.relu(self.cnn(x))

        # LSTM expects (batch, seq_len, features)
        cnn_out = cnn_out.permute(0, 2, 1)
        lstm_out, _ = self.lstm(cnn_out)
        predictions = self.linear(lstm_out)
        return predictions


def collate_fn_pad(
    batch: list[tuple[Tensor, Tensor, Tensor, int]],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Pads the sequences in a batch to the length of the longest sequence in that batch.

    Args:
        batch: A list of tuples, where each tuple contains (x_seq, y_seq, c_attr, seq_len)

    Returns:
        A tuple of padded tensors and lengths: (x_padded, y_padded, c_attrs, lengths)
    """

    # 1. Separate the components
    x_list: list[Tensor] = [item[0] for item in batch]
    y_list: list[Tensor] = [item[1] for item in batch]
    c_attrs_list: list[Tensor] = [item[2] for item in batch]
    lengths: list[int] = [item[3] for item in batch]

    # 2. Pad the dynamic data (X and Y)
    # torch.nn.utils.rnn.pad_sequence handles padding to the longest sequence in the list
    # batch_first=True makes the output shape (batch_size, max_seq_len, num_features)
    x_padded: Tensor = torch.nn.utils.rnn.pad_sequence(
        x_list, batch_first=True, padding_value=0.0
    )
    y_padded: Tensor = torch.nn.utils.rnn.pad_sequence(
        y_list, batch_first=True, padding_value=0.0
    )

    # 3. Stack the static data and lengths
    # Static attributes (C) are the same length for all events/sites, so we just stack them
    c_attrs: Tensor = torch.stack(c_attrs_list)

    # Convert lengths to a LongTensor
    lengths_tensor: Tensor = torch.tensor(lengths, dtype=torch.long)

    # NOTE: You'll typically use the lengths_tensor for torch.nn.utils.rnn.pack_padded_sequence
    # and torch.nn.utils.rnn.pad_packed_sequence in your LSTM forward pass.

    return x_padded, y_padded, c_attrs, lengths_tensor


def collate_fn_pad_and_combine(
    batch: list[tuple[Tensor, Tensor, Tensor, int]], drop_nans: bool = True
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Pads the dynamic sequences (X and Y), broadcasts the static attributes (C)
    and concatenates C with X to form the combined input X_combined,
    and stacks sequence lengths.

    Args:
        batch: A list of tuples, where each tuple contains (x_seq, y_seq, c_attr, seq_len)

    Returns:
        A tuple of tensors: (x_combined, y_padded, lengths)
            - x_combined: Padded dynamic X concatenated with broadcasted static C.
            - y_padded: Padded target sequence Y.
            - lengths: Tensor of original sequence lengths.
    """

    # 1. Separate the components
    x_list: list[Tensor] = [item[0] for item in batch]
    y_list: list[Tensor] = [item[1] for item in batch]
    c_attrs_list: list[Tensor] = [item[2] for item in batch]
    lengths: list[int] = [item[3] for item in batch]

    # 2. Pad the dynamic data (X and Y)
    # Pads to the length of the longest sequence in the batch (Max_Len)
    X_padded: Tensor = pad_sequence(x_list, batch_first=True, padding_value=0.0)
    Y_padded: Tensor = pad_sequence(y_list, batch_first=True, padding_value=0.0)

    # 3. Stack the static data and lengths
    C_attrs: Tensor = torch.stack(c_attrs_list)
    Lengths_tensor: Tensor = torch.tensor(lengths, dtype=torch.long)

    # 4. Combine X_padded and C_attrs 🚀

    # Get Max_Len from the padded X tensor
    max_seq_len: int = X_padded.shape[1]

    # Broadcast C_attrs: [Batch, Attributes] -> [Batch, Max_Len, Attributes]
    # a) Add a time dimension: [Batch, 1, Attributes]
    C_expanded = C_attrs.unsqueeze(1)

    # b) Repeat along the time dimension (Max_Len times)
    C_tiled = C_expanded.repeat(1, max_seq_len, 1)

    # Concatenate X_padded and C_tiled along the feature dimension (dim=2)
    # Final shape: [Batch, Max_Len, Features_X + Attributes]
    X_combined = torch.cat([X_padded, C_tiled], dim=2)

    if drop_nans:
        x_mask: Tensor = X_combined.isnan().sum(dim=(1, 2)) == 0

        # We only need the combined input X, the target Y, and the lengths
        return X_combined[x_mask], Y_padded[x_mask], Lengths_tensor[x_mask]
    else:
        return X_combined, Y_padded, Lengths_tensor


def train_one_epoch_with_masking(
    model: nn.Module,
    data_loader: DataLoader,
    loss_function: nn.Module | Callable[[Tensor, Tensor], Tensor],
    optimizer: Optimizer,
    device: torch.device,
    num_spinup: int = 72,
    print_values: bool = False,
) -> float:
    """
    num_spinup: Number of points to ignore before quantifying the objective function

    Updated to use the data loader providing (X_combined, Y_padded, Lengths_tensor)
    and the LSTM model expecting (features, lengths).
    """
    model.train()
    total_loss = 0.0

    # The data_loader yields (X_combined, Y_padded, Lengths_tensor)
    for features, targets, lengths in data_loader:
        # Move features and targets to device, keeping lengths on CPU
        # for pack_padded_sequence or moving it later if needed for indexing.
        # We'll move lengths to device for mask creation.
        features, targets = features.to(device), targets.to(device)

        # 1. Forward pass
        optimizer.zero_grad()
        # The model's forward now requires both features (X_combined) and lengths
        outputs = model(features, lengths)  # Shape: (batch, max_len, 1)

        # 2. Create the mask from the lengths tensor
        # This creates a boolean tensor of shape (batch, max_len)

        # Padding Mask: True for valid (non-padded) data points
        # padding_mask = torch.arange(max_len, device=device)[None, :] < lengths[:, None]
        padding_mask = torch.full_like(outputs, fill_value=True, dtype=torch.bool)
        for i, length in enumerate(lengths):
            padding_mask[i, length:, :] = False

        # Spinup Mask: True for points after the ignored 'spinup' period
        # spinup_mask = torch.arange(max_len, device=device)[None, :] >= num_spinup
        spinup_mask = torch.full_like(outputs, fill_value=True, dtype=torch.bool)
        spinup_mask[:, :num_spinup, :] = False

        # Combined Mask: True only for valid points *after* spinup
        combined_mask = padding_mask & spinup_mask

        # 3. Apply the mask to flatten and select only the valid time steps
        # We need to unsqueeze the mask to match the output's last dimension (1)
        valid_outputs = outputs[combined_mask]
        valid_targets = targets[combined_mask]

        # 4. Calculate loss on the valid, un-padded data only
        loss = loss_function(valid_outputs, valid_targets)

        # 5. Backward pass and optimization
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
        optimizer.step()

        if loss.isnan().sum() == 0:
            total_loss += loss.item()
        else:
            print("Failed to get any acceptable values")
            print(f"Number of non-nan values: {torch.isfinite(outputs).sum()}")
            print(f"Number of nan values in features: {torch.isnan(features).sum()}")

        if print_values:
            print(f"Loss: {loss.item()}")

    return total_loss / len(data_loader)


def evaluate_epoch_with_masking(
    model: nn.Module,
    loader: DataLoader,
    obj_funcs: list[Callable[[Tensor, Tensor], float]],
    obj_func_names: list[str],
    variable_names: list[str],
    device: torch.device,
    num_spinup: int = 72,
) -> DataFrame:
    """
    Using a dataset, evaluate the dataset provided a list of objective functions which take two tensors: (y_pred, y_act).

    Args:
        model (nn.Module): The neural network model to evaluate.
        loader (DataLoader): DataLoader providing batches of (features, targets, lengths).
        obj_funcs (list[Callable[[Tensor, Tensor], float]]): List of objective functions to compute.
        obj_func_names (list[str]): Names corresponding to the objective functions.
        variable_names (list[str]): Names of the variables to be evaluated.
        device (torch.device): The device to run the evaluation on (e.g., 'cuda' or 'cpu').
        num_spinup (int, optional): Number of initial time steps to ignore in the evaluation. Defaults to 72.

    Returns:
        DataFrame: A pandas DataFrame where each row corresponds to an example and each column to an
                   objective function for a specific variable (e.g., 'NSE_discharge').
    """
    model.eval()

    result_keys = [
        f"{obj_name}_{var_name}"
        for obj_name in obj_func_names
        for var_name in variable_names
    ]
    results: dict[str, list[float]] = {key: [] for key in result_keys}

    with torch.no_grad():
        for features, targets, lengths in loader:
            features, targets = features.to(device), targets.to(device)

            # Forward pass
            outputs = model(features, lengths)

            batch_size = features.shape[0]
            for i in range(batch_size):
                length = lengths[i].item()

                # Determine the valid slice of the sequence for this example
                start_index = num_spinup
                end_index = length

                if start_index >= end_index:
                    # This example is shorter than the spinup period, so no valid data.
                    for key in results:
                        results[key].append(np.nan)
                    continue

                # Get the valid portions of the output and target tensors
                valid_outputs_i = outputs[i, start_index:end_index, :]
                valid_targets_i = targets[i, start_index:end_index, :]

                # Loop through each example and then each variable, calculating the objective functions
                # for each variable individually.
                for obj_name, obj_func in zip(obj_func_names, obj_funcs):
                    for var_idx, var_name in enumerate(variable_names):
                        # Slice tensors for the current variable
                        valid_outputs_var = valid_outputs_i[:, var_idx]
                        valid_targets_var = valid_targets_i[:, var_idx]

                        score = obj_func(valid_outputs_var, valid_targets_var)
                        if isinstance(score, Tensor):
                            score = score.item()

                        result_key = f"{obj_name}_{var_name}"
                        results[result_key].append(score)

    return pd.DataFrame(results)


def rmse_combined(y_pred: Tensor, y_meas: Tensor) -> Tensor:
    """
    Calculate the Root-mean squared error
    """
    mask = y_meas.isfinite()
    err = (y_pred[mask] - y_meas[mask]).pow(2.0).mean() ** 0.5

    log_y_pred = torch.log1p(y_pred)
    log_y_meas = torch.log1p(y_meas)
    log_mask = log_y_meas.isfinite() & log_y_pred.isfinite()
    log_err = (y_pred[log_mask] - y_meas[log_mask]).pow(2.0).mean() ** 0.5

    return err + log_err


def rmse_combined_log(y_pred: Tensor, y_meas: Tensor) -> Tensor:
    """
    Calculate the Root-mean squared error
    """
    mask = y_meas.isfinite()
    err = (y_pred[mask] - y_meas[mask]).pow(2.0).mean() ** 0.5

    exp_y_pred = torch.expm1(y_pred)
    exp_y_meas = torch.expm1(y_meas)
    exp_mask = exp_y_meas.isfinite() & exp_y_pred.isfinite()
    exp_err = (y_pred[exp_mask] - y_meas[exp_mask]).pow(2.0).mean() ** 0.5

    return err + exp_err
