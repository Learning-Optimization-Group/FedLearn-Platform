# =============================================================================
# data.py - ECG Data Loading and Preprocessing for Federated Learning
# =============================================================================

import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


class ECGDataset(Dataset):
    """PyTorch Dataset for ECG signals."""

    def __init__(self, X, y):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def _find_peaks(signal: np.ndarray, height: Optional[float] = None, distance: int = 1) -> np.ndarray:
    """Pure-NumPy 1D local maxima peak finder matching minimum height and separation."""
    x = np.asarray(signal, dtype=float)
    n = len(x)
    if n < 3:
        return np.array([], dtype=int)

    peaks = []
    i = 1
    while i < n - 1:
        if x[i - 1] < x[i]:
            ahead = i + 1
            while ahead < n - 1 and x[ahead] == x[i]:
                ahead += 1
            if x[ahead] < x[i]:
                mid = (i + ahead - 1) // 2
                if height is None or x[mid] >= height:
                    peaks.append(mid)
                i = ahead
                continue
        i += 1

    peak_arr = np.asarray(peaks, dtype=int)
    if len(peak_arr) <= 1 or distance <= 1:
        return peak_arr

    order = np.argsort(x[peak_arr], kind="stable")[::-1]
    keep = np.ones(len(peak_arr), dtype=bool)
    for idx in order:
        if keep[idx]:
            p = peak_arr[idx]
            for j in range(len(peak_arr)):
                if j != idx and keep[j] and abs(peak_arr[j] - p) < distance:
                    keep[j] = False
    return peak_arr[keep]


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """Z-score normalize a 1D ECG signal."""
    mean = np.mean(signal)
    std = np.std(signal)
    if std < 1e-10:
        return np.zeros_like(signal)
    return (signal - mean) / std


def detect_r_peaks(signal: np.ndarray, height: float = 0.3, distance_pct: float = 0.05) -> np.ndarray:
    """Detect R-peak indices in a normalized ECG waveform without scipy."""
    normalized = normalize_signal(signal)
    min_distance = max(1, int(len(signal) * distance_pct))
    return _find_peaks(normalized, height=height, distance=min_distance)


def align_signal(signal: np.ndarray, target_length: int = 140, r_peak_position: float = 0.3) -> np.ndarray:
    """Align a normalized ECG signal around its primary R-peak."""
    normalized = normalize_signal(signal)
    peaks = detect_r_peaks(signal)
    if len(peaks) == 0:
        result = np.zeros(target_length)
        copy_len = min(len(normalized), target_length)
        result[:copy_len] = normalized[:copy_len]
        return result

    main_peak = int(peaks[0])
    offset = int(target_length * r_peak_position)
    aligned = np.zeros(target_length)
    start_idx = max(0, main_peak - offset)
    end_idx = min(len(signal), main_peak + (target_length - offset))
    for i in range(start_idx, end_idx):
        target_idx = i - main_peak + offset
        if 0 <= target_idx < target_length:
            aligned[target_idx] = normalized[i]
    return aligned


def preprocess_ecg(df: pd.DataFrame, label_col: str = "target", target_length: int = 140) -> pd.DataFrame:
    """Preprocess raw ECG dataframe columns into aligned signal features plus target label."""
    signal_cols = [col for col in df.columns if col != label_col]
    processed = []
    for idx in range(len(df)):
        signal = df.iloc[idx][signal_cols].values.astype(float)
        processed.append(align_signal(signal, target_length))
    new_cols = [f"signal_{i}" for i in range(target_length)]
    df_processed = pd.DataFrame(processed, columns=new_cols)
    df_processed[label_col] = df[label_col].values
    return df_processed


def _default_synthetic_ecg(
    n_samples: int = 1000, n_features: int = 140, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic binary ECG-shaped synthetic fallback data."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, n_features)).astype(np.float32)
    y = rng.integers(0, 2, size=n_samples, dtype=np.int64)
    return X, y


def dirichlet_split(labels: np.ndarray, num_clients: int, alpha: float = 0.5, seed: int = 42):
    """Split data indices across clients via a seeded Dirichlet distribution."""
    rng = np.random.default_rng(seed)
    num_classes = len(np.unique(labels))
    label_distribution = rng.dirichlet([alpha] * num_clients, num_classes)
    client_indices = [[] for _ in range(num_clients)]

    for k in range(num_classes):
        idx_k = np.where(labels == k)[0]
        rng.shuffle(idx_k)
        proportions = label_distribution[k]
        splits = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
        for i, idx in enumerate(np.split(idx_k, splits)):
            client_indices[i].extend(idx)

    for i in range(num_clients):
        rng.shuffle(client_indices[i])

    return client_indices


def get_or_create_split(
    X: np.ndarray,
    y: np.ndarray,
    num_clients: int,
    alpha: float,
    data_fraction: float,
    test_size: float = 0.2,
    seed: int = 42,
):
    """Load an existing cached split or build and persist a deterministic split."""
    cache_dir = Path("./data_splits")
    cache_dir.mkdir(exist_ok=True)
    split_file = (
        cache_dir / f"ecg_clients{num_clients}_alpha{alpha}_frac{data_fraction}_seed{seed}.pkl"
    )
    y = y.astype(int)

    if split_file.exists():
        print(f"Loading existing data split from {split_file}")
        with open(split_file, "rb") as f:
            split_data = pickle.load(f)
        return (
            split_data["X_train"],
            split_data["X_test"],
            split_data["y_train"],
            split_data["y_test"],
            split_data["client_indices"],
        )

    print(f"Creating new data split and saving to {split_file}")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    if data_fraction < 1.0:
        num_samples = max(1, int(len(X_train) * data_fraction))
        indices = np.random.default_rng(seed).permutation(len(X_train))[:num_samples]
        X_train = X_train[indices]
        y_train = y_train[indices]
        print(f"Using {data_fraction * 100}% of training data: {num_samples} samples")

    client_indices_list = dirichlet_split(y_train, num_clients, alpha, seed)
    split_data = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "client_indices": client_indices_list,
    }
    with open(split_file, "wb") as f:
        pickle.dump(split_data, f)

    print(f"\nData distribution across {num_clients} clients:")
    for i, indices in enumerate(client_indices_list):
        client_labels = y_train[indices]
        print(
            f"  Client {i}: {len(indices)} samples "
            f"(Normal: {np.sum(client_labels == 0)}, Abnormal: {np.sum(client_labels == 1)})"
        )
    print(
        f"\nTest set: {len(X_test)} samples "
        f"(Normal: {np.sum(y_test == 0)}, Abnormal: {np.sum(y_test == 1)})"
    )

    return X_train, X_test, y_train, y_test, client_indices_list


def get_ecg_loaders(
    X: Optional[np.ndarray] = None,
    y: Optional[np.ndarray] = None,
    client_id: int = 0,
    num_clients: int = 5,
    batch_size_train: int = 128,
    batch_size_test: int = 128,
    data_fraction: float = 1.0,
    alpha: float = 0.5,
    test_size: float = 0.2,
    num_workers: int = 0,
    seed: int = 42,
):
    """Prepare train and shared test DataLoaders for a specific client."""
    if X is None or y is None:
        X, y = _default_synthetic_ecg(seed=seed)

    X_train, X_test, y_train, y_test, client_indices_list = get_or_create_split(
        X=X,
        y=y,
        num_clients=num_clients,
        alpha=alpha,
        data_fraction=data_fraction,
        test_size=test_size,
        seed=seed,
    )

    client_indices = client_indices_list[client_id]
    X_client = X_train[client_indices]
    y_client = y_train[client_indices]

    train_dataset = ECGDataset(X_client, y_client)
    test_dataset = ECGDataset(X_test, y_test)
    pin_mem = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size_train,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size_test,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )

    data_info = {
        "client_id": client_id,
        "num_clients": num_clients,
        "train_samples": len(train_dataset),
        "test_samples": len(test_dataset),
        "train_normal": int(np.sum(y_client == 0)),
        "train_abnormal": int(np.sum(y_client == 1)),
        "test_normal": int(np.sum(y_test == 0)),
        "test_abnormal": int(np.sum(y_test == 1)),
        "input_dim": X.shape[1],
        "alpha": alpha,
        "data_fraction": data_fraction,
    }

    print(f"\n{'=' * 60}")
    print(f"CLIENT {client_id} DATA LOADED")
    print(f"{'=' * 60}")
    print(f"Training samples: {data_info['train_samples']}")
    print(f"  - Normal: {data_info['train_normal']}")
    print(f"  - Abnormal: {data_info['train_abnormal']}")
    print(f"Test samples: {data_info['test_samples']}")
    print(f"  - Normal: {data_info['test_normal']}")
    print(f"  - Abnormal: {data_info['test_abnormal']}")
    print(f"Input dimension: {data_info['input_dim']}")
    print(f"{'=' * 60}\n")

    return train_loader, test_loader, data_info


def get_test_loader(
    X: Optional[np.ndarray] = None,
    y: Optional[np.ndarray] = None,
    num_clients: int = 5,
    batch_size: int = 128,
    alpha: float = 0.5,
    data_fraction: float = 1.0,
    test_size: float = 0.2,
    num_workers: int = 0,
    seed: int = 42,
):
    """Get shared held-out test DataLoader for server-side evaluation."""
    if X is None or y is None:
        X, y = _default_synthetic_ecg(seed=seed)

    _, X_test, _, y_test, _ = get_or_create_split(
        X=X,
        y=y,
        num_clients=num_clients,
        alpha=alpha,
        data_fraction=data_fraction,
        test_size=test_size,
        seed=seed,
    )

    test_dataset = ECGDataset(X_test, y_test)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    data_info = {
        "test_samples": len(test_dataset),
        "test_normal": int(np.sum(y_test == 0)),
        "test_abnormal": int(np.sum(y_test == 1)),
        "input_dim": X.shape[1],
    }

    return test_loader, data_info
