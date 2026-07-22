"""
fedverify/core/partitioner.py

DataPartitioner -- distributes any labeled dataset across federated clients.

Supports two strategies:
  1. IID (random split)       : unrealistic baseline, useful for sanity checks
  2. Non-IID (Dirichlet)      : realistic heterogeneous distribution,
                                standard in federated learning research

The partitioner operates on label arrays, making it dataset-agnostic.
It works with MNIST, CIFAR, ogbn-arxiv node labels, or any other
classification dataset without modification.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, Subset, DataLoader
from typing import List, Optional, Union, Tuple


class DataPartitioner:
    """
    Partitions a dataset across N federated clients.

    Dirichlet partitioning is the standard in FL research because it
    produces realistic label heterogeneity. The alpha parameter controls
    how non-IID the distribution is:

      alpha -> inf  : approaches IID (uniform across all clients)
      alpha = 1.0   : moderate heterogeneity
      alpha = 0.5   : high heterogeneity (recommended default)
      alpha -> 0    : extreme non-IID (each client sees ~1 class)

    References:
      Measuring the Effects of Non-Identical Data Distribution for
      Federated Visual Classification (Hsieh et al., 2020)
    """

    def __init__(
        self,
        num_clients: int,
        strategy: str  = "dirichlet",
        alpha: float   = 0.5,
        seed: int      = 42,
        min_samples: int = 10,
    ):
        """
        Args:
            num_clients  : number of federated clients
            strategy     : "dirichlet" or "iid"
            alpha        : Dirichlet concentration parameter (ignored for iid)
            seed         : random seed for reproducibility
            min_samples  : minimum samples per client (prevents empty clients)
        """
        assert strategy in ("dirichlet", "iid"), \
            f"Unknown strategy '{strategy}'. Choose 'dirichlet' or 'iid'."
        assert num_clients >= 2, "Need at least 2 clients."
        assert alpha > 0, "alpha must be positive."

        self.num_clients = num_clients
        self.strategy    = strategy
        self.alpha       = alpha
        self.seed        = seed
        self.min_samples = min_samples

    def partition(
        self,
        dataset: Dataset,
        labels: Union[torch.Tensor, np.ndarray, List],
        batch_size: int = 32,
        **dataloader_kwargs,
    ) -> Tuple[List[DataLoader], List[np.ndarray]]:
        """
        Partitions the dataset and returns per-client DataLoaders.

        Args:
            dataset           : any PyTorch Dataset
            labels            : 1D array of integer class labels (same length as dataset)
            batch_size        : batch size for all client DataLoaders
            **dataloader_kwargs : passed directly to DataLoader (e.g. num_workers)

        Returns:
            (dataloaders, index_splits)
              dataloaders  : list of DataLoader, one per client
              index_splits : list of numpy arrays with the dataset indices
                             assigned to each client (useful for analysis)
        """
        labels = self._to_numpy(labels)
        assert len(labels) == len(dataset), \
            f"labels length {len(labels)} != dataset length {len(dataset)}"

        if self.strategy == "dirichlet":
            index_splits = self._dirichlet_split(labels)
        else:
            index_splits = self._iid_split(labels)

        # Build DataLoaders
        dataloaders = []
        for indices in index_splits:
            subset = Subset(dataset, indices.tolist())
            loader = DataLoader(
                subset,
                batch_size = batch_size,
                shuffle    = True,
                **dataloader_kwargs,
            )
            dataloaders.append(loader)

        self._print_summary(index_splits, labels)
        return dataloaders, index_splits

    def partition_indices(
        self,
        indices: torch.Tensor,
        labels: Union[torch.Tensor, np.ndarray],
    ) -> List[torch.Tensor]:
        """
        Partitions a tensor of indices (e.g. ogbn-arxiv train_idx) directly.
        Returns a list of torch.Tensor index sets, one per client.
        Used for graph datasets where you operate on node indices
        rather than a standard PyTorch Dataset.

        Args:
            indices : 1D tensor of node/sample indices to partition
            labels  : labels for ALL nodes (indexed by `indices`)

        Returns:
            List of torch.Tensor, one per client
        """
        np.random.seed(self.seed)
        labels_np  = self._to_numpy(labels)
        node_labels = labels_np[indices.numpy()] if isinstance(indices, torch.Tensor) \
                      else labels_np[np.array(indices)]

        if self.strategy == "dirichlet":
            raw_splits = self._dirichlet_split(node_labels)
        else:
            raw_splits = self._iid_split(node_labels)

        # Map local positions back to original indices
        idx_np = indices.numpy() if isinstance(indices, torch.Tensor) else np.array(indices)
        result = [torch.tensor(idx_np[split], dtype=torch.long) for split in raw_splits]

        self._print_summary(raw_splits, node_labels)
        return result

    # ------------------------------------------------------------------
    # Splitting strategies
    # ------------------------------------------------------------------

    def _dirichlet_split(self, labels: np.ndarray) -> List[np.ndarray]:
        """
        Dirichlet-based non-IID split.

        For each class, samples a proportion vector from Dir(alpha)
        and assigns that fraction of class samples to each client.
        """
        np.random.seed(self.seed)
        num_classes    = len(np.unique(labels))
        client_indices = [[] for _ in range(self.num_clients)]

        for cls in range(num_classes):
            cls_idx = np.where(labels == cls)[0]
            np.random.shuffle(cls_idx)

            if len(cls_idx) == 0:
                continue

            # Sample proportions and convert to counts
            proportions = np.random.dirichlet(
                alpha = np.repeat(self.alpha, self.num_clients)
            )
            counts = (proportions * len(cls_idx)).astype(int)

            # Fix rounding so all samples are assigned
            diff = len(cls_idx) - counts.sum()
            counts[np.argmax(counts)] += diff

            # Distribute
            ptr = 0
            for c, count in enumerate(counts):
                client_indices[c].extend(cls_idx[ptr:ptr + count].tolist())
                ptr += count

        # Enforce minimum samples per client
        all_idx = np.concatenate([np.array(ci) for ci in client_indices])
        for c in range(self.num_clients):
            if len(client_indices[c]) < self.min_samples:
                needed = self.min_samples - len(client_indices[c])
                donor  = max(range(self.num_clients), key=lambda x: len(client_indices[x]))
                extra  = client_indices[donor][:needed]
                client_indices[c].extend(extra)
                client_indices[donor] = client_indices[donor][needed:]

        return [np.array(ci) for ci in client_indices]

    def _iid_split(self, labels: np.ndarray) -> List[np.ndarray]:
        """
        IID random split -- equal-size random partitions.
        Used as a baseline comparison against non-IID results.
        """
        np.random.seed(self.seed)
        all_idx   = np.arange(len(labels))
        np.random.shuffle(all_idx)
        return np.array_split(all_idx, self.num_clients)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _to_numpy(labels) -> np.ndarray:
        if isinstance(labels, torch.Tensor):
            return labels.squeeze().numpy()
        return np.array(labels).squeeze()

    def _print_summary(self, splits: List[np.ndarray], labels: np.ndarray):
        """Prints a per-client sample count summary."""
        print(f"\n  DataPartitioner -- strategy={self.strategy}"
              + (f", alpha={self.alpha}" if self.strategy == "dirichlet" else ""))
        print(f"  {'Client':<10} {'Samples':>10}")
        print("  " + "-" * 22)
        for i, split in enumerate(splits):
            print(f"  {i:<10} {len(split):>10,}")
        print()