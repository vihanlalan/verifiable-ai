"""
fedverify/data/real_femnist.py

Real FEMNIST dataset loader & partitioner based on the LEAF benchmark
(Caldas et al., 2018) derived from NIST Special Database 19.

Key Characteristics:
--------------------
- Dataset: Real NIST Special Database 19 handwritten characters.
- Writer IDs: 3,597 genuine human writers from NIST SD 19.
- Data Distribution: Natural non-IID heterogeneity stemming from individual
  human handwriting styles, stroke thickness, slant, and organic class counts.
- Source: Canonical Parquet release by Flower Labs (flwrlabs/femnist).
"""

import io
import os
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


HF_PARQUET_URL = (
    "https://huggingface.co/datasets/flwrlabs/femnist/resolve/"
    "refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)


class RealFEMNISTDataset(Dataset):
    """PyTorch Dataset holding pre-decoded real FEMNIST tensors."""

    def __init__(self, images: torch.Tensor, targets: torch.Tensor, writer_ids: Optional[List[str]] = None):
        """
        Args:
            images     : FloatTensor of shape (N, 1, 28, 28) in [0.0, 1.0]
            targets    : LongTensor of shape (N,)
            writer_ids : Optional list of NIST writer ID strings
        """
        self.images = images
        self.targets = targets
        self.writer_ids = writer_ids

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.images[idx], self.targets[idx]


class RealFEMNISTPartitioner:
    """
    Partitions the genuine LEAF FEMNIST dataset across clients by grouping
    real NIST Special Database 19 writer IDs.
    """

    def __init__(
        self,
        num_clients: int = 5,
        writers_per_client: int = 30,
        digits_only: bool = True,
        data_dir: str = "./data/real_femnist",
        eval_writers: int = 50,
        seed: int = 42,
    ):
        """
        Args:
            num_clients        : number of federated clients (default: 5)
            writers_per_client : number of distinct real NIST writers per client (default: 30)
            digits_only        : whether to restrict to digits 0-9 (default: True)
            data_dir           : local directory to cache femnist.parquet
            eval_writers       : number of held-out real writers for global evaluation (default: 50)
            seed               : random seed for writer allocation
        """
        self.num_clients = num_clients
        self.writers_per_client = writers_per_client
        self.digits_only = digits_only
        self.data_dir = data_dir
        self.parquet_path = os.path.join(data_dir, "femnist.parquet")
        self.eval_writers = eval_writers
        self.seed = seed

    def download_if_needed(self) -> None:
        """Downloads the 200MB Parquet dataset from Hugging Face if not present."""
        os.makedirs(self.data_dir, exist_ok=True)
        if os.path.exists(self.parquet_path):
            return

        print(f"  [RealFEMNIST] Downloading LEAF FEMNIST (NIST SD 19) from Hugging Face...")
        start = time.time()

        def report(count, block_size, total_size):
            if count % 1000 == 0:
                mb_done = (count * block_size) / 1e6
                mb_total = total_size / 1e6
                print(f"  [RealFEMNIST] Download progress: {mb_done:.1f} / {mb_total:.1f} MB")

        urllib.request.urlretrieve(HF_PARQUET_URL, self.parquet_path, reporthook=report)
        print(f"  [RealFEMNIST] Download complete ({time.time() - start:.1f}s) -> {self.parquet_path}")

    @staticmethod
    def _decode_images(image_records: List[Dict]) -> torch.Tensor:
        """
        Decodes PNG bytes into normalized PyTorch FloatTensors.
        Inverts NIST SD 19 (white background, black ink) to standard MNIST format
        (black background, white ink) with values in [0.0, 1.0].
        """
        tensors = []
        for rec in image_records:
            raw_bytes = rec["bytes"]
            img = Image.open(io.BytesIO(raw_bytes)).convert("L")
            arr = np.array(img, dtype=np.float32)
            # Invert: NIST has 255=background, 0=stroke -> standard MNIST 0=background, 1=stroke
            inverted = (255.0 - arr) / 255.0
            tensors.append(inverted)

        stacked = np.stack(tensors, axis=0)  # (N, 28, 28)
        stacked = np.expand_dims(stacked, axis=1)  # (N, 1, 28, 28)
        return torch.from_numpy(stacked)

    def partition(
        self,
        batch_size: int = 64,
        shuffle: bool = True,
    ) -> Tuple[List[DataLoader], DataLoader]:
        """
        Partitions the real FEMNIST dataset by grouping real NIST human writers.

        Returns:
            client_loaders : List[DataLoader], one per client
            eval_loader    : DataLoader for held-out real NIST writers
        """
        self.download_if_needed()

        print(f"\n  [RealFEMNIST] Loading NIST Special Database 19 Parquet...")
        filters = [("character", "<", 10)] if self.digits_only else None
        columns = ["image", "writer_id", "character"]

        start = time.time()
        table = pq.read_table(self.parquet_path, columns=columns, filters=filters)
        print(f"  [RealFEMNIST] Table loaded in {time.time() - start:.2f}s ({table.num_rows:,} samples)")

        writers = np.array(table["writer_id"].to_pylist())
        characters = np.array(table["character"].to_numpy())
        images_col = table["image"]

        unique_writers = np.unique(writers)
        rng = np.random.default_rng(self.seed)
        shuffled_writers = rng.permutation(unique_writers)

        # Allocate held-out writers for evaluation
        eval_writer_set = set(shuffled_writers[: self.eval_writers])
        remaining_writers = shuffled_writers[self.eval_writers :]

        total_client_writers = self.num_clients * self.writers_per_client
        if len(remaining_writers) < total_client_writers:
            raise ValueError(
                f"Requested {total_client_writers} writers across clients, but only "
                f"{len(remaining_writers)} available after reserving {self.eval_writers} for eval."
            )

        print(f"\n  RealFEMNISTPartitioner  source=NIST-SD19  clients={self.num_clients}  writers/client={self.writers_per_client}")
        print(f"  Client      NIST Writers   Samples   Dominant class (plurality)")
        print(f"  -------------------------------------------------------------")

        client_loaders = []
        for c in range(self.num_clients):
            c_writers = set(remaining_writers[c * self.writers_per_client : (c + 1) * self.writers_per_client])
            mask = np.isin(writers, list(c_writers))
            c_indices = np.where(mask)[0]

            # Slice and decode images for this client
            c_img_records = images_col.take(c_indices).to_pylist()
            c_images = self._decode_images(c_img_records)
            c_targets = torch.from_numpy(characters[c_indices]).long()

            c_classes, c_counts = np.unique(characters[c_indices], return_counts=True)
            dom_class = c_classes[np.argmax(c_counts)]
            dom_pct = int(round(np.max(c_counts) / len(c_indices) * 100))

            dataset = RealFEMNISTDataset(c_images, c_targets, writer_ids=list(c_writers))
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
            client_loaders.append(loader)

            print(f"  {c:<10}  {len(c_writers):<13}  {len(c_indices):<8,d}  digit-{dom_class} ({dom_pct}% of samples)")

        # Build held-out evaluation set
        eval_mask = np.isin(writers, list(eval_writer_set))
        eval_indices = np.where(eval_mask)[0]

        # Subsample eval set if too large (e.g. cap at 5,000 for fast eval)
        if len(eval_indices) > 5000:
            eval_indices = rng.choice(eval_indices, size=5000, replace=False)

        eval_records = images_col.take(eval_indices).to_pylist()
        eval_images = self._decode_images(eval_records)
        eval_targets = torch.from_numpy(characters[eval_indices]).long()

        eval_dataset = RealFEMNISTDataset(eval_images, eval_targets)
        eval_loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False)

        print(f"  Eval set    {len(eval_writer_set):<13}  {len(eval_dataset):<8,d}  unseen held-out NIST writers\n")

        return client_loaders, eval_loader
