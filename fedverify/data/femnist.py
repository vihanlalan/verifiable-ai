"""
fedverify/data/femnist.py

Synthetic writer-simulation partitioner for EMNIST-digits.

Motivation
----------
Dirichlet(alpha=0.5) is a purely synthetic non-IID construction. To create
more realistic heterogeneous partitions, this module constructs *synthetic
writer profiles* whose class-skew statistics approximate those reported for
the LEAF FEMNIST benchmark (Caldas et al. 2018). This is NOT a reproduction
of the actual LEAF pipeline, and does NOT use real NIST Special Database 19
writer IDs.

Implementation
--------------
Uses `torchvision.datasets.EMNIST` (split='digits', 280,000 train samples,
10 classes, same 28×28 grayscale format as MNIST — zero model changes
required) without requiring the LEAF bash pipeline (which is Linux-only
and not portable to Windows).

Synthetic writer profile construction:
  - Each synthetic writer has ONE dominant digit class  (~72% of samples)
  - One secondary class                                 (~20% of samples)
  - Small tail from other classes                       (~8%  of samples)
  - 20–60 samples per writer (LEAF mean ≈ 35, std ≈ 15)

This two-level non-IID structure (class skew + quantity skew) is designed
to approximate the empirical statistics of LEAF FEMNIST without relying on
the actual writer metadata from NIST SD19.

Reference:
  Caldas et al., "LEAF: A Benchmark for Federated Settings", 2018.
  arXiv:1812.01097

Usage:
    partitioner = FEMNISTPartitioner(num_clients=5, data_dir="./data")
    client_loaders, eval_loader = partitioner.partition(batch_size=64)
"""

import random
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


class FEMNISTPartitioner:
    """
    Partitions EMNIST into per-client datasets using synthetic writer
    profiles whose class-skew statistics approximate the LEAF FEMNIST
    benchmark.

    **Important**: These are NOT real NIST writer IDs. Each "writer" is
    a synthetic profile constructed by sampling from class-level index
    pools with controlled skew ratios.

    Each synthetic writer profile:
      - Has 1 primary digit class  (PRIMARY_RATIO  of their samples)
      - Has 1 secondary class      (SECONDARY_RATIO of their samples)
      - Has small tail from others (remainder)
      - Has between MIN_SAMPLES and MAX_SAMPLES total samples

    Each FL *client* aggregates `writers_per_client` individual synthetic
    writers, preserving the class-skew of the underlying profiles while
    giving each client enough samples for meaningful local training.
    This approximates the real-world setup where an FL node (e.g., a
    hospital) contributes data from many individual users.

    LEAF FEMNIST empirical statistics this approximates:
      - Mean samples/writer : ~35
      - Std  samples/writer : ~15
      - Writers available   : 3,597  (we sample num_clients × writers_per_client)
    """

    MIN_SAMPLES     = 20
    MAX_SAMPLES     = 60
    PRIMARY_RATIO   = 0.72
    SECONDARY_RATIO = 0.20
    # Tail gets the remainder (~0.08) from a third randomly chosen class

    def __init__(
        self,
        num_clients:       int = 5,
        writers_per_client: int = 100,
        data_dir:          str = "./data",
        seed:              int = 42,
    ):
        """
        Args:
            num_clients        : number of FL clients to create
            writers_per_client : how many individual writers to pool per client.
                                 Each writer contributes ~35 samples.
                                 Default 100 -> ~3,500 samples/client, which
                                 matches a realistic institution-level FL node.
                                 Set to 1 to get the raw per-writer split.
            data_dir           : root directory for torchvision downloads
            seed               : RNG seed for reproducibility
        """
        self.num_clients        = num_clients
        self.writers_per_client = writers_per_client
        self.data_dir           = data_dir
        self.seed               = seed

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def partition(self, batch_size: int = 64) -> Tuple[List[DataLoader], DataLoader]:
        """
        Downloads EMNIST-digits (if not cached), builds a pool of simulated
        writers, groups them into clients (`writers_per_client` writers each),
        and returns DataLoaders.

        Returns:
            client_loaders : list[DataLoader]  -- one per client
            eval_loader    : DataLoader        -- full EMNIST-digits test set
        """
        rng    = random.Random(self.seed)
        np_rng = np.random.RandomState(self.seed)

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])

        # torchvision's hardcoded EMNIST URL (itl.nist.gov/.../gzip.zip) now
        # 302-redirects to a NIST landing page instead of the archive, since
        # NIST reorganized their site -- this breaks the download with a
        # "File not found or corrupted" error. biometrics.nist.gov still
        # serves the same file (verified: same md5, same ~562MB zip).
        datasets.EMNIST.url = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"

        # -- Download / load EMNIST digits --
        train_ds = datasets.EMNIST(
            root=self.data_dir, split="digits",
            train=True, download=True, transform=transform,
        )
        test_ds = datasets.EMNIST(
            root=self.data_dir, split="digits",
            train=False, download=True, transform=transform,
        )

        # Build class -> [indices] map using the targets tensor directly
        # (fast: no per-sample __getitem__ calls)
        targets = torch.as_tensor(train_ds.targets)
        class_to_indices: Dict[int, List[int]] = {
            c: (targets == c).nonzero(as_tuple=True)[0].tolist()
            for c in range(10)
        }

        # -- Build the full writer pool --
        writer_pool = self._build_writer_pool(class_to_indices, np_rng)

        needed = self.num_clients * self.writers_per_client
        if len(writer_pool) < needed:
            raise ValueError(
                f"Writer pool has {len(writer_pool)} writers but need "
                f"{self.num_clients} clients x {self.writers_per_client} "
                f"writers/client = {needed}."
            )

        # Sample writers and group into clients
        chosen_writers = rng.sample(writer_pool, needed)
        client_groups  = [
            chosen_writers[i * self.writers_per_client : (i + 1) * self.writers_per_client]
            for i in range(self.num_clients)
        ]

        # -- Print summary table --
        print(
            f"\n  FEMNISTPartitioner  "
            f"strategy=writer-partitioned  "
            f"clients={self.num_clients}  "
            f"writers_per_client={self.writers_per_client}"
        )
        print(f"  {'Client':<10} {'Samples':>8}   {'Dominant class (plurality)':}")
        print(f"  {'-' * 45}")

        client_loaders = []
        for cid, group in enumerate(client_groups):
            # Pool all indices from the group of writers
            all_indices: List[int] = []
            class_counts: Dict[int, int] = defaultdict(int)
            for w in group:
                all_indices.extend(w["indices"])
                class_counts[w["primary"]] += len(w["indices"])

            dominant = max(class_counts, key=class_counts.__getitem__)
            pct      = class_counts[dominant] / max(len(all_indices), 1) * 100

            subset = Subset(train_ds, all_indices)
            # drop_last avoids a stray final batch of size 1, which crashes
            # BatchNorm1d during training ("Expected more than 1 value per
            # channel"); harmless here since we only lose <batch_size samples.
            loader = DataLoader(subset, batch_size=batch_size, shuffle=True, drop_last=True)
            client_loaders.append(loader)
            print(
                f"  {cid:<10} {len(all_indices):>8,}   "
                f"digit-{dominant} ({pct:.0f}% of samples)"
            )

        eval_loader = DataLoader(test_ds, batch_size=1000, shuffle=False)
        return client_loaders, eval_loader

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_writer_pool(
        self,
        class_to_indices: Dict[int, List[int]],
        rng: np.random.RandomState,
    ) -> List[Dict]:
        """
        Generates the full pool of simulated writers by exhausting each
        class's index list in chunks (~MIN_SAMPLES..MAX_SAMPLES each).

        Returns a list of dicts: {indices, primary, secondary}
        """
        writers: List[Dict] = []
        all_classes = list(class_to_indices.keys())

        for primary_class in all_classes:
            pool = class_to_indices[primary_class].copy()
            rng.shuffle(pool)

            pos = 0
            while pos + self.MIN_SAMPLES <= len(pool):
                # How many primary-class samples for this writer?
                writer_size  = int(rng.randint(self.MIN_SAMPLES, self.MAX_SAMPLES + 1))
                n_primary    = min(writer_size, len(pool) - pos)
                primary_idxs = pool[pos : pos + n_primary]
                pos += n_primary

                # Secondary class
                other = [c for c in all_classes if c != primary_class]
                secondary_class = int(rng.choice(other))
                sec_pool = class_to_indices[secondary_class]

                n_sec = max(1, int(round(n_primary * self.SECONDARY_RATIO)))
                n_sec = min(n_sec, len(sec_pool))
                sec_idxs = rng.choice(sec_pool, size=n_sec, replace=False).tolist()

                # Tail class (any remaining class)
                n_tail = max(0, n_primary - int(round(n_primary * self.PRIMARY_RATIO)) - n_sec)
                tail_idxs: List[int] = []
                if n_tail > 0:
                    tail_candidates = [c for c in all_classes
                                       if c != primary_class and c != secondary_class]
                    if tail_candidates:
                        tail_class = int(rng.choice(tail_candidates))
                        tail_pool  = class_to_indices[tail_class]
                        n_tail     = min(n_tail, len(tail_pool))
                        tail_idxs  = rng.choice(tail_pool, size=n_tail, replace=False).tolist()

                writer_indices = (
                    [int(i) for i in primary_idxs[:int(round(n_primary * self.PRIMARY_RATIO))]]
                    + [int(i) for i in sec_idxs]
                    + [int(i) for i in tail_idxs]
                )
                rng.shuffle(writer_indices)

                writers.append({
                    "indices"  : writer_indices,
                    "primary"  : primary_class,
                    "secondary": secondary_class,
                })

        return writers
