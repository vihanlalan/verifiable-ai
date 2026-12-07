import time
import torch
from pathlib import Path
from torchvision import datasets
from fedverify.experiments.run_baseline_comparison import CONFIG
from fedverify.data.femnist import FEMNISTPartitioner

out_file = Path("./data/partitions_n8_cached.pt")
print(f"Precomputing 5 partition seeds for n=8, writers=20...")

train_ds = datasets.EMNIST(root="./data", split="digits", train=True, download=False)
test_ds = datasets.EMNIST(root="./data", split="digits", train=False, download=False)

x_test = (test_ds.data.unsqueeze(1).float() / 255.0 - 0.1307) / 0.3081
y_test = test_ds.targets

partitions = {}

for seed in CONFIG["seeds"]:
    t0 = time.time()
    partitioner = FEMNISTPartitioner(
        num_clients=CONFIG["num_clients"], writers_per_client=CONFIG["writers_per_client"],
        data_dir="./data", seed=seed,
    )
    raw_loaders, _ = partitioner.partition(batch_size=CONFIG["batch_size"])
    client_tensors = []
    for l in raw_loaders:
        idxs = l.dataset.indices
        x_c = (train_ds.data[idxs].unsqueeze(1).float() / 255.0 - 0.1307) / 0.3081
        y_c = train_ds.targets[idxs]
        client_tensors.append((x_c, y_c))
    partitions[seed] = client_tensors
    print(f"Seed {seed} done in {time.time()-t0:.2f}s")

torch.save({
    "partitions": partitions,
    "eval": (x_test, y_test),
    "batch_size": CONFIG["batch_size"]
}, out_file)
print(f"Saved cached partitions to {out_file} ({out_file.stat().st_size / 1e6:.2f} MB)")
