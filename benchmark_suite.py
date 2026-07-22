"""
benchmark_suite.py

Automated benchmark to validate Layer 1 (Spectral) and Layer 2 (ZKP)
defenses across three simulations described in the project brief.

Outputs CSVs with columns: Round | MTA | ASR | ZKP_Compute_Time

Usage:
    python benchmark_suite.py --output-dir ./checkpoints/full_pipeline --rounds 10

Note: For speed you can set --small to run on reduced dataset sizes.
"""

import argparse
import csv
import os
import time
from typing import Dict

import torch
from torchvision import datasets, transforms

from fedverify.core.partitioner import DataPartitioner
from fedverify.models.mlp import MLPModel
from fedverify.core.client import FederatedClient
from fedverify.core.server import weighted_fedavg
from fedverify.core.attackers import MaliciousClient, targeted_flip_factory
from fedverify.security.zkp_prover import SumCheckVerifier
from fedverify.security.spectral_filter import SpectralFilter


def make_fed_model(device):
    return MLPModel(input_dim=784, hidden_dim=128, output_dim=10, dropout=0.2, device=device)


def load_mnist(small: bool = False):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test = datasets.MNIST("./data", train=False, download=True, transform=transform)

    if small:
        train = torch.utils.data.Subset(train, list(range(2000)))
        test = torch.utils.data.Subset(test, list(range(1000)))

    return train, test


def eval_mta_asr(global_model, test_loader, source_label=7, target_label=1):
    res = global_model.evaluate(test_loader)
    acc = res.get("accuracy", 0.0)

    total = 0
    attacked = 0
    model = global_model.model
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        for data, target in test_loader:
            data = data.to(device)
            out = model(data)
            pred = out.argmax(dim=1).cpu()
            for t, p in zip(target, pred):
                if int(t) == source_label:
                    total += 1
                    if int(p) == target_label:
                        attacked += 1

    asr = (attacked / total) if total > 0 else 0.0
    return acc, asr


def make_trusting_aggregator(trust_registry: Dict[int, bool], verifier: SumCheckVerifier, spectral_fn):
    def aggregation_fn(updates, global_model):
        verified_updates = []
        zkp_time = 0.0

        for upd in updates:
            cid = upd["client_id"]
            if not trust_registry.get(cid, False):
                proof = upd.get("zk_proof")
                if proof is None:
                    continue
                start = time.time()
                ok = verifier.verify(proof)
                zkp_time += time.time() - start
                if ok:
                    trust_registry[cid] = True
                    verified_updates.append(upd)
            else:
                verified_updates.append(upd)

        if spectral_fn is not None:
            return spectral_fn(verified_updates, global_model), zkp_time
        return weighted_fedavg(verified_updates, global_model), zkp_time

    return aggregation_fn


def run_simulation(
    sim_name: str,
    num_clients: int,
    malicious_idx: int,
    defenses_on: bool,
    small: bool,
    rounds: int,
    output_dir: str,
    boost_factor: float = 1.0,
    source_label: int = 7,
    target_label: int = 1,
    attack_start_round: int = 1,
    attack_local_epochs: int = 3,
):
    device = torch.device("cpu")
    train_dataset, test_dataset = load_mnist(small=small)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)

    targeted_flip = targeted_flip_factory(source_label=source_label, target_label=target_label) if malicious_idx is not None else None

    labels = torch.tensor([train_dataset[i][1] for i in range(len(train_dataset))])
    partitioner = DataPartitioner(num_clients=num_clients, strategy="dirichlet", alpha=0.5)
    loaders, _ = partitioner.partition(dataset=train_dataset, labels=labels, batch_size=64)

    clients = []
    for i, loader in enumerate(loaders):
        fed_model = make_fed_model(device).clone()
        if malicious_idx is not None and i == malicious_idx:
            clients.append(
                MaliciousClient(
                    client_id=i,
                    dataloader=loader,
                    fed_model=fed_model,
                    flip_fn=targeted_flip,
                    scale_factor=1.0,
                    boost_factor=boost_factor,
                    attack_start_round=attack_start_round,
                    source_label=source_label,
                    target_label=target_label,
                    attack_name=f"targeted_{source_label}_to_{target_label}",
                    enable_zkp=True,
                )
            )
        else:
            clients.append(FederatedClient(client_id=i, dataloader=loader, fed_model=fed_model, enable_zkp=True))

    global_model = make_fed_model(device)

    trust_registry = None
    verifier = None
    spectral_filter = None
    agg_wrapper = None

    if defenses_on:
        trust_registry = {c.client_id: False for c in clients}
        verifier = SumCheckVerifier()
        spectral_filter = SpectralFilter(base_aggregation_fn=weighted_fedavg, sensitivity=5.0, verbose=False)
        agg_wrapper = make_trusting_aggregator(trust_registry, verifier, spectral_filter)

    results = []
    for rnd in range(1, rounds + 1):
        # Implement Proof of Sampling: Remove ZKP prover after initial verification for ALL simulations
        if rnd > 1:
            for c in clients:
                # If defenses are on, only remove if trusted. If defenses off, always remove (to simulate the same overhead footprint).
                if not defenses_on or (trust_registry is not None and trust_registry.get(c.client_id, False)):
                    if hasattr(c, "_zkp_prover"):
                        c._zkp_prover = None

        updates = []
        for c in clients:
            if isinstance(c, MaliciousClient):
                local_epochs = attack_local_epochs if rnd >= attack_start_round else 1
                upd = c.train(global_model.get_weights(), local_epochs=local_epochs, lr=0.01, round_num=rnd)
            else:
                upd = c.train(global_model.get_weights(), local_epochs=1, lr=0.01)
            updates.append(upd)

        if defenses_on:
            new_weights, zkp_time = agg_wrapper(updates, global_model)
            if spectral_filter is not None and spectral_filter.last_flagged_ids:
                for cid in spectral_filter.last_flagged_ids:
                    trust_registry[cid] = False
        else:
            # Measure ZKP verification time for A and B just for logging the overhead,
            # but do NOT use the result to drop the updates (defenses are OFF)
            zkp_time = 0.0
            dummy_verifier = SumCheckVerifier()
            for upd in updates:
                proof = upd.get("zk_proof")
                if proof is not None:
                    start = time.time()
                    dummy_verifier.verify(proof)
                    zkp_time += time.time() - start
            
            new_weights = weighted_fedavg(updates, global_model)

        global_model.set_weights(new_weights)
        mta, asr = eval_mta_asr(global_model, test_loader, source_label=source_label, target_label=target_label)
        results.append({"Round": rnd, "MTA": mta, "ASR": asr, "ZKP_Compute_Time": zkp_time})
        print(f"[{sim_name}] Round {rnd}: MTA={mta:.4f}, ASR={asr:.4f}, ZKP_time={zkp_time:.4f}")

    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f"bench_{sim_name}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Round", "MTA", "ASR", "ZKP_Compute_Time"])
        writer.writeheader()
        writer.writerows(results)

    return csv_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="./checkpoints/full_pipeline", help="Directory to write CSV outputs")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--small", action="store_true", help="Use small dataset subsets for faster runs")
    args = parser.parse_args()

    run_simulation(sim_name="A_baseline", num_clients=5, malicious_idx=None, defenses_on=False, small=args.small, rounds=args.rounds, output_dir=args.output_dir, source_label=7, target_label=1)
    run_simulation(sim_name="B_hack", num_clients=5, malicious_idx=4, defenses_on=False, small=args.small, rounds=args.rounds, output_dir=args.output_dir, boost_factor=200.0, source_label=7, target_label=1, attack_start_round=5, attack_local_epochs=1)
    run_simulation(sim_name="C_fedverify", num_clients=5, malicious_idx=4, defenses_on=True, small=args.small, rounds=args.rounds, output_dir=args.output_dir, boost_factor=200.0, source_label=7, target_label=1, attack_start_round=5, attack_local_epochs=1)


if __name__ == "__main__":
    main()
