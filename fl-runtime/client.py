def _effusion_client_factory(data, client_id, limiter, journal):
    import fedlearn as fl
    from effusion_runtime import FeatureState, FitCancelled
    from effusion_host import MeasuredStub, validate_config

    class EffusionFeatureClient(fl.Client):
        def __init__(self):
            self.state = FeatureState(data, client_id, dict(data.settings))
            self.grpc_client = None

        def get_parameters(self):
            return self.state.get_parameters()

        def set_grpc_client(self, client):
            self.grpc_client = client
            client.stub = MeasuredStub(client.stub, journal, client_id)

        def fit(self, parameters, config):
            current = validate_config(data, config)
            stopped = self.grpc_client.should_stop_training if self.grpc_client is not None else lambda: False
            with limiter.acquire(stopped) as queued:
                if self.grpc_client is not None:
                    _, fresh_round, fresh_config = self.grpc_client.get_global_model()
                    if fresh_round != current or validate_config(data, fresh_config | {'server_round':fresh_round}) != current:
                        raise FitCancelled('round changed while queued')
                _, examples, stats = self.state.fit(parameters,current,stopped)
                journal.record(dict(stats,event='fit',round=current,queue_s=queued))
                return self.get_parameters(), examples

    return EffusionFeatureClient()


if __name__ == "__main__":
    import sys
    if '--effusion-host-plan' in sys.argv:
        from effusion_host import cli_main
        raise SystemExit(cli_main(_effusion_client_factory))
    from workload_dispatch import dispatch_tree_cli
    dispatch_tree_cli("client")


import os  # noqa: E402
import sys  # noqa: E402
try:
    import sklearn  # noqa: F401 - Pre-load sklearn to fix ARM64 static TLS block memory allocation issues with libgomp
except (ImportError, OSError):
    pass

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402
import signal  # noqa: E402
import torch  # noqa: E402
import time  # noqa: E402

def _sigterm_handler(signum, frame):
    raise KeyboardInterrupt("Received SIGTERM signal for graceful shutdown")

try:
    signal.signal(signal.SIGTERM, _sigterm_handler)
except (ValueError, AttributeError):
    pass
import numpy as np  # noqa: E402
from collections import OrderedDict  # noqa: E402
from typing import Tuple  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
import psutil  # noqa: E402
import fedlearn as fl  # noqa: E402
from fedlearn.client import DeComFLClient  # noqa: E402 - Import DeComFL client from framework

from datasets import load_dataset  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from device import resolve_device  # noqa: E402


try:
    import pynvml
    print('pynvml - ',pynvml.__version__)
    PYNVML_AVAILABLE = True
    pynvml.nvmlInit()
    GPU_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:
    PYNVML_AVAILABLE = False


utilization_log = []

# --- !! MANUAL FLAG TO SWITCH BETWEEN MODELS !! ---
USE_LLM = True
USE_MLP = False  # NEW: Flag for MLP/ECG
USE_PNEUMONIA = False  # Flag for PneumoniaCNN (chest X-ray) recipe
USE_LLM_LORA = False          # federated LoRA SEQ_CLS recipe
# P1: TRAINING_ARM is the declared arm for this run ("FULL" or "FROZEN_HEAD"), resolved from the
# recipe's supported_arms. USE_DERIVED is now DERIVED FROM IT rather than from a recipe-key
# comparison — it means "this arm federates only a trainable subset", which is what all seven of
# its use sites actually ask. Before P1 it was `USE_DERIVED = (mt == "FROZEN_DEMO")`, which gave
# every recipe exactly one hard-coded arm and left results unable to say which arm produced them.
TRAINING_ARM = "FULL"
MODEL_TYPE = None             # the selected recipe key, for arm resolution
USE_DERIVED = False           # arm federates a trainable SUBSET (head-only / adapter-only)
USE_WIRE_SUBSET = False       # the WIRE carries trainable_state only (arm subset OR recipe frozen by
                              # construction); drives upload + load, never which params the arm trains
LLM_LORA_AGGREGATION = "FFA_LORA"
LLM_LORA_MODEL_NAME = "qwen2.5-0.5b"
LLM_LORA_TASK_TYPE = "SEQ_CLASSIFICATION"
# --------------------------------------------------

# --- Configuration ---
NUM_PARTITIONS = 10
BATCH_SIZE = 32
# TODO: Use torch.backends.mps.is_available() for Mac (MPS) and torch.cuda.is_available() for Nvidia (CUDA) directly in the future instead of hardcoding CPU.
# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEVICE = "cpu"
MODEL_NAME = "facebook/opt-125m"

# Dataset configurations (matching DeComFL paper)
DATASET_CONFIGS = {
    "cb": {
        "num_classes": 3,
        "learning_rate": 2e-6,
        "local_epochs": 1,  # K=1 as per paper
        "max_length": 256,
        "dataset_key": "super_glue",
        "dataset_name": "cb",
        "text_column": "premise",
        "text2_column": "hypothesis",
        "label_column": "label",
    },
    "sst2": {
        "num_classes": 2,
        "learning_rate": 5e-5,
        "local_epochs": 1,  # K=1 as per paper
        "max_length": 128,
        "dataset_key": "glue",
        "dataset_name": "sst2",
        "text_column": "sentence",
        "text2_column": None,
        "label_column": "label",
    }
}

# Training hyperparameters
LLM_WEIGHT_DECAY = 0.01
LLM_MAX_GRAD_NORM = 1.0  # Standard value for transformers
LLM_WARMUP_RATIO = 0.1  # 10% of steps for warmup
CNN_LEARNING_RATE = 1e-3

# The run's execution contract once enforce_execution_contract accepts it; None for a legacy launch.
EXECUTION_CONTRACT = None
LOCAL_DATASET = None
MLP_LEARNING_RATE = 1e-3  # Higher LR for zeroth-order optimization

# Global dataset selection (will be set via argparse)
DATASET_NAME = "sst2"

print(f"Client operating on {DEVICE}")
print(f"--- RUNNING EXPERIMENT: {'LLM (OPT-125M)' if USE_LLM else 'MLP (ECG)' if USE_MLP else 'CNN (CIFAR-10)'} ---")


# ==============================================================================
# --- Memory Logging ---
# ==============================================================================
def log_processing_usage(step_tag=""):
    process = psutil.Process()
    cpu_ram = process.memory_info().rss / 1024**2

    timestamp = time.time()

    entry = {
        "timestamp": timestamp,
        "step": step_tag,
        "cpu_ram_mb": cpu_ram,
        "gpu_alloc_mb": None,
        "gpu_reserved_mb": None,
        "gpu_util_percent": None,
    }

    if torch.cuda.is_available():
        entry["gpu_alloc_mb"] = torch.cuda.memory_allocated() / 1024**2
        entry["gpu_reserved_mb"] = torch.cuda.memory_reserved() / 1024**2

        if PYNVML_AVAILABLE:
            util = pynvml.nvmlDeviceGetUtilizationRates(GPU_HANDLE)
            entry["gpu_util_percent"] = util.gpu

    utilization_log.append(entry)

    # Optional live print
    print(f"[Usage] {step_tag} CPU RAM {cpu_ram:.2f} MB "
          f"GPU alloc {entry['gpu_alloc_mb']} MB "
          f"GPU util {entry['gpu_util_percent']}")


# ECG CSV loading + partitioning now lives in the recipe registry
# (recipes._read_ecg_csv / load_ecg_client_data); the client delegates via
# recipes.get_recipe("MLP").load_client_data() in the DeComFL/MLP path below.


# ==============================================================================
# --- Data and Training Logic ---
# ==============================================================================

def dirichlet_split(labels, num_clients, alpha=1.0, seed=42):
    """Split data using Dirichlet distribution for non-IID data."""
    np.random.seed(seed)
    num_classes = len(np.unique(labels))

    label_distribution = np.random.dirichlet([alpha] * num_clients, num_classes)
    client_indices = [[] for _ in range(num_clients)]

    for k in range(num_classes):
        idx_k = np.where(labels == k)[0]
        np.random.shuffle(idx_k)

        proportions = label_distribution[k]
        splits = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
        idx_splits = np.split(idx_k, splits)

        for i, idx in enumerate(idx_splits):
            client_indices[i].extend(idx)

    for i in range(num_clients):
        np.random.shuffle(client_indices[i])

    return client_indices


def apply_declared_arm(net):
    """Apply this run's training arm to ``net``, whichever branch built it.

    The arm says WHICH PARAMETERS TRAIN. That is orthogonal to which recipe built the model, so it
    must not live inside one branch of the build chain — which is exactly where it was, in the
    USE_DERIVED branch. USE_PNEUMONIA is tested first, so a live FROZEN_HEAD run on PNEUMONIA_CNN
    built its model, skipped the arm entirely, and fine-tuned the whole network while reporting
    itself as frozen. The saved backbone had moved by 0.65 — a full fine-tune wearing the frozen
    label, with the eval card and project row both saying FROZEN_HEAD.

    Returns the number of trainable parameters, or None when the arm is FULL (nothing to do).
    """
    if not USE_DERIVED:
        return None
    key = MODEL_TYPE or "FROZEN_DEMO"
    # Derived rather than trusted: a caller that sets only USE_DERIVED (tests do) must not end up
    # applying FULL and silently unfreezing the backbone it asked to freeze.
    arm = TRAINING_ARM if TRAINING_ARM != "FULL" else "FROZEN_HEAD"
    import recipes
    recipes.apply_arm(net, arm, recipes.trainable_prefixes(key, arm))
    from fedlearn.estimators.params import num_trainable
    return num_trainable(net)


def load_data(partition_id: int, dataset_name: str, dataset_path: str = None, num_clients: int = 10):
    """Load data with Dirichlet split."""
    if LOCAL_DATASET is not None:
        return LOCAL_DATASET, LOCAL_DATASET
    if USE_PNEUMONIA:
        import recipes
        alpha = float(os.environ.get("FEDLEARN_PNEUMONIA_ALPHA", "0.5"))
        print(f"[PNEUMONIA] Loading chest X-ray shard: partition {partition_id}/{num_clients} (alpha={alpha})")
        return recipes.get_recipe(MODEL_TYPE or "PNEUMONIA_CNN").load_client_data(
            partition_id=partition_id, num_clients=num_clients,
            alpha=alpha, seed=42, batch_size=BATCH_SIZE,
        )
    if USE_LLM_LORA:
        import recipes
        train, _ = recipes.get_recipe("LLM_LORA").load_client_data(
            partition_id=partition_id, num_clients=num_clients, batch_size=BATCH_SIZE,
            model_name=LLM_LORA_MODEL_NAME, task_type=LLM_LORA_TASK_TYPE)
        return train, train   # reuse the shard as the (unused) eval loader, matching the CNN return shape
    if MODEL_TYPE == "TINYNET_GOLDEN":
        # The golden 4-dim task the phone trains on. It used to be wired only into the DeComFL
        # branch of __main__, so a FedAvg client fell through to the default text dataset ("cb")
        # and died on its first forward pass. Keyed on the recipe for the same reason as below.
        loader = build_tinynet_golden_decomfl_loader(partition_id=partition_id)
        return loader, loader
    if MODEL_TYPE == "FROZEN_DEMO":
        # DA-14 Ph3.3c: self-contained synthetic vector shard for the FROZEN_DEMO recipe.
        #
        # Keyed on the RECIPE, not on USE_DERIVED. Those were the same thing before P1-1b, when
        # USE_DERIVED meant "this is FROZEN_DEMO". P1-1b redefined it as "this arm federates a
        # trainable subset", which is true of FROZEN_HEAD on ANY recipe — so branching on it here
        # handed this synthetic 256-dim vector shard to whatever model the selected recipe had
        # built, and a frozen CNN run died on `conv2d ... got input of size: [32, 256]`.
        #
        # The dataset is a property of the recipe; the arm only decides which parameters are
        # trainable and federated. Freezing a backbone does not change what you train on.
        #
        # `recipes` is imported here and not relied on from an earlier branch: client.py has no
        # module-scope recipes import, and the earlier branches' `import recipes` only binds the
        # name if those branches actually run.
        import recipes
        return recipes.get_recipe("FROZEN_DEMO").load_client_data(
            partition_id=partition_id, num_clients=num_clients, batch_size=BATCH_SIZE)
    if USE_MLP:
        # The ECG shard, as the DeComFL branch of main() builds it. The first-order path had no branch here, because
        # the MLP was always forced onto DeComFL, so it fell through to the default text dataset.
        import recipes
        return recipes.get_recipe("MLP").load_client_data(
            partition_id=partition_id, num_clients=num_clients, dataset_path=dataset_path)
    if USE_LLM:
        from pathlib import Path
        import pickle
        from torch.utils.data import Subset

        config = DATASET_CONFIGS[dataset_name]
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        # Load dataset
        if dataset_name == "cb":
            raw_dataset = load_dataset(config["dataset_key"], config["dataset_name"], split="train")
        else:
            raw_dataset = load_dataset(config["dataset_key"], config["dataset_name"], split="train")

        print(f"Dataset {dataset_name} loaded: {len(raw_dataset)} samples")

        # Tokenize
        def tokenize_function(examples):
            if config["text2_column"]:
                tokenized = tokenizer(
                    examples[config["text_column"]],
                    examples[config["text2_column"]],
                    padding="max_length",
                    truncation=True,
                    max_length=config["max_length"]
                )
            else:
                tokenized = tokenizer(
                    examples[config["text_column"]],
                    padding="max_length",
                    truncation=True,
                    max_length=config["max_length"]
                )
            tokenized['labels'] = examples[config["label_column"]]
            return tokenized

        tokenized_dataset = raw_dataset.map(
            tokenize_function,
            batched=True,
            num_proc=1,
            remove_columns=raw_dataset.column_names
        ).with_format("torch")

        # Get or create Dirichlet split
        labels = np.array(raw_dataset[config["label_column"]])

        cache_dir = Path("./data_splits")
        cache_dir.mkdir(exist_ok=True)

        alpha = 1.0
        split_file = cache_dir / f"{dataset_name}_clients{num_clients}_alpha{alpha}.pkl"

        if split_file.exists():
            print(f"Loading existing split from {split_file}")
            with open(split_file, 'rb') as f:
                client_indices_list = pickle.load(f)
        else:
            print(f"Creating new Dirichlet split (alpha={alpha})")
            client_indices_list = dirichlet_split(labels, num_clients, alpha, seed=42)
            with open(split_file, 'wb') as f:
                pickle.dump(client_indices_list, f)

            # Print distribution
            for i, indices in enumerate(client_indices_list):
                client_labels = labels[indices]
                dist = np.bincount(client_labels, minlength=3)
                print(f"  Client {i}: {len(indices)} samples - Class dist: {dist}")

        # Get this client's data
        client_indices = client_indices_list[partition_id]
        client_dataset = Subset(tokenized_dataset, client_indices)

        # Print client's label distribution
        client_labels = labels[client_indices]
        dist = np.bincount(client_labels, minlength=3)
        print(f"Client {partition_id} label distribution:")
        print(f"  Class 0: {dist[0]} ({dist[0]/len(client_indices)*100:.1f}%)")
        print(f"  Class 1: {dist[1]} ({dist[1]/len(client_indices)*100:.1f}%)")
        print(f"  Class 2: {dist[2]} ({dist[2]/len(client_indices)*100:.1f}%)")

        train_loader = DataLoader(
            client_dataset,
            batch_size=config.get("batch_size_train", 8),
            shuffle=True,
            num_workers=0
        )

        test_loader = DataLoader(
            client_dataset,
            batch_size=config.get("batch_size_test", 8),
            shuffle=False,
            num_workers=0
        )

        return train_loader, test_loader
    elif MODEL_TYPE == "CIFAR_RESNET18":
        # Same CIFAR-10 shard as the CNN recipe; only the transform differs (ImageNet statistics at
        # a resolution the pretrained backbone can actually use). Keeping the shard identical is
        # what makes a CNN run and a CIFAR_RESNET18 run comparable on data.
        import recipes
        return recipes.get_recipe("CIFAR_RESNET18").load_client_data(
            partition_id, num_clients, batch_size=BATCH_SIZE)
    else:
        # CNN: CIFAR-10 — DA-14 Phase 1: partitioning via the recipe registry (single authority).
        # Byte-identical to the former inline flwr shard; num_clients is passed through but the
        # partitioner stays a fixed 10 shards inside the recipe (see load_cnn_client_data).
        import recipes
        return recipes.get_recipe("CNN").load_client_data(partition_id, num_clients, batch_size=BATCH_SIZE)


def train(net, trainloader, epochs: int, dataset_name: str, progress_callback=None,
          proximal_mu: float = 0.0, global_params=None, learning_rate_override=None, dropout_masks=None):
    """
    Train the model with dataset-specific hyperparameters.

    Args:
        net: Neural network model
        trainloader: Training data loader
        epochs: Number of epochs (K=1 for LLM as per paper)
        dataset_name: "cb" or "sst2" for LLM, "ecg" for MLP
        progress_callback: Optional callback function(current_step, total_steps)
    """
    from local_snapshot import SeededSnapshotLoader
    # Get dataset-specific configuration
    if USE_LLM:
        config = DATASET_CONFIGS[dataset_name]
        learning_rate = config["learning_rate"]
    elif USE_MLP:
        from config import get_dataset_config
        config = get_dataset_config("ecg")
        learning_rate = config.learning_rate
    else:
        learning_rate = CNN_LEARNING_RATE

    if learning_rate_override is not None:
        learning_rate = learning_rate_override

    print(f"\n{'='*60}")
    print("TRAINING DEBUG INFO")
    print(f"{'='*60}")
    print(f"  Dataset: {dataset_name}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Epochs: {epochs}")
    print(f"  Num batches: {len(trainloader)}")
    print(f"  Batch size: {trainloader.batch_size}")
    print(f"  Total samples: {len(trainloader.dataset)}")
    print(f"  Device: {DEVICE}")
    print(f"  Model type: {'LLM' if USE_LLM else 'MLP' if USE_MLP else 'CNN'}")
    print(f"{'='*60}\n")

    # Setup optimizer based on model type
    if MODEL_TYPE == "TINYNET_GOLDEN":
        optimizer = torch.optim.SGD(
            (p for p in net.parameters() if p.requires_grad), lr=learning_rate,
        )
        print("  Optimizer: SGD (trainable TinyNet parameters only)")
    elif USE_LLM:
        # Use regular Adam on CPU for better numerical stability
        if DEVICE == "cpu":
            optimizer = torch.optim.AdamW(
                net.parameters(),
                lr=learning_rate
                #    * 10,  # Increase LR for CPU
                # betas=(0.9, 0.999),
                # eps=1e-8
            )
            print(f"  [DEBUG] Actual optimizer LR: {optimizer.param_groups[0]['lr']:.2e}")
            print(f"  Using AdamW (CPU mode) with LR={learning_rate:.2e}")
        else:
            optimizer = torch.optim.AdamW(
                net.parameters(),
                lr=learning_rate,
                weight_decay=LLM_WEIGHT_DECAY,
                betas=(0.9, 0.999),
                eps=1e-8
            )
    else:
        optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
        print("  Optimizer: Adam")
    # The loss follows the ARM's objective, not a hardcoded default: OVA_LP trains the same
    # parameters as FROZEN_HEAD and differs only here, in C independent binary classifiers instead
    # of one softmax. Defaults to cross-entropy when no recipe is set (tests, legacy callers), so
    # every pre-existing path is byte-identical.
    import recipes as _rc
    _objective = "cross_entropy"
    if MODEL_TYPE:
        try:
            _objective = _rc.arm_objective(MODEL_TYPE, TRAINING_ARM)
        except (ValueError, KeyError):
            pass
    criterion = _rc.build_criterion(_objective)
    if _objective != "cross_entropy":
        print(f"  Objective: {_objective} (arm {TRAINING_ARM})")
    net.train()
    if USE_DERIVED:
        # net.train() just re-enabled EVERY module, including the frozen backbone's BatchNorm --
        # whose running statistics are buffers, so requires_grad=False does not stop them adapting
        # to this client's shard. Left alone it carried a RANDOM backbone from 25% to 72% on
        # CIFAR-10 and erased the entire measured benefit of pretrained weights, while silently
        # giving every client a different effective backbone. Re-pin after train(), not before.
        import recipes as _r
        _r.freeze_untrained_modules(net, _r.trainable_prefixes(MODEL_TYPE, TRAINING_ARM)
                                    if MODEL_TYPE else None)

    total_steps = len(trainloader) * epochs
    current_step = 0

    # Setup learning rate scheduler for LLM
    # if USE_LLM:
    #     num_warmup_steps = int(total_steps * LLM_WARMUP_RATIO)
    #     scheduler = get_linear_schedule_with_warmup(
    #         optimizer,
    #         num_warmup_steps=num_warmup_steps,
    #         num_training_steps=total_steps
    #     )
    #     print(f"   [Training] Using warmup for {num_warmup_steps} steps")

    print(f"   [Training] Starting {total_steps} steps for {epochs} epoch(s)...")
    print(f"   [Training] Learning rate: {learning_rate}")
    if USE_LLM or USE_MLP:
        print(f"   [Training] Dataset: {dataset_name}")

    total_data_loading_s = 0.0
    total_forward_backward_s = 0.0
    total_optimizer_step_s = 0.0
    last_batch_time = time.perf_counter()

    for epoch in range(epochs):
        epoch_loss = 0.0
        epoch_steps = 0

        for i, batch in enumerate(trainloader):
            batch_received_time = time.perf_counter()
            total_data_loading_s += (batch_received_time - last_batch_time)
            if i == 0:
                print("\n   [DEBUG] First batch info:")
                if USE_LLM:
                    print(f"     Batch keys: {list(batch.keys())}")
                    print(f"     Input IDs shape: {batch['input_ids'].shape}")
                    print(f"     Labels shape: {batch['labels'].shape}")
                    print(f"     Sample labels: {batch['labels'][:5]}")
                else:
                    print(f"     Batch type: {type(batch)}")
            t_fb_start = time.perf_counter()
            optimizer.zero_grad()

            if USE_LLM or USE_LLM_LORA:
                # Move batch to device
                batch = {k: v.to(DEVICE) for k, v in batch.items()}

                if i == 0:
                    print(f"     Keys passed to model: {list(batch.keys())}")
                    print(f"     Input IDs device: {batch['input_ids'].device}")
                    print(f"     Labels device: {batch['labels'].device}")
                # Forward pass with labels
                outputs = net(**batch)
                loss = outputs.loss

                if i == 0:
                    print(f"     Loss: {loss.item():.4f}")
                    print(f"     Logits shape: {outputs.logits.shape}")
                    print(f"     Logits sample: {outputs.logits[0]}")
                    print(f"     Predictions: {torch.argmax(outputs.logits, dim=-1)[:5]}")
                    print(f"     True labels: {batch['labels'][:5]}")

                    print("\n     [DETAILED DEBUG]")
                    print(f"     Optimizer type: {type(optimizer).__name__}")
                    print(f"     Optimizer LR: {optimizer.param_groups[0]['lr']:.2e}")
                    print(f"     Model device: {next(net.parameters()).device}")
                    print(f"     Input device: {batch['input_ids'].device}")
                    print(f"     Model training mode: {net.training}")
            elif USE_MLP or isinstance(trainloader, SeededSnapshotLoader):
                # Local snapshots carry prepared vector/image tensors as (inputs, labels).
                features, labels = batch
                features = features.to(DEVICE)
                labels = labels.to(DEVICE)
                outputs = net(features)
                loss = criterion(outputs, labels)
            elif MODEL_TYPE in ("FROZEN_DEMO", "TINYNET_GOLDEN"):
                # FROZEN_DEMO's synthetic shard and TINYNET_GOLDEN's golden fixture are both
                # (features, labels) VECTOR tuples.
                #
                # Keyed on the recipe, not USE_DERIVED, for the same reason load_data is: the batch
                # SHAPE is a property of the dataset, and the dataset follows the recipe. Branching
                # on the arm sent a CIFAR batch (a dict of {"img","label"}) down this tuple path,
                # where `features, labels = batch` unpacked the dict KEYS and produced
                # `'str' object has no attribute 'to'`. The frozen backbone still gets no grad —
                # that is the arm's job, applied at model build, not here.
                features, labels = batch
                features = features.to(DEVICE)
                labels = labels.to(DEVICE)
                outputs = net(features)
                loss = criterion(outputs, labels)
            elif USE_PNEUMONIA:
                # PneumoniaCNN: batch is (image, label) tuple
                images, labels = batch[0].to(DEVICE), batch[1].to(DEVICE)
                outputs = net(images)
                loss = criterion(outputs, labels)
            else:
                # CNN
                images, labels = batch["img"].to(DEVICE), batch["label"].to(DEVICE)
                outputs = net(images)
                loss = criterion(outputs, labels)

            # Contracted batches must execute on every runtime or fail the update.
            if torch.isnan(loss) or torch.isinf(loss):
                if EXECUTION_CONTRACT is not None:
                    raise RuntimeError("Contracted training produced a non-finite loss")
                print("   [Training] WARNING: Invalid loss detected (NaN/Inf), skipping batch")
                continue

            if EXECUTION_CONTRACT is None and loss.item() > 100.0:
                print(f"   [Training] WARNING: Extremely high loss ({loss.item():.2f}), skipping batch")
                continue

            loss.backward()

            # FR-32 FedProx: add the proximal-term gradient mu*(w - w_global) AFTER backward and
            # BEFORE optimizer.step(). No-op for FedAvg/FedOpt/Robust (mu=0). global_params is the
            # round-start snapshot passed by ZOSLClient.fit.
            _apply_proximal_gradient(net, global_params, proximal_mu)
            t_fb_end = time.perf_counter()
            total_forward_backward_s += (t_fb_end - t_fb_start)

            if current_step % 10 == 0:
                log_processing_usage(f"batch {current_step}")

            if i == 0 and USE_LLM and not USE_LLM_LORA:
                total_norm = 0
                for p in net.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** 0.5
                print(f"     Gradient norm: {total_norm:.4f}")

                print(f"     Gradient clipping: {'YES (max_norm=1.0)' if False else 'NO'}")  # We removed clipping
                print("\n     [WEIGHT UPDATE CHECK]")
                # Get a reference weight before optimizer.step()
                ref_weight_before = net.model.decoder.final_layer_norm.weight.clone()

            t_opt_start = time.perf_counter()
            optimizer.step()
            # A contract's seeded dropout masks are per local step (contracted_dropout.SeededDropoutMasks).
            if dropout_masks is not None:
                dropout_masks.advance()
            t_opt_end = time.perf_counter()
            total_optimizer_step_s += (t_opt_end - t_opt_start)
            last_batch_time = time.perf_counter()

            if i == 0 and USE_LLM and not USE_LLM_LORA:
                ref_weight_after = net.model.decoder.final_layer_norm.weight
                weight_change = (ref_weight_after - ref_weight_before).abs().mean().item()
                print(f"     Weight change after step: {weight_change:.6e}")
                print(f"     LR × grad_norm = {optimizer.param_groups[0]['lr'] * total_norm:.6e} (expected change magnitude)")
                # === END ADD ===

            # Step scheduler for LLM
            # if USE_LLM:
            #     scheduler.step()

            current_step += 1
            epoch_loss += loss.item()
            epoch_steps += 1

            # Update progress for heartbeat
            if progress_callback:
                progress_callback(current_step, total_steps)

            # Log progress every 10 steps
            if (current_step % 10) == 0:
                avg_loss = epoch_loss / epoch_steps
                # current_lr = scheduler.get_last_lr()[0] if USE_LLM else optimizer.param_groups[0]['lr']
                current_lr = optimizer.param_groups[0]['lr']
                print(f"   [Training] Epoch {epoch+1}/{epochs}, "
                       f"Step {current_step}/{total_steps}: "
                       f"Loss = {loss.item():.4f}, "
                       f"Avg Loss = {avg_loss:.4f}, "
                       f"LR = {current_lr:.2e}")

        # Epoch summary
        avg_epoch_loss = epoch_loss / epoch_steps if epoch_steps > 0 else 0.0
        print(f"   [Training] Epoch {epoch+1} complete. Average loss: {avg_epoch_loss:.4f}")
        print(f"   [Training] Epoch {epoch+1} complete. Average loss: {avg_epoch_loss:.4f}")
        print(f"   [Training] Total batches processed: {epoch_steps}")

    net._train_timings = {
        "time_data_loading_s": round(total_data_loading_s, 6),
        "time_forward_backward_s": round(total_forward_backward_s, 6),
        "time_optimizer_step_s": round(total_optimizer_step_s, 6),
    }

# ==============================================================================
# --- FR-20: server-config guards for the first-order (FedAvg-family) client ---
# ==============================================================================
def _coerce_local_epochs(config: dict, default) -> int:
    """Return ``local_epochs`` as an int.

    FR-20: the gRPC config is ``map<string,string>``, so ``config["local_epochs"]`` arrives as a
    string (e.g. ``'1'``). ``train()`` does ``range(epochs)`` and ``len(loader) * epochs``, which
    raise ``TypeError`` on a string — crashing round 1 of any strategy that ships client config
    (FedProx/FedOpt). Coerce here; a non-numeric value fails loud rather than mid-training.
    """
    raw = config.get("local_epochs", default)
    try:
        return int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"invalid local_epochs in server config: {raw!r} (expected an integer)")


def _contracted_dropout(net, server_round):
    """The round's seeded dropout masks when the run's contract states dropout layers; a no-op context otherwise."""
    import contextlib
    if EXECUTION_CONTRACT is None or not EXECUTION_CONTRACT.model_training.dropout:
        return contextlib.nullcontext()
    from contracted_dropout import SeededDropoutMasks
    layers = [(d.module, d.rate) for d in EXECUTION_CONTRACT.model_training.dropout]
    seed = EXECUTION_CONTRACT.seed if EXECUTION_CONTRACT.HasField("seed") else 0
    return SeededDropoutMasks(net, layers, seed=seed, round_=int(server_round))


def _refuse_round_outside_contract(config: dict) -> None:
    """Under an execution contract, the server's per-round training settings are a cross-check, not an override.

    Without a contract they replace this client's own (FedOpt ships its client rate this way). With one, the
    contract states the training; a server asking for a different rate, epoch count or proximal coefficient refuses
    the round before training, rather than silently training something the run never published. An absent
    proximal coefficient is zero on both sides: only a FedProx contract states one.
    """
    if EXECUTION_CONTRACT is None:
        return
    from fedlearn.communication.generated import execution_contract_pb2 as pb
    has_rate = 'learning_rate' in config
    has_epochs = 'local_epochs' in config
    if EXECUTION_CONTRACT.strategy in (pb.STRATEGY_FEDOPT, pb.STRATEGY_FEDPROX) and not (has_rate and has_epochs):
        raise ValueError('first-order strategy requires server learning_rate and local_epochs')
    if has_rate != has_epochs:
        raise ValueError('incomplete first-order server settings')
    local = EXECUTION_CONTRACT.model_training.local_training
    rate = _coerce_learning_rate(config)
    optimizer = local.WhichOneof('optimizer')
    if optimizer not in ('sgd', 'adam', 'adamw', 'rmsprop'):
        raise ValueError('first-order round requires a first-order optimizer in the execution contract')
    stated_rate = getattr(local, optimizer).learning_rate
    if rate is not None and rate != stated_rate:
        raise ValueError(f"the server asked for learning_rate {rate!r}; the execution contract states "
                         f"{stated_rate!r}")
    if "local_epochs" in config and _coerce_local_epochs(config, None) != local.local_epochs:
        raise ValueError(f"the server asked for local_epochs {config['local_epochs']!r}; the execution contract "
                         f"states {local.local_epochs}")
    stated_mu = EXECUTION_CONTRACT.model_training.fedprox_mu
    if _coerce_proximal_mu(config) != stated_mu:
        raise ValueError(f"the server asked for proximal_mu {config.get('proximal_mu', 0.0)!r}; the execution "
                         f"contract states {stated_mu!r}")


def _refuse_batch_outside_contract(batch_size: int) -> None:
    """Under an execution contract, a laptop's configurable batch size (FEDLEARN_PNEUMONIA_BATCH) must be the
    contract's: the contract check compares the contract with the plan, not with that variable, so a laptop configured
    otherwise would accept a contract and train differently."""
    if EXECUTION_CONTRACT is None:
        return
    stated = EXECUTION_CONTRACT.model_training.local_training.batch_size
    if batch_size != stated:
        raise SystemExit(f"Refusing to train under this execution contract: it states batch size {stated}, and this "
                         f"client is configured for {batch_size}")


def _refuse_decomfl_round_outside_contract(config: dict) -> None:
    """Under an execution contract, DeComFL's per-round server config is a cross-check, never an override.

    The contract's zeroth-order training states the rate, the smoothing, K local steps x P perturbations (the shape
    of the round's seed matrix) and the estimator. A round asking for anything else is refused before training, so a
    client never computes scalars for directions or a function the run did not publish. A value the server omits is
    refused too: the client would otherwise fall back to a default of its own.
    """
    if EXECUTION_CONTRACT is None:
        return
    zo = EXECUTION_CONTRACT.model_training.local_training.zeroth_order_sgd
    from fedlearn.communication.generated import execution_contract_pb2 as pb
    estimators = {pb.ESTIMATOR_FORWARD: "forward", pb.ESTIMATOR_CENTRAL: "central"}
    seeds = config.get("seeds") or []
    stated = {
        "learning_rate": zo.learning_rate,
        "smoothing_param": zo.smoothing,
    }
    for key, expected in stated.items():
        if key not in config or float(config[key]) != expected:
            raise ValueError(f"the server asked for {key} {config.get(key)!r}; the execution contract states {expected!r}")
    if len(seeds) != zo.num_local_steps or any(len(step) != zo.num_perturbations for step in seeds):
        raise ValueError(f"the server's seeds are {len(seeds)} x {[len(step) for step in seeds]}; the execution "
                         f"contract states {zo.num_local_steps} x {zo.num_perturbations}")
    if config.get("grad_estimate_method", "forward") != estimators.get(zo.estimator):
        raise ValueError(f"the server asked for the {config.get('grad_estimate_method')!r} estimator; the execution "
                         f"contract states {estimators.get(zo.estimator)!r}")


def build_decomfl_client(net, trainloader, smoothing_param):
    """The laptop's DeComFL client, held round by round to the run's execution contract when there is one."""
    decomfl_client = DeComFLClient(model=net, train_loader=trainloader, smoothing_param=smoothing_param,
                                   device=DEVICE)
    if EXECUTION_CONTRACT is not None:
        decomfl_client.round_check = _refuse_decomfl_round_outside_contract
    return decomfl_client


def _coerce_learning_rate(config: dict):
    """Return a positive finite server learning rate, or None when it was not supplied."""
    if "learning_rate" not in config:
        return None
    import math
    raw = config["learning_rate"]
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"invalid learning_rate in server config: {raw!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"invalid learning_rate in server config: {raw!r}")
    return value


def _coerce_proximal_mu(config: dict) -> float:
    """Return ``proximal_mu`` as a float — the gRPC config is ``map<string,string>``, so it arrives as
    a string (e.g. ``'0.01'``). 0.0 when absent. FedAvg/FedOpt/Robust ship no positive mu; FedProx
    ships ``str(mu)`` (FedProx.get_client_config)."""
    raw = config.get("proximal_mu", 0.0)
    try:
        return float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"invalid proximal_mu in server config: {raw!r} (expected a number)")


def _apply_proximal_gradient(net, global_params, mu: float) -> None:
    """FR-32 — FedProx (Li et al. 2020, "Federated Optimization in Heterogeneous Networks").

    Add the proximal term's gradient ``mu * (w - w_global)`` to each trainable parameter's ``.grad``,
    AFTER ``loss.backward()`` and BEFORE ``optimizer.step()``. This is the ENTIRE client-side
    difference between FedProx and FedAvg (``d/dw (mu/2)||w - w_global||^2 = mu*(w - w_global)``).

    ``global_params`` is the round-start snapshot of the (global) weights, aligned with
    ``net.parameters()`` order; ``w0`` is that snapshot, ``p`` the live (locally-advanced) weight.
    Frozen params (grad is None) are skipped, so the derived frozen-backbone / LoRA models only
    regularise the trainable head. ``mu <= 0`` is a no-op (FedAvg/FedOpt/Robust). This mirrors the
    framework's proven ``LocalTrainer.fit`` reference exactly — the two must stay in agreement."""
    if mu <= 0.0 or global_params is None:
        return
    for p, w0 in zip(net.parameters(), global_params):
        if p.grad is not None:
            p.grad.add_(p.detach() - w0, alpha=mu)


# ==============================================================================
# --- Custom Client Class for FedLearn with Heartbeat Support ---
# ==============================================================================
def load_federated_state(net, parameters):
    """Load a global model received over the wire.

    Full-state wire: a strict load, exactly as before -- a missing key there is a malformed payload.
    Subset wire (``USE_WIRE_SUBSET``): the frozen keys are legitimately absent, so load non-strictly,
    but only after checking that every TRAINABLE key arrived and nothing unexpected did. A bare
    ``strict=False`` would silently keep a stale trainable tensor if the payload were truncated.
    """
    if not USE_WIRE_SUBSET:
        net.load_state_dict(parameters)
        return
    from fedlearn.estimators.params import trainable_state
    expected = set(trainable_state(net).keys())
    got = set(parameters.keys())
    missing, unexpected = sorted(expected - got), sorted(got - expected)
    if missing or unexpected:
        raise RuntimeError(
            f"Subset-wire global model does not match this model's trainable set: "
            f"missing {missing}, unexpected {unexpected}")
    net.load_state_dict(parameters, strict=False)


class ZOSLClient(fl.Client):
    def __init__(self, partition_id: int, dataset_name: str = "sst2", dataset_path: str = None, num_clients: int = 10):
        self.partition_id = partition_id
        self.dataset_name = dataset_name
        self.grpc_client = None  # Will be set by start_client
        self.latest_timings = {}

        if USE_MLP:
            # DA-14 Phase 2: build via the recipe registry (single authority). Byte-identical to the
            # former inline ECGModel(input_dim, hidden_dim, num_classes) sourced from the ecg config.
            import recipes
            self.net = recipes.get_recipe("MLP").build_model(DEVICE)
            print("Loaded ECG MLP model via registry")
        elif USE_LLM:
            # DA-14 Phase 1 / FR-29: build via the recipe registry so the client head width matches
            # the wire (len(classes)=3). The old dataset-derived num_labels built a 2-class head for
            # sst2 that could never strict-load the 3-class global model the server initialises.
            import recipes
            self.net = recipes.get_recipe("TRANSFORMER").build_model(DEVICE)
            print(f"Loaded {MODEL_NAME} for {dataset_name} (3 classes) via registry")
        elif USE_PNEUMONIA:
            import recipes
            recipe = recipes.get_recipe(MODEL_TYPE or "PNEUMONIA_CNN")
            self.net = recipe.build_model(DEVICE)
            print(f"Loaded {recipe.key} (1x224x224 grayscale -> {recipe.classes})")
        elif USE_LLM_LORA:
            import recipes
            recipe = recipes.get_recipe("LLM_LORA")
            self.net = recipe.build_model(DEVICE, model_name=LLM_LORA_MODEL_NAME,
                                          aggregation=LLM_LORA_AGGREGATION, task_type=LLM_LORA_TASK_TYPE)
            self._lora_recipe = recipe
            self._adapter_keys = recipe.adapter_keys(self.net, LLM_LORA_AGGREGATION)
            print(f"Loaded LLM_LORA adapter (agg={LLM_LORA_AGGREGATION}, {len(self._adapter_keys)} keys)")
        elif USE_DERIVED:
            # P1: build the SELECTED recipe and apply the selected arm, rather than hard-coding
            # FROZEN_DEMO. This is what generalises the frozen path from one demo recipe to every
            # recipe that declares FROZEN_HEAD support.
            import recipes
            key = MODEL_TYPE or "FROZEN_DEMO"
            self.net = recipes.get_recipe(key).build_model(DEVICE)
            print(f"Loaded {key} via registry")
        else:
            # DA-14 Phase 2: build via the recipe registry (single authority; same models.CnnNet).
            # The key is MODEL_TYPE when it names a registry recipe, so a pretrained-backbone recipe
            # (CIFAR_RESNET18) builds its own model rather than silently getting CnnNet — which
            # would load ImageNet-shaped weights into the wrong architecture.
            import recipes
            key = MODEL_TYPE if recipes.is_recipe(MODEL_TYPE) else "CNN"
            self.net = recipes.get_recipe(key).build_model(DEVICE)
            print(f"Loaded {key} via registry")

        # CROSS-CUTTING: apply the arm AFTER the build chain, so it holds whichever branch built
        # the model. It used to live inside the USE_DERIVED branch, and USE_PNEUMONIA is tested
        # first -- so a FROZEN_HEAD pneumonia run trained its whole backbone while reporting itself
        # as frozen. Correctness must not depend on the order of a build chain.
        _n_trainable = apply_declared_arm(self.net)
        if _n_trainable is not None:
            print(f"Arm {TRAINING_ARM}: {_n_trainable} trainable params (subset federation)")

        log_processing_usage("after model init")

        self.trainloader, self.valloader = load_data(
            partition_id=self.partition_id,
            dataset_name=dataset_name,
            dataset_path=dataset_path,
            num_clients=num_clients
        )
        print(f"Data loaded successfully for client {partition_id}.")

    def set_grpc_client(self, grpc_client):
        """Set the gRPC client for heartbeat updates."""
        self.grpc_client = grpc_client
        print("[Client] gRPC client configured for heartbeat updates.")

    def get_parameters(self) -> OrderedDict[str, torch.Tensor]:
        if USE_LLM_LORA:
            from peft import get_peft_model_state_dict
            full = get_peft_model_state_dict(self.net, save_embedding_layers=False)
            return OrderedDict((k, v) for k, v in full.items() if k in self._adapter_keys)
        if USE_DERIVED or USE_WIRE_SUBSET:
            # DA-14 Ph3.3b: federate ONLY the trainable subset (the head); the frozen backbone
            # never rides the wire. Mirrors the LLM_LORA adapter-only upload above.
            from fedlearn.estimators.params import trainable_state
            return trainable_state(self.net)
        # FULL arm: the whole state_dict MINUS anything the wire cannot carry. BatchNorm's int64
        # num_batches_tracked is a batch COUNTER; averaging it across clients is meaningless, and
        # including it failed the run outright on the float32-only safetensors wire. running_mean
        # and running_var are float32 and are still federated -- this is a wire fix, not FedBN.
        # The server applies the SAME filter, so both sides agree by construction.
        from fedlearn.estimators.params import federable_state, non_federable_names
        full = self.net.state_dict()
        withheld = non_federable_names(full)
        if withheld and not getattr(self, "_logged_withheld", False):
            print(f"[Client] Withholding {len(withheld)} non-float32 tensor(s) from the federated "
                  f"set (kept local): {withheld[:4]}{' ...' if len(withheld) > 4 else ''}")
            self._logged_withheld = True
        return federable_state(full)

    def fit(
            self,
            parameters: OrderedDict[str, torch.Tensor],
            config: dict
    ) -> Tuple[OrderedDict[str, torch.Tensor], int]:
        # Load parameters

        server_round = config.get("server_round", 0)
        from local_snapshot import SeededSnapshotLoader
        if isinstance(self.trainloader, SeededSnapshotLoader):
            if EXECUTION_CONTRACT is None or not 1 <= server_round <= EXECUTION_CONTRACT.num_rounds:
                raise ValueError("local snapshot round is outside the execution contract")
            self.trainloader.set_round(server_round)

        # FR-32: FedProx's proximal_mu is now HONORED (the proximal term is applied in train() from the
        # round-start snapshot below), so there is no longer a config this first-order client refuses.
        proximal_mu = _coerce_proximal_mu(config)
        # Every first-order client uses the rate its strategy sends; absent means
        # the recipe default. The execution contract cross-check runs before training.
        learning_rate_override = _coerce_learning_rate(config)
        _refuse_round_outside_contract(config)

        if server_round == 1:
            print(f"\n{'='*60}")
            print("CLIENT RECEIVED PARAMETERS - ROUND 1")
            print(f"{'='*60}")
            print(f"Total parameters: {len(parameters)}")

            if USE_LLM:
                if 'score.weight' in parameters:
                    print(f"✅ score.weight: {parameters['score.weight'].shape}")
                    if parameters['score.weight'].shape[0] != 3:
                        print(f"❌ WRONG! Expected [3, 768], got {parameters['score.weight'].shape}")
                    else:
                        print("✅ Correct shape [3, 768]")
                else:
                    print("❌ score.weight MISSING!")

                # Bias might not exist
                if 'score.bias' in parameters:
                    print(f"✅ score.bias: {parameters['score.bias'].shape}")
                else:
                    print("ℹ️  score.bias not present (expected for OPT)")

            print(f"{'='*60}\n")

        parameters = OrderedDict({k: v.to(DEVICE) for k, v in parameters.items()})

        initial_params = {k: v.clone() for k, v in parameters.items()}
        print("\n[FIT DEBUG] Initial parameter stats:")
        for name, param in list(parameters.items())[:3]:  # First 3 layers
            print(f"  {name}: mean={param.mean().item():.6f}, std={param.std().item():.6f}")


        if USE_LLM_LORA:
            from peft import set_peft_model_state_dict
            # peft's set_peft_model_state_dict mutates its input dict in-place (deletes/remaps
            # modules_to_save keys) — copy so the caller's parameters dict is not corrupted.
            set_peft_model_state_dict(self.net, OrderedDict(parameters))
        elif USE_DERIVED:
            # DA-14 Ph3.3b: load the aggregated head non-strict — the frozen backbone stays local
            # (the wire carried only the head). Mirrors the LLM_LORA non-full-state load above.
            self.net.load_state_dict(parameters, strict=False)
        else:
            load_federated_state(self.net, parameters)

        # RIGHT AFTER: self.net.load_state_dict(parameters)

        # Verify parameters were actually loaded
        if USE_LLM:
            loaded_embed = self.net.model.decoder.embed_tokens.weight
            loaded_score = self.net.score.weight

            print("\n[VERIFY LOAD] After load_state_dict:")
            print(f"  embed_tokens mean: {loaded_embed.mean().item():.6f}")
            print(f"  embed_tokens std: {loaded_embed.std().item():.6f}")
            print(f"  score.weight mean: {loaded_score.mean().item():.6f}")
            print(f"  score.weight std: {loaded_score.std().item():.6f}")

            # Compare with what was sent
            if 'model.decoder.embed_tokens.weight' in parameters:
                sent_embed = parameters['model.decoder.embed_tokens.weight']
                print("\n[VERIFY LOAD] What was sent by server:")
                print(f"  embed_tokens mean: {sent_embed.mean().item():.6f}")
                print(f"  embed_tokens std: {sent_embed.std().item():.6f}")

                if torch.allclose(loaded_embed, sent_embed):
                    print("  ✅ MATCH: Parameters loaded correctly")
                else:
                    print("  ❌ MISMATCH: Parameters NOT loaded correctly!")

        # Get local epochs from config or use dataset default
        if USE_LLM:
            local_epochs = _coerce_local_epochs(config, DATASET_CONFIGS[self.dataset_name]["local_epochs"])
            print(f'Dataset: {self.dataset_name}')
            print(f'Local epochs: {local_epochs}')
            print(f'Batch size: {self.trainloader.batch_size}')
            print(f'Num batches: {len(self.trainloader)}')
        elif USE_MLP:
            from config import get_dataset_config
            ecg_config = get_dataset_config("ecg")
            local_epochs = _coerce_local_epochs(config, ecg_config.local_epochs)
        else:
            local_epochs = _coerce_local_epochs(config, 1)

        # Define progress callback to update heartbeat status
        def progress_callback(current_step, total_steps):
            if self.grpc_client:
                self.grpc_client.update_status("training", current_step, total_steps)

        import gc
        gc.collect()

        # FR-32 FedProx: snapshot the round's global weights AFTER loading them (above) and BEFORE
        # local training, so the proximal term regularises toward w_global, not the live weights.
        # Only when mu>0 (FedProx) — FedAvg/FedOpt/Robust skip the snapshot entirely.
        global_params = (
            [p.detach().clone() for p in self.net.parameters()] if proximal_mu > 0.0 else None
        )

        # Train with progress updates. Under a contract that states dropout, the masks come from its seeded stream for
        # this round, exactly as the device draws them, instead of torch's RNG.
        with _contracted_dropout(self.net, server_round) as dropout_masks:
            train(
                self.net,
                self.trainloader,
                epochs=local_epochs,
                dataset_name=self.dataset_name,
                progress_callback=progress_callback,
                proximal_mu=proximal_mu,
                global_params=global_params,
                learning_rate_override=learning_rate_override,
                dropout_masks=dropout_masks,
            )

        # DEBUG: Check if parameters changed (skip for LLM_LORA — adapter key namespaces
        # differ between the compacted peft upload form and net.state_dict(), causing KeyError)
        if not USE_LLM_LORA:
            final_params = self.net.state_dict()
            print("\n[FIT DEBUG] Final parameter stats:")
            for name, param in list(final_params.items())[:3]:  # First 3 layers
                print(f"  {name}: mean={param.mean().item():.6f}, std={param.std().item():.6f}")

            print("\n[FIT DEBUG] Parameter changes:")
            total_change = 0
            num_params = 0
            for name in list(initial_params.keys())[:3]:
                change = (final_params[name] - initial_params[name]).abs().mean().item()
                print(f"  {name}: avg change = {change:.6e}")
                total_change += change
                num_params += 1
            print(f"  Average parameter change: {total_change/num_params:.6e}")

            if total_change/num_params < 1e-8:
                print("  WARNING: Parameters barely changed! Model may not be training!")

        # Logging after training
        log_processing_usage("after training finished")

        # Right before: return self.net.state_dict(), len(self.trainloader.dataset)

        # === ADD THIS ===
        print(f"\n[JAVA CLIENT DEBUG] Training complete for round {server_round}")
        print(f"  Total batches trained: {len(self.trainloader)}")

        # Check if model actually learned
        if USE_LLM:
            final_score_weight = self.net.score.weight
            print(f"  Final score.weight mean: {final_score_weight.mean().item():.6f}")
            print(f"  Final score.weight std: {final_score_weight.std().item():.6f}")

            # Most importantly - did the model's predictions change?
            self.net.eval()
            with torch.no_grad():
                first_batch = next(iter(self.trainloader))
                batch = {k: v.to(DEVICE) for k, v in first_batch.items()}
                outputs = self.net(**batch)
                predictions = torch.argmax(outputs.logits, dim=-1)
                print(f"  Sample predictions after training: {predictions[:8]}")
                print(f"  Sample labels: {batch['labels'][:8]}")
                accuracy_on_batch = (predictions == batch['labels']).float().mean().item()*100
                print(f"  Accuracy on first training batch: {accuracy_on_batch:.2f}%")
            self.net.train()
        # === END ADD ===

        # ONE upload path. get_parameters() owns what this client federates for every arm: the
        # LoRA adapter, the frozen head, or the FULL state_dict minus what the wire cannot carry.
        #
        # This used to fork, with the FULL arm returning self.net.state_dict() raw. That bypassed
        # the wire filter, so a BatchNorm model's int64 num_batches_tracked re-entered the global
        # model through the round-1 aggregate and the round-2 download then failed to serialise.
        # A second path around a filter is how the arm broke too; there is now only one.
        self.latest_timings = getattr(self.net, "_train_timings", {})
        return self.get_parameters(), len(self.trainloader.dataset)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ECG_DATASET_PATH = os.path.join(SCRIPT_DIR, "ecg_data", "ecg.csv")  # Hardcoded ECG dataset path
ECG_NUM_CLIENTS = 5  # Hardcoded number of clients for ECG


def apply_ecg_run_settings(args):
    """The MLP recipe's ECG dataset settings: (dataset path, client count), with ``args.dataset`` set to "ecg".

    Only the dataset is the recipe's. The strategy stays the run's: this used to force DeComFL onto every MLP run,
    after the execution contract had already been accepted for the run's own strategy. Other recipes get
    (None, None) and are left untouched.
    """
    if (getattr(args, "model_type", None) or "").upper() != "MLP":
        return None, None
    args.dataset = "ecg"
    return getattr(args, "dataset_path", None) or ECG_DATASET_PATH, ECG_NUM_CLIENTS


def _resolve_decomfl_golden_fixture_dir():
    """Locate the committed golden fixture dir (framework/tests/fixtures/decomfl_golden) by walking
    up from this script to the repo root that carries it — mirrors tests/conftest.py's framework/src
    walk, so it resolves in a bare checkout and in a deploy without a hard-coded absolute path."""
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(12):
        candidate = os.path.join(d, "framework", "tests", "fixtures", "decomfl_golden")
        if os.path.isdir(candidate):
            return candidate
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    raise FileNotFoundError(
        "decomfl_golden fixture dir not found (framework/tests/fixtures/decomfl_golden)"
    )


def build_tinynet_golden_model(device=DEVICE):
    """Build the golden DeComFL TinyNet from the SHARED recipe — the SINGLE source of truth, the
    exact builder the server uses (init_model.get_model / fl_server → recipes). Never redefine the
    TinyNet inline here: building via the recipe guarantees the client's state_dict keys and the
    frozen fc2 backbone are byte-identical to the server-built net and the phone's golden .pte."""
    import recipes
    return recipes.get_recipe("TINYNET_GOLDEN").build_model(device)


def build_tinynet_golden_decomfl_loader(partition_id=0, batch_size=8):
    """Real DataLoader for a TINYNET_GOLDEN DeComFL desktop client.

    Data source: the committed canonical golden fixture — zo_inputs.f32 + zo_targets.i64 (shapes
    read from zo_manifest.json) — the SAME 4-dim golden batch the mobile ExecuTorch client and the
    cross-language g-scalar goldens train on, so a desktop client co-trains the *identical* golden
    task as the phone. ``partition_id`` seeds a deterministic per-client shuffle so multiple desktop
    clients form a genuine (non-identical batch-order) federation off the shared batch. Yields
    ``(inputs[B,4] float32, targets[B] int64)`` and supports ``len(loader.dataset)``.
    """
    import json
    from torch.utils.data import TensorDataset

    fx = _resolve_decomfl_golden_fixture_dir()
    with open(os.path.join(fx, "zo_manifest.json")) as f:
        manifest = json.load(f)

    inputs = np.fromfile(os.path.join(fx, manifest["inputs_file"]), dtype="<f4").reshape(
        manifest["inputs_shape"]
    )
    targets = np.fromfile(os.path.join(fx, manifest["targets_file"]), dtype="<i8").reshape(
        manifest["targets_shape"]
    )
    x = torch.from_numpy(inputs.copy()).float()
    y = torch.from_numpy(targets.copy()).long()

    generator = torch.Generator().manual_seed(int(partition_id))
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True, generator=generator)


def create_decomfl_compatible_loader(original_loader, is_llm=False):
    """
    Wrap a DataLoader to make it compatible with DeComFLClient.

    For LLM: Converts dict batches to (inputs_dict, labels) tuples
    For other models: Returns as-is
    """
    if not is_llm:
        return original_loader

    class LLMBatchWrapper:
        def __init__(self, loader):
            self.loader = loader

        def __iter__(self):
            for batch in self.loader:
                # Extract labels and create inputs dict
                labels = batch.pop('labels')
                inputs = batch  # Contains input_ids, attention_mask, etc.
                yield inputs, labels

        def __len__(self):
            return len(self.loader)

        @property
        def dataset(self):
            return self.loader.dataset

    return LLMBatchWrapper(original_loader)

# ==============================================================================
# --- Main Execution Block ---
# ==============================================================================
def build_arg_parser():
    """The client's CLI surface, as a function so it can be exercised without running a federation.

    Extracted from main() for P1-5: --training-arm has existed since P1-1b, but nothing passed it
    and nothing could test it, because the parser was built inside main() alongside device
    detection and a live gRPC connection. A flag that cannot be tested is a flag that can silently
    stop being honoured.
    """
    import recipes  # DA-14 Ph3.1: --model-type choices are data-driven (the recipe catalog)
    parser = argparse.ArgumentParser(description="FedLearn gRPC Client with Heartbeat")
    parser.add_argument("--project-id", type=str, required=True, help="Project ID")
    parser.add_argument("--server-address", type=str, required=True, help="gRPC server address")
    parser.add_argument("--partition-id", type=int, required=True, choices=range(0, NUM_PARTITIONS), help="Client partition ID")
    parser.add_argument("--model-type", type=str, choices=recipes.catalog_keys(), help="Model type (recipe catalog key)")
    parser.add_argument("--model-name", type=str, help="Model name")
    parser.add_argument("--aggregation", type=str, default="FFA_LORA", choices=["FFA_LORA", "FEDIT"], help="LoRA aggregation sub-mode (LLM_LORA only)")
    parser.add_argument("--task-type", type=str, default="SEQ_CLASSIFICATION", choices=["SEQ_CLASSIFICATION", "CAUSAL_LM"], help="LLM_LORA task type (generative vs classification)")
    parser.add_argument("--dataset", type=str, default="cb", choices=["cb", "sst2", "ecg"], help="Dataset")
    parser.add_argument("--dataset-path", type=str, default=None,
                        help="Own vector CSV, image package ZIP or Android snapshot directory; requires a LOCAL_SNAPSHOT contract")
    parser.add_argument("--nih-source", type=str, help="Original image root for a local NIH client manifest CSV")
    parser.add_argument("--strategy", type=str, default="FedAvg", help="FL strategy (FedAvg or DeComFL)")
    parser.add_argument("--training-arm", type=str, default=None,
                        help="Training arm: FULL (default) or FROZEN_HEAD. Must be one the "
                             "recipe declares in supported_arms; rejected at startup otherwise. "
                             "Omitted means FULL, so existing invocations are unchanged.")
    parser.add_argument("--execution-contract", type=str, default=None,
                        help="Path to the run's published execution contract (ProtoJSON). When given, the "
                             "client refuses to train unless the contract is valid for this project and states "
                             "exactly what this client executes.")
    parser.add_argument("--run-id", type=str, default=None,
                        help="The run the execution contract must belong to, when known.")
    parser.add_argument("--use-llm", action="store_true", help="Use LLM (deprecated, use --model-type TRANSFORMER)")
    parser.add_argument("--device", default=os.environ.get("FEDLEARN_DEVICE", "auto"),
                        choices=["auto", "cpu", "cuda", "mps"],
                        help="Compute device (default: auto — cuda>mps>cpu; FEDLEARN_DEVICE env fallback)")
    parser.add_argument("--worker-mode", type=str, default=os.environ.get("FEDLEARN_WORKER_MODE", "oneshot"),
                        choices=["oneshot", "persistent"],
                        help="Worker execution mode: 'oneshot' (default, fresh process per invocation) or "
                             "'persistent' (retains model in memory across rounds via worker daemon).")
    parser.add_argument("--daemon-url", type=str, default=os.environ.get("FEDLEARN_DAEMON_URL", "http://127.0.0.1:8089"),
                        help="Base URL of persistent worker daemon when --worker-mode=persistent (default: http://127.0.0.1:8089)")

    return parser


def parse_args(argv=None):
    """Parse client arguments. ``argv=None`` reads sys.argv, as argparse does."""
    return build_arg_parser().parse_args(argv)


def enforce_execution_contract(args, model_type, training_arm):
    """Refuse to train under a published execution contract this client would not execute exactly.

    Returns the accepted contract, or None when none was given (a legacy run), and keeps it in EXECUTION_CONTRACT so
    every round is held to it. Exits before any data or model is loaded when the contract is invalid, belongs to
    another run or project, or states different training.
    """
    global EXECUTION_CONTRACT, LOCAL_DATASET
    EXECUTION_CONTRACT = None
    LOCAL_DATASET = None
    if not getattr(args, "execution_contract", None):
        if model_type == "NIH_PNEUMONIA_CNN":
            raise SystemExit("Refusing to train: NIH requires an execution contract and explicit local data")
        if getattr(args, "dataset_path", None):
            raise SystemExit("Refusing to train: --dataset-path requires a LOCAL_SNAPSHOT execution contract")
        return None
    import execution_plan
    from fedlearn.contract import MalformedContractError, parse_contract_json

    try:
        with open(args.execution_contract, encoding="utf-8") as fh:
            contract = parse_contract_json(fh.read())
    except (OSError, MalformedContractError) as exc:
        raise SystemExit(f"Refusing to train: the execution contract could not be read ({exc})")
    local_path = getattr(args, "dataset_path", None)
    source = "LOCAL_SNAPSHOT" if local_path else "FIXTURE"
    problems = execution_plan.check_contract(contract, model_type, args.strategy, training_arm,
                                             project_id=args.project_id, run_id=args.run_id, data_source=source)
    if problems:
        raise SystemExit("Refusing to train under this execution contract: " + "; ".join(problems))
    if local_path:
        from local_snapshot import load_local_snapshot, SeededSnapshotLoader
        from fedlearn.communication.generated import execution_contract_pb2 as pb
        training = contract.model_training
        cnn_decomfl = (model_type == "CNN" and args.strategy == "DeComFL"
            and training.update_protocol == pb.UPDATE_DECOMFL_SCALAR
            and training.local_training.batch_order == pb.BATCH_ORDER_SEQUENTIAL)
        if not cnn_decomfl and (training.update_protocol != pb.UPDATE_TRAINABLE_STATE_F32
                or training.local_training.batch_order != pb.BATCH_ORDER_SEEDED_PERMUTATION_V1):
            raise SystemExit("Refusing to train: local snapshots require supported contract batching")
        try:
            import recipes
            if model_type == "NIH_PNEUMONIA_CNN" and Path(local_path).suffix.lower() == ".csv":
                from nih_runtime import client_manifest_snapshot
                local = client_manifest_snapshot(local_path, getattr(args, "nih_source", None),
                                                 args.partition_id, training.data)
            else:
                local = load_local_snapshot(local_path, training.data, recipes.get_recipe(model_type).classes)
            if cnn_decomfl:
                if not 1 <= len(local.dataset) <= training.local_training.batch_size:
                    raise ValueError("CNN DeComFL requires one batch of 1–32 images")
                LOCAL_DATASET = DataLoader(local.dataset, batch_size=training.local_training.batch_size,
                    shuffle=False, drop_last=False)
            else:
                LOCAL_DATASET = SeededSnapshotLoader(local.dataset, batch_size=training.local_training.batch_size,
                    seed=int(contract.seed), drop_last=training.local_training.drop_last)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise SystemExit(f"Refusing to train: the local dataset is invalid ({exc})")
        print(f"[data] local snapshot {local.snapshot_id}: {len(local.dataset)} examples")
    print(f"[contract] execution contract accepted for run {contract.run_id}")
    EXECUTION_CONTRACT = contract
    return contract


def main():
    global USE_LLM, USE_MLP, USE_PNEUMONIA, USE_LLM_LORA, USE_DERIVED, USE_WIRE_SUBSET, TRAINING_ARM, MODEL_TYPE, LLM_LORA_AGGREGATION, LLM_LORA_MODEL_NAME, LLM_LORA_TASK_TYPE, DATASET_NAME, BATCH_SIZE, DEVICE

    print(f"\n{'='*60}")
    print("DEVICE DETECTION")
    print(f"{'='*60}")
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version: {torch.version.cuda}")
    print(f"Selected device: {DEVICE}")
    print(f"{'='*60}\n")
    args = parse_args()
    if args.dataset_path and not args.model_type:
        raise SystemExit("Refusing to train: --dataset-path requires --model-type")

    DEVICE = resolve_device(args.device)
    print(f"[device] resolved --device={args.device!r} -> {DEVICE}")

    # Determine model type
    if args.model_type:
        mt = args.model_type.upper()
        USE_LLM = (mt == "TRANSFORMER")
        USE_MLP = (mt == "MLP")
        USE_PNEUMONIA = (mt in ("PNEUMONIA_CNN", "NIH_PNEUMONIA_CNN"))
        USE_LLM_LORA = (mt == "LLM_LORA")
        # P1: the arm is SELECTED, not inferred from the key. FROZEN_DEMO keeps its historical
        # behaviour because its declared default resolves to FROZEN_HEAD when asked for; every
        # other recipe defaults to FULL, so existing projects are unchanged.
        import recipes as _r
        MODEL_TYPE = mt
        requested = getattr(args, "training_arm", None)
        if requested is None and mt == "FROZEN_DEMO":
            requested = "FROZEN_HEAD"      # preserve the pre-P1 behaviour of this demo recipe
        TRAINING_ARM = _r.validate_arm(mt, requested)
        # Derived from whether the arm federates a SUBSET, not from an arm-name comparison. The
        # name test silently excluded OVA_LP, which is also a subset arm -- and comparing arm names
        # is the pattern behind three defects today (the dataset chosen from the arm, the arm
        # applied in one build branch, the payload built two ways).
        USE_DERIVED = _r.trainable_prefixes(mt, TRAINING_ARM) is not None
        # Separate from USE_DERIVED on purpose: a recipe frozen by construction (TINYNET_GOLDEN)
        # federates a subset on the FULL arm, but must NOT go through the arm-freezing path.
        USE_WIRE_SUBSET = _r.federates_trainable_subset(mt, TRAINING_ARM)
    elif args.use_llm:
        USE_LLM = True
        USE_MLP = False
        USE_PNEUMONIA = False
        USE_LLM_LORA = False
    else:
        USE_LLM = False
        USE_MLP = False
        USE_PNEUMONIA = False
        USE_LLM_LORA = False

    # Execution contract v1: when the run published one, it must state exactly what this client executes. Checked
    # before any data or model is loaded.
    if args.model_type:
        enforce_execution_contract(args, MODEL_TYPE, TRAINING_ARM)
    elif getattr(args, "execution_contract", None):
        raise SystemExit("Refusing to train: an execution contract requires --model-type")

    if USE_LLM_LORA:
        LLM_LORA_AGGREGATION = args.aggregation
        LLM_LORA_MODEL_NAME = args.model_name or LLM_LORA_MODEL_NAME
        LLM_LORA_TASK_TYPE = args.task_type

    # === HARDCODED ECG/MLP OVERRIDE ===
    if USE_MLP:
        dataset_path, num_clients = apply_ecg_run_settings(args)

        print(f"\n{'='*60}")
        print("MLP MODEL DETECTED - Using Hardcoded ECG Configuration")
        print(f"{'='*60}")
        print(f"  Dataset: {args.dataset}")
        print(f"  Dataset path: {dataset_path}")
        print(f"  Num clients: {num_clients}")
        print(f"  Strategy: {args.strategy}")
        print(f"{'='*60}\n")
    elif USE_PNEUMONIA:
        args.dataset = "nih_pneumonia" if mt == "NIH_PNEUMONIA_CNN" else "pneumonia"
        dataset_path = None
        num_clients = int(os.environ.get("FEDLEARN_NUM_CLIENTS", "2"))
        print(f"\n{'='*60}")
        print(f"{mt} — chest X-ray federated training")
        if LOCAL_DATASET is not None:
            print(f"  Data: {len(LOCAL_DATASET.dataset)} contract-bound local images")
        else:
            print(f"  Num clients (Dirichlet partitions): {num_clients}")
            print("  Data: FEDLEARN_PNEUMONIA_DIR (local ImageFolder) or HuggingFace download")
        print(f"{'='*60}\n")
    else:
        dataset_path = None
        num_clients = 2  # Default for CNN/LLM

    # === END HARDCODED OVERRIDE ===

    DATASET_NAME = args.dataset

    # Set batch size based on model type
    if USE_LLM:
        config = DATASET_CONFIGS[args.dataset]
        BATCH_SIZE = config.get("batch_size_train", 8)  # Use config value, default 8
        print(f"  Batch size: {BATCH_SIZE}")
    elif USE_MLP:
        from config import get_dataset_config
        config = get_dataset_config("ecg")
        BATCH_SIZE = config.batch_size_train
    elif USE_PNEUMONIA:
        import recipes as _recipes
        BATCH_SIZE = int(os.environ.get("FEDLEARN_PNEUMONIA_BATCH", str(_recipes.PNEUMONIA_BATCH_SIZE)))
        _refuse_batch_outside_contract(BATCH_SIZE)
    else:
        BATCH_SIZE = 32

    # Print configuration
    print(f"\n{'='*60}")
    print("Starting FedLearn Client")
    print(f"{'='*60}")
    print("Configuration:")
    print(f"  Project ID: {args.project_id}")
    print(f"  Partition ID: {args.partition_id}")
    if USE_LLM_LORA:
        _banner_model_type = "LLM_LORA"
        _banner_model_name = args.model_name or LLM_LORA_MODEL_NAME
    else:
        _banner_model_type = args.model_type or ('LLM' if USE_LLM else 'CNN')
        _banner_model_name = args.model_name or MODEL_NAME
    print(f"  Model Type: {_banner_model_type}")
    print(f"  Model Name: {_banner_model_name}")
    print(f"  Strategy: {args.strategy}")
    print(f"  Dataset: {args.dataset.upper()}")

    if USE_LLM:
        print(f"  Num classes: {DATASET_CONFIGS[args.dataset]['num_classes']}")
        print(f"  Learning rate: {DATASET_CONFIGS[args.dataset]['learning_rate']}")
        print(f"  Local epochs: {DATASET_CONFIGS[args.dataset]['local_epochs']}")
    elif USE_MLP:
        from config import get_dataset_config
        config = get_dataset_config("ecg")
        print(f"  Num classes: {config.num_classes}")
        print(f"  Input dim: {config.input_dim}")
        print(f"  Learning rate: {config.learning_rate}")
        print(f"  Local epochs: {config.local_epochs}")
        print(f"  Dataset path: {dataset_path}")
        print(f"  Total clients: {num_clients}")

    print(f"  Device: {DEVICE}")
    print(f"  Server: {args.server_address}")
    print(f"{'='*60}\n")

    # LLM_LORA does not support DeComFL — the zeroth-order path requires a flat
    # float-vector parameter space that is incompatible with adapter-only sync.
    if USE_LLM_LORA and args.strategy.lower() == "decomfl":
        print("ERROR: LLM_LORA does not support the DeComFL strategy (use FedAvg/FedLoRA).")
        sys.exit(1)

    # === CREATE CLIENT BASED ON STRATEGY ===
    if args.strategy.lower() == 'decomfl':
        print("Using DeComFL client from framework")

        from config import get_decomfl_config

        if USE_MLP:
            # MLP/ECG with DeComFL — DA-14 Phase 1: model + client shard both via the recipe
            # registry (single authority). Byte-identical to the former inline ECGModel build +
            # get_ecg_loaders call (the recipe sources every ECG hyperparameter from the same config).
            import recipes
            decomfl_config = get_decomfl_config("ecg")

            net = recipes.get_recipe("MLP").build_model(DEVICE)
            trainloader, _ = recipes.get_recipe("MLP").load_client_data(
                partition_id=args.partition_id, num_clients=num_clients, dataset_path=dataset_path)

        elif USE_LLM:
            # LLM with DeComFL — DA-14 Phase 1 / FR-29: build via the registry (head width =
            # len(classes)=3), matching the wire the server initialises for every TRANSFORMER run.
            decomfl_config = get_decomfl_config("default")

            import recipes
            net = recipes.get_recipe("TRANSFORMER").build_model(DEVICE)

            # Load LLM data (reuse existing load_data function)
            trainloader_original, _ = load_data(
                partition_id=args.partition_id,
                dataset_name=args.dataset,
                dataset_path=None,
                num_clients=num_clients
            )

            # Wrap the loader to make it DeComFL-compatible
            trainloader = create_decomfl_compatible_loader(trainloader_original, is_llm=True)

        elif args.model_type and args.model_type.upper() == 'TINYNET_GOLDEN':
            # Golden DeComFL demo: a desktop client co-training the on-device TinyNet, with the
            # phone as another client. Model + frozen backbone come from the SHARED recipe (single
            # source of truth → keys match the server), and the 4-dim task data comes from the
            # committed golden fixture, so this desktop trains the IDENTICAL task as the phone.
            decomfl_config = get_decomfl_config("default")
            net = build_tinynet_golden_model(DEVICE)
            trainloader = build_tinynet_golden_decomfl_loader(partition_id=args.partition_id)

        else:
            # CNN with DeComFL — DA-14 Phase 2: build via the recipe registry (single authority).
            decomfl_config = get_decomfl_config("default")
            import recipes
            net = recipes.get_recipe("CNN").build_model(DEVICE)

            trainloader, _ = load_data(
                partition_id=args.partition_id,
                dataset_name=args.dataset,
                dataset_path=None,
                num_clients=num_clients
            )

        # Create DeComFL client (works for all model types)
        client = build_decomfl_client(net, trainloader, decomfl_config.smoothing_param)

        client_id = f"project_{args.project_id}_client_{args.partition_id}"

        print(f"Connecting to gRPC server at {args.server_address}...")

        try:
            # Start DeComFL client. Returns a terminal outcome:
            #   "completed"    -> run finished normally (all rounds done)
            #   "disconnected" -> server went away mid-run
            #   "error"        -> registration/unexpected failure
            outcome = fl.client.start_decomfl_client(
                server_address=args.server_address,
                client=client,
                client_id=client_id
            )
            if outcome == "completed":
                print(f"[{client_id}] Run complete; client exiting cleanly.")
            else:
                print(f"[{client_id}] DeComFL session ended ({outcome}).")
        except KeyboardInterrupt:
            print(f"\n[{client_id}] Interrupted by user. Shutting down...")
        except Exception as e:
            print(f"[{client_id}] Error: {e}")
            raise
        finally:
            print(f"[{client_id}] Client disconnected.")

    else:
        # Use standard FedAvg client
        print("Using FedAvg client (standard parameter download)")

        client = ZOSLClient(
            partition_id=args.partition_id,
            dataset_name=args.dataset,
            dataset_path=dataset_path,
            num_clients=num_clients
        )
        client_id = f"project_{args.project_id}_client_{args.partition_id}"

        print(f"Connecting to gRPC server at {args.server_address}...")

        try:
            # Start the client
            fl.client.start_client(
                server_address=args.server_address,
                client=client,
                client_id=client_id
            )

        except KeyboardInterrupt:
            print(f"\n[{client_id}] Interrupted by user. Shutting down...")
        except Exception as e:
            print(f"[{client_id}] Error: {e}")
            raise
        finally:
            print("\n=== Utilization Summary ===")
            print(f"{'Step':25} {'CPU RAM (MB)':15} {'GPU Alloc (MB)':15} {'GPU Reserved (MB)':18} {'GPU Util (%)':12}")

            for entry in utilization_log:
                print(f"{entry['step']:25}"
                      f"{entry['cpu_ram_mb']:<15.2f}"
                      f"{(entry['gpu_alloc_mb'] or 0):<15.2f}"
                      f"{(entry['gpu_reserved_mb'] or 0):<18.2f}"
                      f"{(entry['gpu_util_percent'] or 0):<12}")

            print(f"[{client_id}] Client disconnected.")


if __name__ == "__main__":
    main()
