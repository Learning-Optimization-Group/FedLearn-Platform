if __name__ == "__main__":
    from workload_dispatch import dispatch_tree_cli
    dispatch_tree_cli("init")

import argparse
import os
import numpy as np

# ECG/MLP dims now live in the recipe registry (recipes.get_recipe('MLP').build_model); the ECG
# CSV path lives in recipes._ecg_default_csv_path — this script no longer hardcodes them.

# ==============================================================================
# --- Model Definitions ---
# ==============================================================================
def get_model(model_type: str, model_name: str, device: str, aggregation: str = "FFA_LORA",
              task_type: str = "SEQ_CLASSIFICATION"):
    """Returns a model instance based on the user's selection.

    DA-14 Ph3.1: data-driven dispatch — every model type builds through the recipe registry, so
    adding a model type is a recipes.py entry with NO init_model branch (nor a client/infer/server
    branch). get_recipe raises on an unknown key; per-type guards (e.g. TRANSFORMER's opt-125m-only
    rule) live in the recipe's build_model. The unused model_name/aggregation/task_type kwargs are
    accepted-and-ignored by every non-LLM recipe, so one call serves all keys.
    """
    print(f"Loading model: {model_type} / {model_name}")
    model_type = model_type.upper()
    model_name = model_name.lower()

    import recipes
    return recipes.get_recipe(model_type).build_model(
        device, model_name=model_name, aggregation=aggregation, task_type=task_type)

# ==============================================================================
# --- Training Function ---
# ==============================================================================
def get_optimizer(optimizer_name: str, model_parameters):
    """Returns a PyTorch optimizer instance based on its name."""
    import torch

    print(f"Using optimizer: {optimizer_name}")
    optimizer_name = optimizer_name.lower()
    if optimizer_name == 'adamw':
        return torch.optim.AdamW(model_parameters)
    elif optimizer_name == 'sgd':
        return torch.optim.SGD(model_parameters, lr=0.01, momentum=0.9)
    elif optimizer_name == 'rmsprop':
        return torch.optim.RMSprop(model_parameters)

    if optimizer_name != 'adam':
        print(f"Warning: Optimizer '{optimizer_name}' not recognized. Defaulting to Adam.")
    return torch.optim.Adam(model_parameters)

def train(net, trainloader, epochs: int, optimizer_name: str, device: str):
    """Train the network on the training set with a specified optimizer."""
    import torch

    print(f"Starting CNN pre-training on device: {device}...")
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = get_optimizer(optimizer_name, net.parameters())
    net.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch in trainloader:
            images, labels = batch[0].to(device), batch[1].to(device)
            optimizer.zero_grad()
            outputs = net(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs}: pre-train loss {epoch_loss / len(trainloader):.4f}")

# ==============================================================================
# --- Main Execution Block ---
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Initialize and optionally pre-train a model.")
    parser.add_argument("--model-type", type=str, required=True)
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--optimizer", type=str, required=True)
    parser.add_argument("--out", type=str, required=True, help="Output path for the .npz file")
    parser.add_argument("--pretrain-epochs", type=int, default=0)
    parser.add_argument("--aggregation", type=str, default="FFA_LORA",
                        choices=["FFA_LORA", "FEDIT"], help="LoRA aggregation sub-mode (LLM_LORA only)")
    parser.add_argument("--task-type", type=str, default="SEQ_CLASSIFICATION",
                        choices=["SEQ_CLASSIFICATION", "CAUSAL_LM"], help="LLM_LORA task type (generative vs classification)")
    parser.add_argument("--init-from-pretrained", action="store_true",
                        help="Record pretrained-foundation initialization provenance (V20)")
    parser.add_argument("--base-ref-sha256", type=str, default=None,
                        help="Optional SHA-256 digest of the base registry model reference")
    parser.add_argument("--derivation-spec", type=str, default=None,
                        help="Optional JSON/string derivation specification for artifact lineage")
    args = parser.parse_args()
    if args.init_from_pretrained or args.base_ref_sha256 or args.derivation_spec:
        print(
            f"Derivation metadata: pretrained={args.init_from_pretrained} "
            f"base_ref_sha256={args.base_ref_sha256} derivation_spec={args.derivation_spec}"
        )

    import torch

    if torch.cuda.is_available():
        DEVICE = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        DEVICE = "mps"
    else:
        DEVICE = "cpu"
    print(f"Using device: {DEVICE}")

    net = get_model(args.model_type, args.model_name, DEVICE, aggregation=args.aggregation,
                    task_type=args.task_type)
    print(f"\n{'='*60}")
    print("MODEL ARCHITECTURE CHECK")
    print(f"{'='*60}")
    print(f"Model type: {args.model_type}")
    print(f"Model name: {args.model_name}")

    if args.model_type.upper() == "TRANSFORMER":
        print("\nClassification head parameters:")
        print(f"  score.weight shape: {net.score.weight.shape}")
        if hasattr(net.score, 'bias') and net.score.bias is not None:
            print(f"  score.bias shape: {net.score.bias.shape}")
        else:
            print("  score.bias: None (no bias)")
        print("  Expected for CB: [3, 768] and [3]")
        if net.score.weight.shape[0] != 3:
            print(f"  ❌ WARNING: Expected 3 classes, got {net.score.weight.shape[0]}")
        else:
            print("  ✅ Correct number of classes (3)")
        if args.pretrain_epochs > 0:
            print("--- WARNING: Server-side pre-training is not applicable for pre-trained LLMs. --pretrain-epochs ignored. ---")
        print("--- Initializing Transformer from public Hugging Face checkpoint. ---")

    elif args.model_type.upper() == "CNN":
        if args.pretrain_epochs > 0:
            from torch.utils.data import DataLoader, Subset
            from torchvision.datasets import CIFAR10
            import torchvision.transforms as transforms

            print(f"--- Starting server-side pre-training for CNN for {args.pretrain_epochs} epochs... ---")
            pytorch_transforms = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
            full_trainset = CIFAR10(root="./data", train=True, download=True, transform=pytorch_transforms)
            pretrain_subset = Subset(full_trainset, range(1000))
            pretrain_loader = DataLoader(pretrain_subset, batch_size=32, shuffle=True)
            train(net, pretrain_loader, epochs=args.pretrain_epochs, optimizer_name=args.optimizer, device=DEVICE)
            print("--- Pre-training complete. ---")
        else:
            print("--- No pre-training requested. Initializing CNN with random weights. ---")

    elif args.model_type.upper() == "MLP":
        if args.pretrain_epochs > 0:
            print("--- WARNING: Pre-training not supported for MLP. Ignoring --pretrain-epochs. ---")
        print("--- Initializing MLP with random weights (Xavier initialization). ---")

    elif args.model_type.upper() == "LLM_LORA":
        if args.pretrain_epochs > 0:
            print("--- WARNING: Server-side pre-training is not applicable for LoRA (base is frozen). --pretrain-epochs ignored. ---")

    print("Saving initial model weights...")
    print("\nTotal parameters in model:")
    if args.model_type.upper() == "LLM_LORA":
        from peft import get_peft_model_state_dict
        state_dict = get_peft_model_state_dict(net, save_embedding_layers=False)
    elif args.model_type.upper() == "TINYNET_GOLDEN":
        # DeComFL federates the TRAINABLE params only; the frozen fc2 is deterministically rebuilt
        # from the recipe on every peer (server + phone + desktop clients), so it must never go on
        # the wire. Persist the requires_grad-filtered trainable layout (25 = fc1) so the server's
        # DeComFL model_dim equals the 25-dim clients — a full state_dict() would make model_dim=43
        # and reject every client (see framework decomfl_strategy.py:281-288 + trainable_state).
        # Mirrors the LLM_LORA adapter-only branch above.
        from fedlearn.estimators.params import trainable_state
        state_dict = trainable_state(net)
    else:
        state_dict = net.state_dict()

    print(f"  Number of tensors: {len(state_dict)}")
    print("  First 10 keys:")
    for i, key in enumerate(list(state_dict.keys())[:10]):
        print(f"    {i+1}. {key}: {state_dict[key].shape}")
    print("  Last 5 keys:")
    for i, key in enumerate(list(state_dict.keys())[-5:]):
        print(f"    {i+1}. {key}: {state_dict[key].shape}")
    print(f"{'='*60}\n")

    
    params_to_save = {
        key.replace('.', '__DOT__'): tensor.detach().cpu().numpy()
        for key, tensor in state_dict.items()
        if torch.is_tensor(tensor)
    }

    output_dir = os.path.dirname(args.out)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    np.savez(args.out, **params_to_save)
    print(f"Initial model weights with layer names saved to {args.out}")

if __name__ == "__main__":
    main()
