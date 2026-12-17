# mobile_client/scripts/pte_export.py
"""Functional .pte export for the ExecuTorch mobile FL core.

Exports two weight-free functional graphs:
  - Loss graph:  forward(flat_trainable, x, y) -> cross_entropy
  - Infer graph: forward(flat_trainable, x)    -> logits

In both cases the model's *trainable* parameters enter as the single flat input (in
named_parameters() order, matching ZerothOrderEstimator._get_flat_params / C++ getFlatParams)
and *frozen* parameters are baked in as constants. ExecuTorch runs the graph; the C++ FL core
owns and perturbs the flat vector. Validated toolchain: torch 2.12.0 + executorch 1.3.1.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call
from torch.export import Dim, export


def _batch_dim(max_batch: int | None):
    """The example count as an export dimension: dynamic from 1 to ``max_batch``, or static (None).

    A static dimension fixes every program to the example batch it was exported with, so a device dataset of any
    other size is refused at runtime (ExecuTorch NotSupported). A dynamic one lets a device train its own dataset,
    and a final partial minibatch, up to the bound the runtime plans memory for.
    """
    if max_batch is None:
        return None
    if max_batch < 1:
        raise ValueError(f"max_batch must be at least 1, not {max_batch}")
    return Dim("batch", min=1, max=max_batch)


def trainable_names(model: nn.Module) -> list[str]:
    return [n for n, p in model.named_parameters() if p.requires_grad]


def trainable_flat(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for n, p in model.named_parameters() if p.requires_grad])


def batch_norm_layers(model: nn.Module) -> list[tuple[str, int, float, float]]:
    """(module name, channels, momentum, eps) of each BatchNorm2d, in named_modules order: the order a training
    program returns their batch statistics in and a device's state carries their running statistics in."""
    return [(name, m.num_features, float(m.momentum), float(m.eps)) for name, m in model.named_modules()
            if isinstance(m, (nn.BatchNorm2d, TrainBatchNorm2d))]


def federated_buffer_names(model: nn.Module) -> list[str]:
    """The BatchNorm running statistics a FULL-arm participant federates: each layer's mean, then its variance."""
    return [f"{name}.{stat}" for name, _n, _m, _e in batch_norm_layers(model) for stat in ("running_mean", "running_var")]


def federated_flat(model: nn.Module) -> torch.Tensor:
    """The trainable parameters, then the federated BatchNorm running statistics (federated_buffer_names order)."""
    buffers = dict(model.named_buffers())
    return torch.cat([trainable_flat(model)] + [buffers[n].detach().reshape(-1) for n in federated_buffer_names(model)])


def _unflatten_params(
    base: nn.Module,
    frozen: dict,
    names: list[str],
    shapes: list,
    numel: list[int],
    flat: torch.Tensor,
) -> dict:
    """Reconstruct the full param dict from the flat trainable vector + baked-in frozen params."""
    params = dict(frozen)
    off = 0
    for n, s, k in zip(names, shapes, numel):
        params[n] = flat[off:off + k].reshape(s)
        off += k
    return params


class _FunctionalLoss(nn.Module):
    """forward(flat_trainable, x, y) -> cross_entropy. Trainable params come from flat_trainable;
    frozen params are constants. The base model is hidden in a list so its parameters are NOT
    registered on this wrapper (the exported graph has zero module params)."""

    def __init__(self, base: nn.Module, include_buffers: bool = False):
        super().__init__()
        self._base = [base]  # list hides base from nn.Module param registration
        # With include_buffers, the flat input continues with the BatchNorm running statistics (federated_flat), so
        # a device's evaluation uses the statistics it has trained, not the ones baked in at export.
        self._names = trainable_names(base) + (federated_buffer_names(base) if include_buffers else [])
        tensors = dict(base.named_parameters()) | dict(base.named_buffers())
        self._shapes = [tensors[n].shape for n in self._names]
        self._numel = [tensors[n].numel() for n in self._names]
        # Frozen params captured as constants (detached, not registered as state).
        self._frozen = {n: p.detach().clone() for n, p in base.named_parameters() if not p.requires_grad}

    def forward(self, flat_trainable: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        params = _unflatten_params(
            self._base[0], self._frozen, self._names, self._shapes, self._numel, flat_trainable
        )
        logits = functional_call(self._base[0], params, (x,))
        return torch.nn.functional.cross_entropy(logits, y)


class _FunctionalInfer(nn.Module):
    """forward(flat_trainable, x) -> logits. Two inputs; no cross-entropy, no y.
    Trainable params come from flat_trainable; frozen params are baked-in constants.
    The base model is hidden in a list so its parameters are NOT registered on this wrapper
    (the exported graph has zero module params)."""

    def __init__(self, base: nn.Module, include_buffers: bool = False):
        super().__init__()
        self._base = [base]  # list hides base from nn.Module param registration
        # With include_buffers, the flat input continues with the BatchNorm running statistics (federated_flat), so
        # a device's evaluation uses the statistics it has trained, not the ones baked in at export.
        self._names = trainable_names(base) + (federated_buffer_names(base) if include_buffers else [])
        tensors = dict(base.named_parameters()) | dict(base.named_buffers())
        self._shapes = [tensors[n].shape for n in self._names]
        self._numel = [tensors[n].numel() for n in self._names]
        # Frozen params captured as constants (detached, not registered as state).
        self._frozen = {n: p.detach().clone() for n, p in base.named_parameters() if not p.requires_grad}

    def forward(self, flat_trainable: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        params = _unflatten_params(
            self._base[0], self._frozen, self._names, self._shapes, self._numel, flat_trainable
        )
        return functional_call(self._base[0], params, (x,))


SUPPORTED_DELEGATES = ("portable", "xnnpack", "coreml", "mps", "vulkan")


def _to_executorch_with_delegate(
    ep,
    delegate: str = "portable",
    *,
    mps_use_fp16: bool = False,
) -> bytes:
    """Lower an exported ATen program to ExecuTorch using the selected inference/ZO delegate."""
    from executorch.exir import to_edge, to_edge_transform_and_lower

    normalized = delegate.lower()
    if normalized not in SUPPORTED_DELEGATES:
        raise ValueError(
            f"unsupported ExecuTorch delegate '{delegate}'; expected one of {SUPPORTED_DELEGATES}"
        )

    if normalized == "portable":
        return to_edge(ep).to_executorch().buffer

    if normalized == "xnnpack":
        from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner

        partitioner = [XnnpackPartitioner()]
    elif normalized == "coreml":
        from executorch.backends.apple.coreml.partition.coreml_partitioner import CoreMLPartitioner

        partitioner = [CoreMLPartitioner()]
    elif normalized == "mps":
        from executorch.backends.apple.mps.partition.mps_partitioner import MPSPartitioner
        from executorch.exir.backend.compile_spec_schema import CompileSpec

        partitioner = [MPSPartitioner(compile_specs=[CompileSpec("use_fp16", bytes([int(mps_use_fp16)]))])]
    else:  # vulkan
        from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner

        partitioner = [VulkanPartitioner()]

    return to_edge_transform_and_lower(ep, partitioner=partitioner).to_executorch().buffer


def export_functional_pte(model: nn.Module, example_inputs: tuple[torch.Tensor, torch.Tensor],
                          max_batch: int | None = None, include_buffers: bool = False,
                          delegate: str = "portable", mps_use_fp16: bool = False) -> bytes:
    """Return .pte bytes for forward(flat_trainable, x, y) -> cross_entropy.

    ``max_batch`` makes the example count dynamic (1..max_batch); None keeps it static at the example's.
    ``delegate`` selects an optional backend lowering ('portable'|'xnnpack'|'coreml'|'mps'|'vulkan')."""
    model = model.eval()
    wrapper = _FunctionalLoss(model, include_buffers).eval()
    assert sum(p.numel() for p in wrapper.parameters()) == 0, "wrapper must register 0 params"
    x, y = example_inputs
    ex = (federated_flat(model) if include_buffers else trainable_flat(model), x, y)
    batch = _batch_dim(max_batch)
    ep = export(wrapper, ex, dynamic_shapes=None if batch is None else (None, {0: batch}, {0: batch}))
    return _to_executorch_with_delegate(ep, delegate=delegate, mps_use_fp16=mps_use_fp16)


def export_functional_infer_pte(model: nn.Module, example_x: torch.Tensor, max_batch: int | None = None,
                                include_buffers: bool = False, delegate: str = "portable",
                                mps_use_fp16: bool = False) -> bytes:
    """Return .pte bytes for forward(flat_trainable, x) -> logits (``max_batch``/``delegate`` as in export_functional_pte)."""
    model = model.eval()
    wrapper = _FunctionalInfer(model, include_buffers).eval()
    assert sum(p.numel() for p in wrapper.parameters()) == 0, "wrapper must register 0 params"
    batch = _batch_dim(max_batch)
    ep = export(wrapper, (federated_flat(model) if include_buffers else trainable_flat(model), example_x),
                dynamic_shapes=None if batch is None else (None, {0: batch}))
    return _to_executorch_with_delegate(ep, delegate=delegate, mps_use_fp16=mps_use_fp16)


# --- Trainable (first-order) export -------------------------------------------------------------
# The functional graphs above are weight-FREE (params enter as a flat input) — the C++ core owns and
# perturbs the flat vector, which is why the zeroth-order path needs no autograd. First-order FedAvg
# needs REAL gradients, i.e. the ExecuTorch training extension: params live INSIDE the module and the
# backward pass is captured AS a graph at export time via ``_export_forward_backward``. The resulting
# .pte exposes gradients through ``training_module.named_gradients`` at runtime (Phase B M1b).


class _TrainingGraph(nn.Module):
    """forward(x, y) -> (loss, prediction), with the base model's parameters registered INTERNALLY.

    Frozen params (requires_grad=False) receive no gradient in the captured backward graph, so the
    training module's trainable ``named_parameters`` == the base model's trainable set (same order),
    matching ``estimators.params`` / ``trainable_flat``. The base model is registered as a submodule
    named ``base``, so the exported trainable param names carry a ``base.`` prefix — see
    ``training_trainable_names`` for the exact runtime names + canonical order the C++ side re-maps
    ET's (alphabetically-keyed) ``named_parameters`` map into.
    """

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.loss = nn.CrossEntropyLoss()

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        out = self.base(x)
        return self.loss(out, y), out.detach().argmax(1)


class TrainBatchNorm2d(nn.Module):
    """Training-mode BatchNorm2d from primitive ops, for a mobile training program.

    ExecuTorch cannot lower training-mode BatchNorm, so a program normalises with the batch's own statistics through
    mean, multiply and rsqrt (the biased variance, as torch's training mode does) and returns them, so the device can
    update the running statistics by BATCH_NORM_RUNNING_STATS_V1. It shares the original layer's weight and bias and
    keeps its running buffers for the record; it never updates them itself.

    It computes in float64 and returns float32. ExecuTorch's portable mean and sum kernels accumulate one element after
    another in the tensor's type; in float32, over ResNet-18's 25,088 values per channel, the backward pass's nearly
    cancelling sums lost ~1e-3 of the gradient, where torch's BatchNorm (accumulating in double) loses ~4e-6.
    """

    def __init__(self, bn: nn.BatchNorm2d):
        super().__init__()
        self.weight, self.bias = bn.weight, bn.bias
        self.register_buffer("running_mean", bn.running_mean.detach().clone())
        self.register_buffer("running_var", bn.running_var.detach().clone())
        self.num_features, self.eps, self.momentum = bn.num_features, bn.eps, bn.momentum
        self.stats = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wide = x.double()
        mean = wide.mean(dim=(0, 2, 3))
        centered = wide - mean[None, :, None, None]
        var = (centered * centered).mean(dim=(0, 2, 3))
        self.stats = (mean.float().detach(), var.float().detach())
        scale = torch.rsqrt(var + self.eps) * self.weight.double()
        return (centered * scale[None, :, None, None] + self.bias.double()[None, :, None, None]).to(x.dtype)


class _BatchNormTrainingGraph(nn.Module):
    """forward(x, y) -> (loss, prediction, mean_0, var_0, mean_1, var_1, ...): every BatchNorm2d of the base model is a
    TrainBatchNorm2d, and the batch statistics follow the loss in batch_norm_layers order."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = copy.deepcopy(base)
        for name, module in list(self.base.named_modules()):
            if isinstance(module, nn.BatchNorm2d):
                parent_name, _, child = name.rpartition(".")
                parent = self.base.get_submodule(parent_name) if parent_name else self.base
                setattr(parent, child, TrainBatchNorm2d(module))
        self.layers = [m for m in self.base.modules() if isinstance(m, TrainBatchNorm2d)]
        self.loss = nn.CrossEntropyLoss()

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        out = self.base(x)
        stats = [t for layer in self.layers for t in layer.stats]
        return (self.loss(out, y), out.detach().argmax(1), *stats)


def export_bn_trainable_pte(model: nn.Module, example_inputs: tuple[torch.Tensor, torch.Tensor],
                            max_batch: int | None = None) -> bytes:
    """A trainable graph for a model with BatchNorm: forward(x, y) -> (loss, prediction, batch statistics...), with
    training-mode BatchNorm rebuilt from primitive ops. Trainable parameter names and order are export_trainable_pte's."""
    from executorch.exir import to_edge

    return to_edge(bn_training_graph(model, example_inputs, max_batch)).to_executorch().buffer


def bn_training_graph(model: nn.Module, example_inputs: tuple[torch.Tensor, torch.Tensor],
                      max_batch: int | None = None):
    """The joint forward-backward ExportedProgram export_bn_trainable_pte lowers."""
    from torch.export.experimental import _export_forward_backward

    wrapper = _BatchNormTrainingGraph(model)
    if not wrapper.layers:
        raise ValueError("the model has no BatchNorm2d; use export_trainable_pte")
    x, y = example_inputs
    batch = _batch_dim(max_batch)
    ep = export(wrapper, (x, y), strict=True, dynamic_shapes=None if batch is None else ({0: batch}, {0: batch}))
    return _export_forward_backward(ep)


class _DropoutMaskSlot(nn.Module):
    """Stands in for an nn.Dropout in a mobile training program: multiplies by the mask the step was given."""

    def __init__(self) -> None:
        super().__init__()
        self.mask = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.mask


class _MaskedTrainingGraph(nn.Module):
    """forward(x, y, masks) -> (loss, prediction), with every nn.Dropout replaced by multiplication with a mask input.

    The masks (one per dropout layer, in named_modules() order, each shaped like that layer's activation) come from
    the contract's DROPOUT_MASKS_SEEDED_V1 stream, so a device's step is reproducible; torch's own dropout RNG is not.
    """

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = copy.deepcopy(base)
        self.slots: list[tuple[str, _DropoutMaskSlot]] = []
        for name, module in list(self.base.named_modules()):
            if isinstance(module, nn.Dropout):
                parent_name, _, child = name.rpartition(".")
                parent = self.base.get_submodule(parent_name) if parent_name else self.base
                slot = _DropoutMaskSlot()
                setattr(parent, child, slot)
                self.slots.append((name, slot))
        self.loss = nn.CrossEntropyLoss()

    def forward(self, x: torch.Tensor, y: torch.Tensor, masks: tuple[torch.Tensor, ...]):
        for (_, slot), mask in zip(self.slots, masks):
            slot.mask = mask
        out = self.base(x)
        return self.loss(out, y), out.detach().argmax(1)


def dropout_layers(model: nn.Module) -> list[tuple[str, float]]:
    """The model's dropout layers in forward (named_modules) order, with their rates: what the contract states."""
    return [(name, float(m.p)) for name, m in model.named_modules() if isinstance(m, nn.Dropout)]


def export_masked_trainable_pte(model: nn.Module, example_inputs: tuple[torch.Tensor, torch.Tensor],
                                mask_shapes: list[tuple[int, ...]], max_batch: int | None = None) -> bytes:
    """A trainable graph whose dropout layers take their masks as inputs: forward(x, y, masks).

    ``mask_shapes`` are the per-example activation shapes of the dropout layers, in dropout_layers() order; the batch
    dimension is dynamic like x's when ``max_batch`` is given. Frozen params are baked as in export_trainable_pte.
    """
    from executorch.exir import to_edge
    from torch.export.experimental import _export_forward_backward

    wrapper = _MaskedTrainingGraph(model)
    if len(wrapper.slots) != len(mask_shapes):
        raise ValueError(f"the model has {len(wrapper.slots)} dropout layers, not {len(mask_shapes)}")
    x, y = example_inputs
    masks = tuple(torch.ones(x.shape[0], *shape) for shape in mask_shapes)
    batch = _batch_dim(max_batch)
    dynamic = None if batch is None else ({0: batch}, {0: batch}, tuple({0: batch} for _ in masks))
    ep = export(wrapper, (x, y, masks), strict=True, dynamic_shapes=dynamic)
    ep = _export_forward_backward(ep)
    return to_edge(ep).to_executorch().buffer


def training_trainable_names(model: nn.Module) -> list[str]:
    """The trainable parameter names of the training graph, in canonical (base) named_parameters
    order — i.e. ``base.<name>`` for each trainable ``name`` in ``trainable_names(model)``.

    This is the order the flat vector uses; ET's ``TrainingModule::named_parameters`` returns a map
    keyed alphabetically, so the C++ ``getFlatParams``/``setFlatParams`` must project ET's map back
    onto THIS sequence or the flat blocks transpose (the M1 ordering gotcha)."""
    return [f"base.{n}" for n in trainable_names(model)]


def export_trainable_pte(model: nn.Module, example_inputs: tuple[torch.Tensor, torch.Tensor],
                         max_batch: int | None = None) -> bytes:
    """Return .pte bytes for a TRAINABLE graph: forward(x, y) -> (cross_entropy, prediction) with a
    captured backward pass. Load it with ET's TrainingModule (execute_forward_backward + optimizer).

    Frozen (requires_grad=False) layers are baked as constants and get no gradient, so only the
    trainable params (``training_trainable_names(model)``) are optimised — matching the framework's
    FedAvg update, which leaves frozen layers fixed. ``max_batch`` as in export_functional_pte."""
    from executorch.exir import to_edge
    from torch.export.experimental import _export_forward_backward

    wrapper = _TrainingGraph(model)
    x, y = example_inputs
    batch = _batch_dim(max_batch)
    ep = export(wrapper, (x, y), strict=True,
                dynamic_shapes=None if batch is None else ({0: batch}, {0: batch}))
    ep = _export_forward_backward(ep)
    return to_edge(ep).to_executorch().buffer


def dropout_mask_shapes(model: nn.Module, example_x: torch.Tensor) -> list[tuple[int, ...]]:
    """The per-example activation shape at each dropout layer, in dropout_layers() order: the masks a masked program
    takes, read from one forward pass rather than from the architecture."""
    shapes: list[tuple[int, ...]] = []
    hooks = [m.register_forward_hook(lambda _m, _i, out: shapes.append(tuple(out.shape[1:])))
             for _, m in model.named_modules() if isinstance(m, nn.Dropout)]
    was_training = model.training
    try:
        # Eval mode, so the pass neither draws from torch's RNG (dropout) nor moves BatchNorm running statistics.
        model.eval()
        with torch.no_grad():
            model(example_x[:1])
    finally:
        model.train(was_training)
        for h in hooks:
            h.remove()
    return shapes


PROBE_LEARNING_RATE = 0.1


def probe_batch(step: int, rows: int, width: int, classes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The qualification probe's synthetic batch for step 1 or 2, labels i mod classes. The native probe builds the
    same batch. The value at flat index n = i * width + j comes from a 32-bit integer hash:

        h = n * 2654435761 + step * 40503;  h ^= h >> 15;  h *= 2246822519;  h ^= h >> 13   (all mod 2^32)
        x = (h mod 17 - 8) / 8

    Every value is exact in float32 and no input is all zeros, so a step moves every layer even of a model whose
    biases start at zero. The rows are independent: a batch of shifted copies of one pattern made a training-mode
    BatchNorm's gradient a cancellation of nearly equal terms, which rounding alone moved by more than the tolerance.
    """
    n = np.arange(rows * width, dtype=np.uint64)
    mask = np.uint64(0xFFFFFFFF)
    h = (n * np.uint64(2654435761) + np.uint64(step) * np.uint64(40503)) & mask
    h ^= h >> np.uint64(15)
    h = (h * np.uint64(2246822519)) & mask
    h ^= h >> np.uint64(13)
    x = torch.from_numpy(((h % np.uint64(17)).astype(np.int64) - 8).astype(np.float32) / np.float32(8))
    return x.view(rows, width), torch.tensor([i % classes for i in range(rows)], dtype=torch.int64)


def probe_losses(model: nn.Module, rows: int, width: int, classes: int, input_shape: tuple[int, ...] | None = None,
                 dtype: torch.dtype = torch.float32) -> list[float]:
    """The probe's two step losses for the model in ``dtype``: two SGD steps from its current weights, in training mode
    as the device program trains (BatchNorm normalises with each batch's statistics; dropout is replaced by all-ones
    masks). The model itself is not changed."""
    shape = tuple(input_shape) if input_shape else (width,)
    if int(torch.tensor(shape).prod()) != width:
        raise ValueError(f"input shape {shape} does not hold {width} values")

    def batch(step):
        x, y = probe_batch(step, rows, width, classes)
        return x.view(rows, *shape).to(dtype), y

    mask_shapes = dropout_mask_shapes(model, batch(1)[0].float())
    wrapper = _MaskedTrainingGraph(copy.deepcopy(model)).to(dtype).train()
    params = [p for p in wrapper.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=PROBE_LEARNING_RATE)
    losses = []
    for step in (1, 2):
        x, y = batch(step)
        masks = tuple(torch.ones(rows, *mask, dtype=dtype) for mask in mask_shapes)
        opt.zero_grad()
        loss, _ = wrapper(x, y, masks)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return losses


PROBE_LOSS_TOLERANCE = 1e-4


def probe_reference(model: nn.Module, rows: int, width: int, classes: int,
                    input_shape: tuple[int, ...] | None = None) -> dict:
    """What a trainable program must report on the probe: two SGD steps from its embedded (export-time) weights.

    The batch is the flat [rows, width] pattern, viewed as [rows, *input_shape] for a model whose examples have more
    than one dimension (an image's [channels, height, width]); the device builds the same values in the same order.
    A masked-dropout program is probed with every mask all ones, so its dropout layers pass activations through
    unchanged; the device does the same. The probe is a property of the artifact, not of a run, so a device can cache
    its result per program digest.

    A probe is only worth recording if rounding cannot move it: the reference is recomputed in float64, and a probe
    whose float32 losses differ from it by a tenth of the tolerance is refused, since a device running the program
    correctly could then fail it (and a wrong one pass).
    """
    shape = tuple(input_shape) if input_shape else (width,)
    losses = probe_losses(model, rows, width, classes, shape)
    exact = probe_losses(model, rows, width, classes, shape, dtype=torch.float64)
    drift = max(abs(a - b) for a, b in zip(losses, exact))
    if drift > PROBE_LOSS_TOLERANCE / 10:
        raise ValueError(f"the probe is not stable under rounding: float32 and float64 differ by {drift:.3g}, over "
                         f"a tenth of its tolerance {PROBE_LOSS_TOLERANCE}")
    return {"rows": rows, "width": width, "classes": classes, "learning_rate": PROBE_LEARNING_RATE,
            **({"input_shape": list(shape)} if len(shape) > 1 else {}),
            "loss_step1": losses[0], "loss_step2": losses[1],
            # A float64 recomputation lands within a tenth of this; the rest leaves room for other CPUs' summation
            # order while rejecting a program that computes something else.
            "loss_tolerance": PROBE_LOSS_TOLERANCE}
