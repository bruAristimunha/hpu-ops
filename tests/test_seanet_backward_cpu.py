"""Run the Gaudi2 SEANet partition fix on CPU AOT graphs, including the bridge's ELU decomposition."""
from types import SimpleNamespace

import pytest
import torch
from functorch.compile import make_boxed_func
from torch._decomp import get_decompositions
from torch._dynamo.backends.common import aot_autograd
from torch.fx.passes.infra.partitioner import CapabilityBasedPartitioner, Partition

from hpu_ops import habana_patch


@pytest.mark.parametrize("case", ["elu", "scale", "plain", "single", "other_model", "nonsquare", "wide_shortcut",
                                  "input_inside_partition"])
def test_seanet_partition_preserves_forward_and_gradients(case):
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            channels = 5 if case == "nonsquare" else 3
            self.main = torch.nn.Conv1d(3, channels, 3)
            if case != "single":
                k = 3 if case == "wide_shortcut" else 1
                self.shortcut = torch.nn.Conv1d(3, channels, k, padding=k // 2)

        def forward(self, x):
            a = torch.nn.functional.elu(x) if case == "elu" else x if case == "plain" else x * 2
            a = self.main(torch.nn.functional.pad(a, (1, 1), "reflect"))
            return a if case == "single" else self.shortcut(x) + a

    origin = type("SEANetConv1d", (), {"__module__": "braindecode.modules.seanet"})
    partitions = []

    def backward(gm, _):
        nodes = [n for n in gm.graph.nodes if n.op == "call_function"]
        for n in list(nodes):
            if n.target == torch.ops.aten.convolution_backward.default and case != "other_model":
                n.meta["fwd_nn_module_stack"] = {"seanet": ("conv", origin)}
                if case == "input_inside_partition" and n.args[2].meta["val"].shape[-1] == 1:
                    with gm.graph.inserting_before(n):
                        alias = gm.graph.call_function(torch.ops.aten.alias.default, (n.args[1],))
                    n.replace_input_with(n.args[1], alias)
                    nodes.append(alias)
        ctx = SimpleNamespace(current_partitions=[Partition(0, nodes)], current_partitions_non_mergeable=[])
        habana_patch.split_seanet_backward(ctx)
        partitions.extend(ctx.current_partitions)
        CapabilityBasedPartitioner(gm, None).fuse_partitions(partitions)
        return make_boxed_func(gm.forward)

    torch.manual_seed(1)
    model = Block()
    x = torch.randn(2, 3, 12, requires_grad=True)
    native = model(x)
    expected = torch.autograd.grad(native.square().mean(), (x, *model.parameters()))
    backend = aot_autograd(
        fw_compiler=lambda gm, _: make_boxed_func(gm.forward), bw_compiler=backward,
        decompositions=get_decompositions([torch.ops.aten.elu.default, torch.ops.aten.elu_backward.default]))
    actual = torch.compile(model, backend=backend, dynamic=False)(x)
    grads = torch.autograd.grad(actual.square().mean(), (x, *model.parameters()))
    torch.testing.assert_close(actual, native)
    torch.testing.assert_close(grads, expected)
    assert len(partitions) == (2 if case in ("elu", "scale") else 1)


def test_seanet_patch_version_hardware_scope_and_undo(monkeypatch):
    import sys
    from types import ModuleType

    backend = ModuleType("habana_frameworks.torch.dynamo.compile_backend")
    calls = []
    original = lambda ctx: calls.append("fuse")  # noqa: E731
    backend.passes = SimpleNamespace(pass_fuse_partitions=original)
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    monkeypatch.setattr(habana_patch, "split_seanet_backward", lambda ctx: calls.append("split"))
    monkeypatch.setattr(torch, "__version__", "2.6.0+hpu_1.21.40-1")
    habana_patch.patch_seanet_backward()()
    assert backend.passes.pass_fuse_partitions is original
    monkeypatch.setattr(torch, "__version__", "2.6.0+hpu_1.21.4-3")
    undo = habana_patch.patch_seanet_backward()
    habana_patch.patch_seanet_backward()()  # A second install owns no additional wrapper.
    for gaudi2, backward, dynamic, expected in [(True, True, False, ["split", "fuse"]),
                                                (False, True, False, ["fuse"]), (True, False, False, ["fuse"]),
                                                (True, True, True, ["fuse"])]:
        calls.clear()
        monkeypatch.setattr(habana_patch.tpc, "_gaudi2", lambda: gaudi2)
        backend.passes.pass_fuse_partitions(SimpleNamespace(is_backward=backward, is_dynamic=dynamic))
        assert calls == expected
    undo()
    undo()
    assert backend.passes.pass_fuse_partitions is original
