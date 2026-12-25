"""The read-only Gaudi bridge flag caches its first lookup for the entire process."""
import os
import sys
from types import SimpleNamespace

import pytest
import torch

import hpu_ops


FLAG = "PT_HPU_FORCE_TANH_FOR_GELU"


def stub_bridge(monkeypatch, device="GAUDI2", version="2.6.0+hpu_1.21.4-3.gitabf798b", available=True):
    calls = []
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setattr(torch, "hpu", SimpleNamespace(is_available=lambda: available), raising=False)
    generations = {"GAUDI": 2, "GAUDI2": 4, "GAUDI3": 5}

    def get_device_type():
        calls.append(device)
        return generations[device]

    types = SimpleNamespace(synDeviceGaudi=2, synDeviceGaudi2=4)
    native = SimpleNamespace(get_device_type=get_device_type, synDeviceType=types)
    monkeypatch.setitem(sys.modules, "habana_frameworks.torch.utils", SimpleNamespace(_experimental_C=native))
    monkeypatch.delenv(FLAG, raising=False)
    return calls


@pytest.mark.parametrize("device", ["GAUDI", "GAUDI2"])
def test_first_lookup_uses_exact_without_setting_child_environment(monkeypatch, device):
    devices = stub_bridge(monkeypatch, device)
    observed = []

    def getter():
        observed.append(os.environ[FLAG])
        return False

    internal = SimpleNamespace(bridge_config=SimpleNamespace(get_pt_hpu_force_tanh_for_gelu=getter))
    monkeypatch.setitem(sys.modules, "habana_frameworks.torch.internal", internal)
    assert not hpu_ops._honor_gelu_approximation()
    assert observed == ["0"] and FLAG not in os.environ and devices == [device]


def test_first_generation_eager_scope(monkeypatch):
    stub_bridge(monkeypatch, "GAUDI")
    monkeypatch.setattr(hpu_ops.tpc, "lazy_mode", lambda: False)
    assert hpu_ops._dispatch.gaudi1_eager("hpu")
    assert not hpu_ops._dispatch.gaudi1_eager("cpu")
    monkeypatch.setattr(hpu_ops.tpc, "lazy_mode", lambda: True)
    assert not hpu_ops._dispatch.gaudi1_eager("hpu")
    stub_bridge(monkeypatch, "GAUDI2")
    monkeypatch.setattr(hpu_ops.tpc, "lazy_mode", lambda: False)
    assert not hpu_ops._dispatch.gaudi1_eager("hpu")


def test_existing_native_cache_is_detected(monkeypatch):
    stub_bridge(monkeypatch)
    internal = SimpleNamespace(bridge_config=SimpleNamespace(get_pt_hpu_force_tanh_for_gelu=lambda: True))
    monkeypatch.setitem(sys.modules, "habana_frameworks.torch.internal", internal)
    assert hpu_ops._honor_gelu_approximation()
    assert FLAG not in os.environ


def test_temporary_environment_is_restored_if_read_fails(monkeypatch):
    stub_bridge(monkeypatch)

    def getter():
        raise RuntimeError("bridge unavailable")

    internal = SimpleNamespace(bridge_config=SimpleNamespace(get_pt_hpu_force_tanh_for_gelu=getter))
    monkeypatch.setitem(sys.modules, "habana_frameworks.torch.internal", internal)
    with pytest.raises(RuntimeError, match="bridge unavailable"):
        hpu_ops._honor_gelu_approximation()
    assert FLAG not in os.environ


@pytest.mark.parametrize("setting", ["0", "1", ""])
def test_explicit_bridge_setting_wins(monkeypatch, setting):
    devices = stub_bridge(monkeypatch)
    monkeypatch.setenv(FLAG, setting)
    hpu_ops._honor_gelu_approximation()
    assert os.environ[FLAG] == setting and not devices


@pytest.mark.parametrize("device,version,available", [("GAUDI3", "2.6.0+hpu_1.21.4-3", True),
                                                     ("GAUDI2", "2.7.0+hpu_1.22.0-1", True),
                                                     ("GAUDI2", "2.7.0+hpu_1.21.4-3", True),
                                                     ("GAUDI2", "2.6.0+hpu_1.21.4-3", False)])
def test_unaffected_hardware_and_bridge_skip_the_flag(monkeypatch, device, version, available):
    stub_bridge(monkeypatch, device, version, available)
    hpu_ops._honor_gelu_approximation()
    assert FLAG not in os.environ
