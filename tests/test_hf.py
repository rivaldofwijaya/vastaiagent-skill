import pytest

from fixtures import load
from vastlib import api
from vastlib import hf


def geometry():
    return hf.parse_config(
        "meta-llama/Llama-3.1-8B-Instruct",
        load("hf_llama31_8b_config.json"),
        load("hf_safetensors_index.json"),
    )


def test_parse_config_reads_real_geometry():
    info = geometry()
    assert info.num_layers == 32
    assert info.hidden_size == 4096
    assert info.num_attention_heads == 32
    assert info.num_key_value_heads == 8
    assert info.max_position_embeddings == 131072
    assert info.architecture == "LlamaForCausalLM"


def test_head_dim_derived_when_absent():
    assert geometry().head_dim == 4096 // 32


def test_head_dim_prefers_explicit_field():
    config = dict(load("hf_llama31_8b_config.json"))
    config["head_dim"] = 96
    info = hf.parse_config("x/y", config, None)
    assert info.head_dim == 96


def test_param_count_comes_from_safetensors_index_when_present():
    info = geometry()
    # total_size is bytes at the stored dtype (bf16 = 2 bytes/param)
    assert info.param_count == 16060522496 // 2
    assert info.param_source_is_index()


def test_param_count_estimated_from_geometry_without_index():
    info = hf.parse_config("x/y", load("hf_llama31_8b_config.json"), None)
    assert not info.param_source_is_index()
    # estimate must land within 10% of the true 8.03B
    assert 7.2e9 < info.param_count < 8.9e9


def test_gqa_is_not_treated_as_mha():
    info = geometry()
    assert info.num_key_value_heads < info.num_attention_heads


def test_missing_required_field_raises_unsupported_architecture():
    config = dict(load("hf_llama31_8b_config.json"))
    del config["num_hidden_layers"]
    with pytest.raises(hf.UnsupportedArchitecture) as excinfo:
        hf.parse_config("x/y", config, None)
    assert "num_hidden_layers" in str(excinfo.value)


def test_missing_kv_heads_falls_back_to_mha_not_error():
    config = dict(load("hf_llama31_8b_config.json"))
    del config["num_key_value_heads"]
    info = hf.parse_config("x/y", config, None)
    assert info.num_key_value_heads == info.num_attention_heads


def test_gated_model_401_reports_hf_token(monkeypatch):
    import io
    import urllib.error

    class Opener:
        def open(self, request, timeout=None):
            raise urllib.error.HTTPError(
                request.get_full_url(), 401, "Unauthorized", {}, io.BytesIO(b"gated")
            )

    with pytest.raises(hf.GatedModelError) as excinfo:
        hf.fetch_geometry("meta-llama/Llama-3.1-8B-Instruct", token=None, opener=Opener())
    message = str(excinfo.value)
    assert "HF_TOKEN" in message
    assert "gated" in message.lower() or "access" in message.lower()


def test_tls_failure_reports_exact_remediation_and_never_downgrades():
    import ssl
    import urllib.error

    class Opener:
        def open(self, request, timeout=None):
            raise urllib.error.URLError(
                ssl.SSLCertVerificationError("unable to get local issuer")
            )

    with pytest.raises(api.TlsError) as excinfo:
        hf.fetch_geometry(
            "meta-llama/Llama-3.1-8B-Instruct",
            opener=Opener(),
        )
    message = str(excinfo.value)
    assert "certificate" in message.lower()
    assert (
        "Install Certificates.command" in message
        or "ca-certificates" in message
    )
    assert "NOT downgraded" in message


def test_fetch_sends_bearer_token_when_provided():
    import io
    import json

    seen = []

    class Opener:
        def open(self, request, timeout=None):
            seen.append(request)
            body = load("hf_llama31_8b_config.json") if "config.json" in request.get_full_url() \
                else load("hf_safetensors_index.json")
            return io.BytesIO(json.dumps(body).encode("utf-8"))

    hf.fetch_geometry("meta-llama/Llama-3.1-8B-Instruct", token="hf_abc", opener=Opener())
    assert seen[0].get_header("Authorization") == "Bearer hf_abc"


def test_missing_index_is_not_fatal():
    import io
    import json
    import urllib.error

    class Opener:
        def open(self, request, timeout=None):
            if "config.json" in request.get_full_url():
                return io.BytesIO(
                    json.dumps(load("hf_llama31_8b_config.json")).encode("utf-8")
                )
            raise urllib.error.HTTPError(
                request.get_full_url(), 404, "Not Found", {}, io.BytesIO(b"")
            )

    info = hf.fetch_geometry("x/y", token=None, opener=Opener())
    assert not info.param_source_is_index()
