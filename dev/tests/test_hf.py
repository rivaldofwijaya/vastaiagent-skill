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


class _RouteOpener:
    """Serves canned JSON per URL substring; 404s anything unrouted."""

    def __init__(self, routes):
        self.routes = routes
        self.seen = []

    def open(self, request, timeout=None):
        import io
        import json as json_module
        import urllib.error

        url = request.get_full_url()
        self.seen.append(url)
        for fragment, body in self.routes.items():
            if fragment in url:
                return io.BytesIO(json_module.dumps(body).encode("utf-8"))
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b""))


def gguf_repo_api_payload():
    return {
        "cardData": {"base_model": "vendor/Base-27B"},
        "siblings": [
            {"rfilename": "README.md"},
            {"rfilename": "Model-Q8_0.gguf"},
            {"rfilename": "Model-Q4_K_M.gguf"},
            {"rfilename": "mmproj-Model-F16.gguf"},
        ],
    }


def test_gguf_only_repo_is_sized_against_the_base_repo_it_names():
    opener = _RouteOpener({
        "api/models/vendor/Model-GGUF": gguf_repo_api_payload(),
        "vendor/Base-27B/resolve/main/config.json": load("hf_llama31_8b_config.json"),
    })
    info = hf.fetch_geometry("vendor/Model-GGUF", opener=opener)

    # The repository to serve and the repository sized against are recorded separately.
    assert info.repo_id == "vendor/Model-GGUF"
    assert info.geometry_repo_id == "vendor/Base-27B"
    assert info.geometry_is_borrowed()
    assert info.num_layers == 32


def test_gguf_only_repo_reports_its_servable_files_and_projectors():
    opener = _RouteOpener({
        "api/models/vendor/Model-GGUF": gguf_repo_api_payload(),
        "vendor/Base-27B/resolve/main/config.json": load("hf_llama31_8b_config.json"),
    })
    info = hf.fetch_geometry("vendor/Model-GGUF", opener=opener)
    assert info.gguf_files == ("Model-Q4_K_M.gguf", "Model-Q8_0.gguf")
    assert info.mmproj_files == ("mmproj-Model-F16.gguf",)


def test_gguf_repo_without_a_base_model_refuses_rather_than_guessing():
    payload = gguf_repo_api_payload()
    payload["cardData"] = {}
    opener = _RouteOpener({"api/models/vendor/Model-GGUF": payload})
    with pytest.raises(hf.UnsupportedArchitecture) as excinfo:
        hf.fetch_geometry("vendor/Model-GGUF", opener=opener)
    assert "--serve-model" in str(excinfo.value)


def test_a_genuinely_missing_repo_still_reports_the_config_404():
    opener = _RouteOpener({})
    with pytest.raises(hf.ModelInfoError) as excinfo:
        hf.fetch_geometry("nobody/nothing", opener=opener)
    message = str(excinfo.value)
    assert "config.json" in message
    assert "repository id" in message


def test_layer_types_are_read_from_the_config():
    config = dict(load("hf_llama31_8b_config.json"))
    config["layer_types"] = (
        ["linear_attention"] * 3 + ["full_attention"]
    ) * 8
    info = hf.parse_config("vendor/hybrid", config, None)
    assert info.num_cache_layers == 8
    assert info.cache_layers_source == "layer_types"


def test_unrecognised_layer_type_is_assumed_to_cache():
    config = dict(load("hf_llama31_8b_config.json"))
    config["num_hidden_layers"] = 4
    config["layer_types"] = ["full_attention", "sliding_attention", "chunked", "whatever"]
    info = hf.parse_config("vendor/unknown", config, None)
    assert info.num_cache_layers == 4


def test_a_transport_failure_is_not_reported_as_a_bad_repo_id():
    """An HF outage must not tell the operator their repository id is wrong."""
    import io
    import urllib.error

    class Opener:
        def open(self, request, timeout=None):
            url = request.get_full_url()
            if "config.json" in url:
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b""))
            raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, io.BytesIO(b""))

    with pytest.raises(hf.ModelInfoError) as excinfo:
        hf.fetch_geometry("vendor/Model-GGUF", opener=Opener())
    message = str(excinfo.value)
    assert "503" in message
    assert "Check the repository id" not in message


def test_a_gated_base_repository_still_asks_for_a_token():
    import io
    import urllib.error

    class Opener:
        def open(self, request, timeout=None):
            import json as json_module

            url = request.get_full_url()
            if "api/models" in url:
                return io.BytesIO(
                    json_module.dumps(gguf_repo_api_payload()).encode("utf-8"))
            if "vendor/Base-27B" in url:
                raise urllib.error.HTTPError(url, 403, "Forbidden", {}, io.BytesIO(b""))
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b""))

    with pytest.raises(hf.GatedModelError) as excinfo:
        hf.fetch_geometry("vendor/Model-GGUF", opener=Opener())
    assert "HF_TOKEN" in str(excinfo.value)


def test_a_base_model_that_is_itself_gguf_only_stops_after_one_hop():
    outer = gguf_repo_api_payload()
    inner = {"cardData": {"base_model": "vendor/Third"},
             "siblings": [{"rfilename": "Base.gguf"}]}
    opener = _RouteOpener({
        "api/models/vendor/Model-GGUF": outer,
        "api/models/vendor/Base-27B": inner,
    })
    with pytest.raises(hf.UnsupportedArchitecture) as excinfo:
        hf.fetch_geometry("vendor/Model-GGUF", opener=opener)
    message = str(excinfo.value)
    # Names both repositories, so the operator can see how it got there.
    assert "vendor/Model-GGUF" in message
    assert "vendor/Base-27B" in message
    assert "api/models/vendor/Third" not in " ".join(opener.seen)


def test_base_model_given_as_a_list_or_mapping_is_unwrapped():
    for card_value in (["vendor/Base-27B"], {"repo": "vendor/Base-27B"}):
        payload = gguf_repo_api_payload()
        payload["cardData"] = {"base_model": card_value}
        opener = _RouteOpener({
            "api/models/vendor/Model-GGUF": payload,
            "vendor/Base-27B/resolve/main/config.json": load("hf_llama31_8b_config.json"),
        })
        info = hf.fetch_geometry("vendor/Model-GGUF", opener=opener)
        assert info.geometry_repo_id == "vendor/Base-27B", card_value


def test_an_unusable_base_model_value_is_refused_not_turned_into_a_url():
    payload = gguf_repo_api_payload()
    payload["cardData"] = {"base_model": 12345}
    opener = _RouteOpener({"api/models/vendor/Model-GGUF": payload})
    with pytest.raises(hf.UnsupportedArchitecture):
        hf.fetch_geometry("vendor/Model-GGUF", opener=opener)
    assert not any("12345" in url for url in opener.seen)


def test_uppercase_mmproj_filenames_are_not_offered_as_servable_weights():
    payload = gguf_repo_api_payload()
    payload["siblings"] = [
        {"rfilename": "MMProj-Model-F16.gguf"}, {"rfilename": "Model-Q8_0.gguf"}]
    opener = _RouteOpener({
        "api/models/vendor/Model-GGUF": payload,
        "vendor/Base-27B/resolve/main/config.json": load("hf_llama31_8b_config.json"),
    })
    info = hf.fetch_geometry("vendor/Model-GGUF", opener=opener)
    assert info.gguf_files == ("Model-Q8_0.gguf",)
    assert info.mmproj_files == ("MMProj-Model-F16.gguf",)


def test_probe_serving_repo_identifies_a_gguf_distribution():
    """The live check that stops a GGUF repo reaching vLLM; stubbed everywhere else."""
    opener = _RouteOpener({"api/models/vendor/Model-GGUF": gguf_repo_api_payload()})
    probe = hf.probe_serving_repo("vendor/Model-GGUF", opener=opener)
    assert probe["is_gguf"] is True
    assert probe["has_config"] is False
    assert probe["gguf_files"] == ("Model-Q4_K_M.gguf", "Model-Q8_0.gguf")


def test_probe_serving_repo_reports_safetensors_as_not_gguf():
    opener = _RouteOpener({
        "vendor/Mirror/resolve/main/config.json": load("hf_llama31_8b_config.json"),
        "api/models/vendor/Mirror": {"siblings": [{"rfilename": "model.safetensors"}]},
    })
    probe = hf.probe_serving_repo("vendor/Mirror", opener=opener)
    assert probe["is_gguf"] is False
    assert probe["has_config"] is True


def test_probe_serving_repo_raises_for_a_repository_that_does_not_exist():
    with pytest.raises(hf.RepoNotFoundError):
        hf.probe_serving_repo("nobody/nothing", opener=_RouteOpener({}))


def test_the_first_base_model_listed_is_the_one_sized_against():
    """A card listing several bases must resolve deterministically, not to the last."""
    payload = gguf_repo_api_payload()
    payload["cardData"] = {"base_model": ["vendor/Base-27B", "vendor/Other-Base"]}
    opener = _RouteOpener({
        "api/models/vendor/Model-GGUF": payload,
        "vendor/Base-27B/resolve/main/config.json": load("hf_llama31_8b_config.json"),
        "vendor/Other-Base/resolve/main/config.json": load("hf_llama31_8b_config.json"),
    })
    info = hf.fetch_geometry("vendor/Model-GGUF", opener=opener)
    assert info.geometry_repo_id == "vendor/Base-27B"
    assert not any("Other-Base" in url for url in opener.seen)


def gguf_repo_api_payload_with_sizes():
    """The ?blobs=true response shape: `siblings` entries gain `size`."""
    return {
        "cardData": {"base_model": "vendor/Base-27B"},
        "siblings": [
            {"rfilename": "README.md", "size": 1024},
            {"rfilename": "Model-Q8_0.gguf", "size": 8_051_285_536,
             "lfs": {"size": 8_051_285_536}},
            {"rfilename": "Model-Q4_K_M.gguf", "size": 2_381_344_032,
             "lfs": {"size": 2_381_344_032}},
            {"rfilename": "mmproj-Model-F16.gguf", "size": 600_000_000},
        ],
    }


def test_repo_info_reads_file_sizes():
    opener = _RouteOpener({"api/models/vendor/Model-GGUF":
                           gguf_repo_api_payload_with_sizes()})
    info = hf.fetch_repo_info("vendor/Model-GGUF", opener=opener)
    assert info["file_sizes"]["Model-Q4_K_M.gguf"] == 2_381_344_032
    assert info["file_sizes"]["mmproj-Model-F16.gguf"] == 600_000_000


def test_repo_info_requests_blob_sizes():
    """Without ?blobs=true the plain /api/models response carries no size field."""
    opener = _RouteOpener({"api/models/vendor/Model-GGUF":
                           gguf_repo_api_payload_with_sizes()})
    hf.fetch_repo_info("vendor/Model-GGUF", opener=opener)
    assert any("blobs=true" in url for url in opener.seen), opener.seen


def test_a_file_without_a_size_is_absent_rather_than_zero():
    """A zero-byte estimate reads as a fact. Absence reads as unknown, which is true."""
    payload = gguf_repo_api_payload_with_sizes()
    payload["siblings"][1] = {"rfilename": "Model-Q8_0.gguf"}
    opener = _RouteOpener({"api/models/vendor/Model-GGUF": payload})
    info = hf.fetch_repo_info("vendor/Model-GGUF", opener=opener)
    assert "Model-Q8_0.gguf" not in info["file_sizes"]
    assert info["file_sizes"]["Model-Q4_K_M.gguf"] == 2_381_344_032


def test_lfs_size_is_used_when_the_top_level_size_is_missing():
    payload = gguf_repo_api_payload_with_sizes()
    payload["siblings"][2] = {"rfilename": "Model-Q4_K_M.gguf",
                              "lfs": {"size": 2_381_344_032}}
    opener = _RouteOpener({"api/models/vendor/Model-GGUF": payload})
    info = hf.fetch_repo_info("vendor/Model-GGUF", opener=opener)
    assert info["file_sizes"]["Model-Q4_K_M.gguf"] == 2_381_344_032


def test_geometry_carries_the_gguf_file_sizes():
    opener = _RouteOpener({
        "api/models/vendor/Model-GGUF": gguf_repo_api_payload_with_sizes(),
        "vendor/Base-27B/resolve/main/config.json": load("hf_llama31_8b_config.json"),
    })
    info = hf.fetch_geometry("vendor/Model-GGUF", opener=opener)
    assert info.file_size("Model-Q4_K_M.gguf") == 2_381_344_032
    assert info.file_size("not-in-the-repo.gguf") is None
    # A plain safetensors geometry has no file sizes and must not pretend otherwise.
    plain = hf.parse_config("x/y", load("hf_llama31_8b_config.json"), None)
    assert plain.file_sizes == ()
    assert plain.file_size("anything") is None
