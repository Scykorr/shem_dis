from app.data.classification import blocks_external, most_restrictive
from app.providers.base import GenerationRequest, ModelProfile, ProviderError
from app.providers.external import ExternalAdapter
import pytest


def test_restricted_blocks_external():
    assert blocks_external("restricted")
    assert blocks_external("personal")
    assert most_restrictive(["open_aggregated", "restricted"]) == "restricted"
    adapter = ExternalAdapter.__new__(ExternalAdapter)
    adapter.profile = ModelProfile(
        id="e",
        mode="EXTERNAL_API",
        provider_kind="openai_chat",
        base_url="https://api.example.com/v1",
        model_id="x",
    )
    req = GenerationRequest("r", "t", "A01", "x", [], None, 10, 5, extra={"classification": "restricted", "transfer_confirmed": True})
    with pytest.raises(ProviderError) as exc:
        adapter.generate(req)
    assert exc.value.status == "FORBIDDEN_PACKET"
