"""Every non-200 gateway reply raises; none is returned as a model response."""

import httpx
import pytest
from botocore.exceptions import ClientError

from lobster.config.providers.gateway_bedrock_client import GatewayBedrockClient


@pytest.fixture
def gateway(monkeypatch):
    """Route the client's httpx traffic to a scripted status and body."""
    reply = {}
    real_client = httpx.Client

    def handler(request):
        return httpx.Response(reply["status"], json=reply["body"])

    def client(*args, **kwargs):
        return real_client(*args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "Client", client)

    def set_reply(status, body):
        reply.update(status=status, body=body)
        return GatewayBedrockClient(
            endpoint="https://gateway.example", token_fn=lambda: "tok"
        )

    return set_reply


@pytest.mark.parametrize(
    "status, code",
    [
        (400, "ValidationException"),
        (404, "ResourceNotFoundException"),
        (409, "GatewayError"),
    ],
)
def test_converse_raises_on_client_error_status(gateway, status, code):
    client = gateway(status, {"detail": "model id is not known"})

    with pytest.raises(ClientError) as exc_info:
        client.converse(modelId="m", messages=[])

    assert exc_info.value.response["Error"]["Code"] == code
    assert "model id is not known" in str(exc_info.value)


def test_converse_stream_raises_on_400(gateway):
    client = gateway(400, {"detail": "bad request"})

    with pytest.raises(ClientError) as exc_info:
        client.converse_stream(modelId="m", messages=[])

    assert exc_info.value.response["Error"]["Code"] == "ValidationException"
