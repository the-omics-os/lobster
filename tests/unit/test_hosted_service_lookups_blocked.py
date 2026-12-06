"""A test that reaches the Omics-OS or Ollama hosted services sends real requests:
a placeholder key reaches the server as a rejected login. Only real_api tests may."""

import socket

import pytest


@pytest.mark.parametrize(
    "host", ["app.omics-os.com", "tenant.omics-os.com", "omics-os.com", "ollama.com"]
)
def test_a_hosted_service_lookup_is_blocked_and_recorded(
    host, no_hosted_service_lookups
):
    with pytest.raises(socket.gaierror):
        socket.getaddrinfo(host, 443)
    assert no_hosted_service_lookups == [host]
    no_hosted_service_lookups.clear()  # reached on purpose: do not fail this test


def test_other_hosts_resolve_as_before(no_hosted_service_lookups):
    assert socket.getaddrinfo("localhost", 443)
    assert no_hosted_service_lookups == []


def test_the_hosted_catalog_in_unit_tests_is_the_static_one(
    no_hosted_service_lookups,
):
    """Model pickers list the hosted Ollama catalog; unit tests get the static one."""
    from lobster.config.providers.ollama_cloud_provider import OllamaCloudProvider

    names = [model.name for model in OllamaCloudProvider().list_models()]
    assert names == [model.name for model in OllamaCloudProvider.static_models()]
    assert no_hosted_service_lookups == []
