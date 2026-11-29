from types import SimpleNamespace

import pytest

requests = pytest.importorskip("requests")

from frequensolve.orchestrator.sites.aws.graphql_client import (  # noqa: E402
    CloudAPIError,
    CloudGraphQLError,
    GraphQLClient,
)


def client():
    return GraphQLClient(
        "https://graphql.example.invalid",
        SimpleNamespace(get_id_token=lambda: "synthetic-id-token"),
    )


@pytest.mark.parametrize("status", [401, 403, 429, 503])
def test_http_error_preserves_status_and_retry_after(monkeypatch, status):
    response = requests.Response()
    response.status_code = status
    if status == 429:
        response.headers["Retry-After"] = "17"
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: response)
    with pytest.raises(CloudAPIError) as error:
        client().execute("query Audit { example }")
    assert error.value.status_code == status
    assert error.value.retry_after_seconds == (17 if status == 429 else None)
    assert error.value.errors == ()


def test_graphql_error_preserves_safe_metadata_and_redacts_request(monkeypatch):
    response = SimpleNamespace(
        status_code=200,
        raise_for_status=lambda: None,
        json=lambda: {
            "data": {"example": None},
            "errors": [
                {
                    "errorType": "PlatformAdminReauthenticationRequired",
                    "message": "Sign in again synthetic-id-token",
                    "errorInfo": {"windowMinutes": 30, "provider": "private"},
                },
                {
                    "errorType": "SimulationCapacityExceeded",
                    "message": "Too many jobs for synthetic-project",
                    "errorInfo": {"reason": "account_concurrent_limit"},
                },
            ],
        },
    )
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: response)
    with pytest.raises(CloudAPIError) as error:
        client().execute("query Audit { example }", {"id": "synthetic-project"})
    assert error.value.status_code == 200
    assert error.value.errors == (
        CloudGraphQLError(
            "Sign in again <redacted>", "PlatformAdminReauthenticationRequired", 30
        ),
        CloudGraphQLError(
            "Too many jobs for <redacted>",
            "SimulationCapacityExceeded",
            reason="account_concurrent_limit",
        ),
    )
    assert "synthetic-id-token" not in str(error.value)
    assert "synthetic-project" not in str(error.value)
