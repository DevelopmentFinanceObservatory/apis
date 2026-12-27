"""The native scorer reads the dataset actually named by each answer."""

import httpx
import pytest

from search.eval.v2_datasets import dataset_reader


def test_read_dataset_once_per_case():
    calls = []

    def serve(request):
        calls.append(request.url.path)
        return httpx.Response(200, json={"id": "spec_1", "kind": "base", "definition": {}})

    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        read = dataset_reader("https://example.test/", client=client)
        assert read("spec_1")["id"] == "spec_1"
        assert read("spec_1")["id"] == "spec_1"
    assert calls == ["/v2/datasets/spec_1"]


@pytest.mark.parametrize("body", [{}, {"id": "spec_other", "kind": "base"}, []])
def test_missing_or_different_identity_is_not_a_valid_answer(body):
    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
        ) as client,
        pytest.raises(httpx.RemoteProtocolError),
    ):
        dataset_reader("https://example.test", client=client)("spec_1")


def test_refusal_is_not_an_empty_dataset():
    with (
        httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(404))) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        dataset_reader("https://example.test", client=client)("spec_1")


def test_redirect_does_not_substitute_another_dataset():
    calls = []

    def serve(request):
        calls.append(request.url.path)
        return httpx.Response(308, headers={"Location": "/v2/datasets/spec_other"})

    with (
        httpx.Client(transport=httpx.MockTransport(serve), follow_redirects=True) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        dataset_reader("https://example.test", client=client)("spec_1")
    assert calls == ["/v2/datasets/spec_1"]


def test_only_documented_missing_dataset_is_typed():
    from search.eval.v2_datasets import DatasetUnknown

    body = {"type": "about:blank", "status": 404, "code": "dataset_unknown", "action": "fix"}
    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(404, json=body))
        ) as client,
        pytest.raises(DatasetUnknown),
    ):
        dataset_reader("https://example.test", client=client)("spec_1")
    body["action"] = "retry"
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(404, json=body))
    ) as client:
        with pytest.raises(httpx.HTTPStatusError) as exc:
            dataset_reader("https://example.test", client=client)("spec_1")
        assert not isinstance(exc.value, DatasetUnknown)
