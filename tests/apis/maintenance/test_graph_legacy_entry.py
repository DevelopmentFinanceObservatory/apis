"""The old Graph job entry runs the shared document job."""


def test_both_graph_document_entry_points_run_the_same_job():
    from dfo_apis.graph import release_documents
    from dfo_apis.graph.doors import release_documents as legacy

    assert legacy.main is release_documents.main
    assert legacy.prepare is release_documents.prepare
    assert legacy.prepare_catalogue is release_documents.prepare_catalogue
