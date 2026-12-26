"""Keep the original Graph document job entry point available."""

from dfo_apis.graph.release_documents import main
from dfo_apis.graph.release_documents import prepare as prepare
from dfo_apis.graph.release_documents import prepare_catalogue as prepare_catalogue

if __name__ == "__main__":
    main()
