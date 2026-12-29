"""Parameter-driven, structure-aware retrieval.

    from sar.retrieval import Corpus, ask, retrieve, Scope, Budget

    corpus = Corpus.load("data/store/records")
    ev = retrieve(corpus, "How many heads does the base Transformer use?")
    print(ev.render())
"""

from sar.retrieval.spec import Budget, Expand, Intent, QuerySpec, Scope  # noqa: F401
from sar.retrieval.index import Corpus  # noqa: F401
from sar.retrieval.workflow import Evidence, ask, retrieve  # noqa: F401
