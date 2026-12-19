from __future__ import annotations

import math
import unittest

from chronoweave import ChronoWeave, ChronoWeaveRetriever, ScoringWeights


class ChronoWeaveRetrieverTests(unittest.TestCase):
    def test_add_texts_and_invoke_returns_auditable_documents(self) -> None:
        now = 1_750_000_000.0
        store = ChronoWeave(
            dimension=128,
            backend="flat",
            decay=math.log(2) / (7 * 86400.0),
            weights=ScoringWeights(semantic=0.45, recency=0.15, evidence=0.30, support=0.10),
        )
        retriever = ChronoWeaveRetriever(store, k=2)

        retriever.add_texts(
            ["Outdated API limit is 100 req/min"],
            keys=["doc:old"],
            timestamp=now - 60 * 86400,
            source_id="old-blog",
            source_group="blogs",
            support=1.0,
            contradiction=2.0,
        )
        retriever.add_texts(
            ["Current API limit is 600 req/min per official changelog"],
            keys=["doc:new"],
            timestamp=now - 3600,
            source_id="changelog",
            source_group="vendor-docs",
            support=2.5,
        )

        docs = retriever.retrieve("What is the API rate limit?", now=now)
        self.assertEqual(len(docs), 2)
        self.assertEqual(docs[0].metadata["key"], "doc:new")
        self.assertIn("600 req/min", docs[0].page_content)
        self.assertGreater(docs[0].metadata["score"], docs[1].metadata["score"])

        # LangChain LCEL invoke & legacy get_relevant_documents compatibility
        self.assertEqual(len(retriever.invoke("API limit")), 2)
        self.assertEqual(len(retriever.get_relevant_documents("API limit")), 2)


if __name__ == "__main__":
    unittest.main()
