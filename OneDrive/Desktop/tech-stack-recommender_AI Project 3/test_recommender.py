"""
Unit tests for the Tech Stack Recommender Engine.

Run with:  python3 -m unittest test_recommender.py -v
"""

import unittest
from recommender import (
    compute_tf,
    compute_idf,
    cosine_similarity,
    dot_product,
    magnitude,
    recommend,
)


class TestCoreMath(unittest.TestCase):

    def test_dot_product(self):
        self.assertEqual(dot_product([1, 2, 3], [4, 5, 6]), 32)
        self.assertEqual(dot_product([0, 0], [1, 1]), 0)

    def test_magnitude(self):
        self.assertAlmostEqual(magnitude([3, 4]), 5.0)
        self.assertEqual(magnitude([0, 0, 0]), 0.0)

    def test_cosine_similarity_identical_vectors(self):
        
        self.assertAlmostEqual(cosine_similarity([1, 1, 0], [1, 1, 0]), 1.0)

    def test_cosine_similarity_orthogonal_vectors(self):
     
        self.assertAlmostEqual(cosine_similarity([1, 0], [0, 1]), 0.0)

    def test_cosine_similarity_zero_vector_cold_start(self):
       
        self.assertEqual(cosine_similarity([0, 0, 0], [1, 2, 3]), 0.0)

    def test_cosine_similarity_ignores_magnitude(self):
       
        self.assertAlmostEqual(cosine_similarity([1, 1], [2, 2]), 1.0)

    def test_tf_basic(self):
        vocab = ["python", "sql", "java"]
        tf = compute_tf(["python", "python", "sql"], vocab)
        self.assertAlmostEqual(tf["python"], 2 / 3)
        self.assertAlmostEqual(tf["sql"], 1 / 3)
        self.assertEqual(tf["java"], 0)

    def test_idf_rare_term_scores_higher_than_common_term(self):
        dataset = [
            {"role": "A", "skills": ["python", "sql"]},
            {"role": "B", "skills": ["python", "java"]},
            {"role": "C", "skills": ["python", "aws"]},
        ]
        vocab = ["python", "sql", "java", "aws"]
        idf = compute_idf(dataset, vocab)
      
        self.assertGreater(idf["sql"], idf["python"])


class TestRecommendationPipeline(unittest.TestCase):

    def setUp(self):
        self.dataset = [
            {"role": "Backend Developer", "skills": ["java", "python", "sql", "apis"]},
            {"role": "Cloud Architect", "skills": ["aws", "cloud computing", "automation", "docker"]},
            {"role": "Frontend Developer", "skills": ["javascript", "react", "html", "css"]},
        ]

    def test_recommend_returns_top_n_results(self):
        results = recommend(["java", "python", "sql"], self.dataset, top_n=2)
        self.assertLessEqual(len(results), 2)

    def test_recommend_best_match_is_most_relevant(self):
        results = recommend(["java", "python", "sql", "apis"], self.dataset, top_n=1)
        self.assertEqual(results[0][0], "Backend Developer")

    def test_recommend_cold_start_returns_empty(self):
        results = recommend(["unknown1", "unknown2", "unknown3"], self.dataset, top_n=3)
        self.assertEqual(results, [])

    def test_recommend_scores_are_sorted_descending(self):
        results = recommend(["aws", "docker", "automation"], self.dataset, top_n=3)
        scores = [score for _, score in results]
        self.assertEqual(scores, sorted(scores, reverse=True))


if __name__ == "__main__":
    unittest.main()
