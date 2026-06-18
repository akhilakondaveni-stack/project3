# recommender.py
# This is where the actual matching logic happens.
# Using TF-IDF + cosine similarity like the project guide explains.

import math
from collections import Counter


class Recommender:
    def __init__(self, items):
        self.items = items
        self.vocab = self.get_all_tags()
        self.idf = self.calculate_idf()

    def get_all_tags(self):
        # collect every unique tag across all job roles
        all_tags = set()
        for item in self.items:
            for tag in item["tags"]:
                all_tags.add(tag.lower())
        return sorted(all_tags)

    def calculate_idf(self):
        # idf formula: log(total items / items that have this tag) + 1
        total = len(self.items)
        idf_dict = {}
        for tag in self.vocab:
            count = 0
            for item in self.items:
                if tag in item["tags"]:
                    count += 1
            idf_dict[tag] = math.log(total / (count + 1)) + 1
        return idf_dict

    def make_vector(self, tags):
        # turns a list of tags into a tfidf vector based on the vocab
        tags = [t.lower() for t in tags]
        total_tags = len(tags) if len(tags) > 0 else 1
        counts = Counter(tags)

        vector = []
        for word in self.vocab:
            tf = counts[word] / total_tags
            weight = tf * self.idf.get(word, 0)
            vector.append(weight)
        return vector

    def cosine_similarity(self, vec1, vec2):
        dot = 0
        for i in range(len(vec1)):
            dot += vec1[i] * vec2[i]

        mag1 = math.sqrt(sum(x * x for x in vec1))
        mag2 = math.sqrt(sum(x * x for x in vec2))

        if mag1 == 0 or mag2 == 0:
            return 0
        return dot / (mag1 * mag2)

    def recommend(self, user_tags, top_n=3):
        user_vector = self.make_vector(user_tags)
        results = []

        for item in self.items:
            item_vector = self.make_vector(item["tags"])
            score = self.cosine_similarity(user_vector, item_vector)
            results.append((item["name"], score))

        # sort so the highest score comes first
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_n]