"""
classifiers.py
--------------
THE MAZE RUNNER - Mini Project 3: Classification

This is where you write your classifiers (Questions 1-4).

Every classifier has the same two methods:
    train(data, labels)    learns from the training examples
    classify(datum)        returns the predicted label of ONE example
and classifyAll(data), which is written for you.

  * A numeric example (scorch_map, flare) is a list of numbers, one per
    feature, e.g. [36.9, 71.0, 0.25, ...]. All examples have the same length.
  * A text example (transmissions) is a list of tokens (strings), e.g.
    ['come', 'to', 'the', 'safe', 'haven']. A token may appear several times.
  * Labels are strings, e.g. 'immune' or 'wckd'.
  * Do not change the training data you are given (copy it if you need to).
  * Do not import anything outside the Python standard library (no numpy,
    no scikit-learn). The math module is all you need.
"""

import math

import util


# ----------------------------------------------------------------------
# Q0 (worked example, not graded): the majority vote
# ----------------------------------------------------------------------
class MajorityClassifier:
    """
    Not a real learner: it always predicts the label that was most common in
    the training data. Every classifier you write must beat it. Try it:
        python classify.py -c majority -d flare
    """

    def train(self, data, labels):
        counts = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        # The most common label (ties: the first in alphabetical order).
        self.guess = max(sorted(counts), key=lambda label: counts[label])

    def classify(self, datum):
        return self.guess

    def classifyAll(self, data):
        return [self.classify(d) for d in data]


# ----------------------------------------------------------------------
# Q1: distances and feature scaling
# ----------------------------------------------------------------------
def euclideanDistance(a, b):
    return math.dist(a, b)


def manhattanDistance(a, b):
    return sum(abs(x - y) for x, y in zip(a, b))


class MinMaxScaler:
    def fit(self, data):
        self.mins = []
        self.maxs = []
        for feature in zip(*data):
            self.mins.append(min(feature))
            self.maxs.append(max(feature))
        return self

    def transform(self, data):
        return [
            [
                (value - minimum) / (maximum - minimum) if maximum != minimum else 0.0
                for value, minimum, maximum in zip(example, self.mins, self.maxs)
            ]
            for example in data
        ]


# ----------------------------------------------------------------------
# Q2: k-nearest neighbours
# ----------------------------------------------------------------------
class KNNClassifier:
    def __init__(self, k=1, distance=euclideanDistance):
        self.k = k
        self.distance = distance

    def train(self, data, labels):
        self.training_data = data
        self.training_labels = labels
        self.labels = sorted(set(labels))

    def neighbours(self, datum):
        ranked_examples = sorted(
            (self.distance(datum, example), index)
            for index, example in enumerate(self.training_data)
        )
        return [index for _, index in ranked_examples[:self.k]]

    def classify(self, datum):
        votes = {}
        for index in self.neighbours(datum):
            label = self.training_labels[index]
            votes[label] = votes.get(label, 0) + 1

        return max(votes, key=votes.get)

    def classifyAll(self, data):
        return [self.classify(d) for d in data]


# ----------------------------------------------------------------------
# Q3 and Q4: Naive Bayes for text
# ----------------------------------------------------------------------
class NaiveBayesClassifier:
    """
    Bernoulli Naive Bayes over tokens, with Laplace (add-k) smoothing
    (Lecture 12, the spam filter).

    A document is a list of tokens, but the classifier only looks at WHICH
    vocabulary tokens are present and which are absent. How often a token
    occurs does not matter: ['safe', 'safe', 'haven'] is the same as
    ['haven', 'safe']. Every token of the vocabulary is a feature with two
    values, present or absent.
    """

    def __init__(self, smoothing=1.0):
        self.smoothing = smoothing      # the k of add-k smoothing (k > 0)

    # Q3 ---------------------------------------------------------------
    def train(self, documents, labels):
        """
        Q3: counts everything the classifier needs. Afterwards:
          self.labels      the sorted list of distinct labels
          self.vocabulary  the set of all tokens in the training documents
        and prior and likelihood below can answer from your counts.
        Count DOCUMENTS, not occurrences: a token that occurs three times in
        one document counts once for that document.
        """
        self.labels = sorted(set(labels))
        self.vocabulary = set()
        self.totalDocs = len(documents)

        # number of documents for each label
        self.docCount = {}
        # for each label: how many of its documents contain each token
        self.tokenDocCount = {}

        for label in self.labels:
            self.docCount[label] = 0
            self.tokenDocCount[label] = {}

        for i in range(len(documents)):
            label = labels[i]
            self.docCount[label] = self.docCount[label] + 1

            # set() makes repeated tokens count only once
            uniqueTokens = set(documents[i])

            for token in uniqueTokens:
                self.vocabulary.add(token)
                counts = self.tokenDocCount[label]
                if token in counts:
                    counts[token] = counts[token] + 1
                else:
                    counts[token] = 1

    def prior(self, label):
        """
        Q3: P(label) = (number of training documents with this label)
                       / (number of training documents)
        """
        return self.docCount[label] / self.totalDocs

    def likelihood(self, token, label):
        """
        Q3: P(token is present | label), the probability that a document
        with this label contains the token, with add-k smoothing,
        k = self.smoothing:

            docsWith(token, label) + k
            --------------------------
               docs(label) + 2 * k

        docsWith(token, label): how many training documents with this label
        contain the token (at least once); docs(label): how many training
        documents have this label. The 2 is there because a token has two
        possible values, present and absent (with k = 1 this is the
        (count + 1) / (emails in class + 2) of the lecture).
        You only need to handle tokens that are in the vocabulary.
        """
        k = self.smoothing
        docsWith = self.tokenDocCount[label].get(token, 0)
        docsOfLabel = self.docCount[label]
        return (docsWith + k) / (docsOfLabel + 2 * k)

    # Q4 ---------------------------------------------------------------
    def logJointProbabilities(self, document):
        """
        Q4: returns a dictionary {label: log P(label, document)} with one
        entry per label, where

            log P(label, document) = log P(label)
                + sum over EVERY token w of the vocabulary of
                      log P(w | label)        if w is in the document
                      log (1 - P(w | label))  if w is not in the document

        Absent tokens count too: they are evidence. A token that occurs
        twice in the document counts once. Tokens of the document that are
        not in the vocabulary are ignored. Use math.log: the product of
        |vocabulary| probabilities is 0.0 in floating point for a large
        vocabulary (underflow).
        """
        tokensInDocument = set(document)
        result = {}

        for label in self.labels:
            total = math.log(self.prior(label))

            for token in self.vocabulary:
                p = self.likelihood(token, label)
                if token in tokensInDocument:
                    total = total + math.log(p)
                else:
                    total = total + math.log(1 - p)

            result[label] = total

        return result

    def classify(self, document):
        """
        Q4: the label with the highest log joint probability (ties: the first
        of them in self.labels).
        """
        joint = self.logJointProbabilities(document)
        bestLabel = None
        bestScore = None

        for label in self.labels:
            # strict ">" keeps the first label on a tie
            if bestLabel is None or joint[label] > bestScore:
                bestLabel = label
                bestScore = joint[label]

        return bestLabel

    def posteriors(self, document):
        """
        Q4: returns {label: P(label | document)}. The values must add up to 1.
        Compute them from the log joint probabilities without underflow:
        util.logSumExp will help.
        """
        joint = self.logJointProbabilities(document)
        total = util.logSumExp(list(joint.values()))
        result = {}

        for label in self.labels:
            result[label] = math.exp(joint[label] - total)

        return result

    def classifyAll(self, documents):
        return [self.classify(d) for d in documents]