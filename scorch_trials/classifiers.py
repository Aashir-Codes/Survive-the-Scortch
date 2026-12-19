import math

import util


class MajorityClassifier:
    def train(self, data, labels):
        # count every label and keep most common one
        counts = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        self.guess = max(sorted(counts), key=lambda label: counts[label])

    def classify(self, datum):
        # return saved most common label
        return self.guess

    def classifyAll(self, data):
        # predict label for every item in data list
        return [self.classify(d) for d in data]


def euclideanDistance(a, b):
    # find straight line distance between two point
    return math.dist(a, b)


def manhattanDistance(a, b):
    # add absolute difference of every feature
    return sum(abs(x - y) for x, y in zip(a, b))


class MinMaxScaler:
    def fit(self, data):
        # find min and max value for every column
        self.mins = []
        self.maxs = []
        for feature in zip(*data):
            self.mins.append(min(feature))
            self.maxs.append(max(feature))
        return self

    def transform(self, data):
        # change every feature to 0 to 1 scale and put 0 if min same as max
        return [
            [
                (value - minimum) / (maximum - minimum) if maximum != minimum else 0.0
                for value, minimum, maximum in zip(example, self.mins, self.maxs)
            ]
            for example in data
        ]


class KNNClassifier:
    def __init__(self, k=1, distance=euclideanDistance):
        # save k value and distance function
        self.k = k
        self.distance = distance

    def train(self, data, labels):
        # store train data and labels and sort unique label
        self.training_data = data
        self.training_labels = labels
        self.labels = sorted(set(labels))

    def neighbours(self, datum):
        # compute distance to all train example then sort and take first k index
        ranked_examples = sorted(
            (self.distance(datum, example), index)
            for index, example in enumerate(self.training_data)
        )
        return [index for _, index in ranked_examples[:self.k]]

    def classify(self, datum):
        # count votes from k nearest neighbour and return label with most vote
        votes = {}
        for index in self.neighbours(datum):
            label = self.training_labels[index]
            votes[label] = votes.get(label, 0) + 1
        return max(votes, key=votes.get)

    def classifyAll(self, data):
        # classify every example in data list
        return [self.classify(d) for d in data]


class NaiveBayesClassifier:
    def __init__(self, smoothing=1.0):
        # save smoothing value k
        self.smoothing = smoothing

    def train(self, documents, labels):
        # count how many doc have each label and how many doc have each word
        self.labels = sorted(set(labels))
        self.vocabulary = set()
        self.totalDocs = len(documents)
        self.docCount = {}
        self.tokenDocCount = {}
        for label in self.labels:
            self.docCount[label] = 0
            self.tokenDocCount[label] = {}
        for i in range(len(documents)):
            label = labels[i]
            self.docCount[label] = self.docCount[label] + 1
            uniqueTokens = set(documents[i])
            for token in uniqueTokens:
                self.vocabulary.add(token)
                counts = self.tokenDocCount[label]
                if token in counts:
                    counts[token] = counts[token] + 1
                else:
                    counts[token] = 1

    def prior(self, label):
        # divide label doc count by total doc count
        return self.docCount[label] / self.totalDocs

    def likelihood(self, token, label):
        # find word prob for label using add k smoothing
        k = self.smoothing
        docsWith = self.tokenDocCount[label].get(token, 0)
        docsOfLabel = self.docCount[label]
        return (docsWith + k) / (docsOfLabel + 2 * k)

    def logJointProbabilities(self, document):
        # add log prior and log prob of every vocab word present or absent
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
        # pick label with biggest log joint score and keep first on tie
        joint = self.logJointProbabilities(document)
        bestLabel = None
        bestScore = None
        for label in self.labels:
            if bestLabel is None or joint[label] > bestScore:
                bestLabel = label
                bestScore = joint[label]
        return bestLabel

    def posteriors(self, document):
        # turn log joint scores to normal prob that add to 1 using logSumExp
        joint = self.logJointProbabilities(document)
        total = util.logSumExp(list(joint.values()))
        result = {}
        for label in self.labels:
            result[label] = math.exp(joint[label] - total)
        return result

    def classifyAll(self, documents):
        # classify every document in list
        return [self.classify(d) for d in documents]
