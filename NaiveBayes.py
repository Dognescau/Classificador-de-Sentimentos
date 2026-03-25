import nltk
from nltk.classify import NaiveBayesClassifier
from nltk.corpus import subjectivity
from nltk.sentiment import SentimentAnalyzer
from nltk.sentiment.util import *

nltk.download('subjectivity')
nltk.download('punkt')
nltk.download('punkt_tab')
n_instances = 100

subj_docs = [
    (sent, 'subj') 
    for sent in subjectivity.sents(categories='subj')[:n_instances]
]

obj_docs = [
    (sent, 'obj') 
    for sent in subjectivity.sents(categories='obj')[:n_instances]
]

print(len(subj_docs), len(obj_docs))
print(subj_docs[0])

train_subj_docs = subj_docs[:80]
test_subj_docs = subj_docs[80:100]
train_obj_docs = obj_docs[:80]
test_obj_docs = obj_docs[80:100]

training_docs = train_subj_docs + train_obj_docs
testing_docs = test_subj_docs + test_obj_docs

sentim_analyzer = SentimentAnalyzer()
all_words_neg = sentim_analyzer.all_words([mark_negation(doc) for doc in training_docs])

unigram_feats = sentim_analyzer.unigram_word_feats(all_words_neg, min_freq=4)
print(len(unigram_feats))
sentim_analyzer.add_feat_extractor(extract_unigram_feats, unigrams=unigram_feats)

training_set = sentim_analyzer.apply_features(training_docs)
test_set = sentim_analyzer.apply_features(testing_docs)

trainer = NaiveBayesClassifier.train
classifier = sentim_analyzer.train(trainer, training_set)

for key, value in sorted(sentim_analyzer.evaluate(test_set).items()):
    print('{0}: {1}'.format(key, value))

while True:
    phrase = input("\nType a phrase (or 'leave' to exit): ")
    if phrase.lower() == "leave":
        break

    tokens = nltk.word_tokenize(phrase)
    tokens_neg = mark_negation(tokens)
    features = extract_unigram_feats(tokens_neg, unigrams=unigram_feats)

    classe = classifier.classify(features)
    print("Predicted class:", classe)