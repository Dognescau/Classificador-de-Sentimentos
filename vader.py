import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk import tokenize
nltk.download('vader_lexicon')

sia = SentimentIntensityAnalyzer()

while True:
    frase = input("Type a phrase (or 'leave' to exit): ")

    if frase.lower() == "leave":
        break

    scores = sia.polarity_scores(frase)
    compound = scores["compound"]

    if compound >= 0.05:
        sentimento = "Positive sentiment"
    elif compound <= -0.05:
        sentimento = "Negative sentiment"
    else:
        sentimento = "Neutral sentiment"

    print(sentimento)
    print("Scores:", scores)