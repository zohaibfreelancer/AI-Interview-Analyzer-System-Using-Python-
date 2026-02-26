import nltk
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.sentiment import SentimentIntensityAnalyzer

nltk.download('vader_lexicon')

print("Enter Job Description:")
job_description = input()

print("\nEnter Candidate Interview Answers:")
candidate_answers = input()

documents = [job_description, candidate_answers]

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)

similarity_score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
skill_match_percentage = similarity_score * 100

sia = SentimentIntensityAnalyzer()
sentiment = sia.polarity_scores(candidate_answers)

confidence_score = sentiment['compound'] * 100
confidence_score = (confidence_score + 100) / 2

final_score = (0.7 * skill_match_percentage) + (0.3 * confidence_score)

print("\n===== Interview Analysis Report =====")
print(f"Skill Match Score: {skill_match_percentage:.2f}%")
print(f"Confidence Score: {confidence_score:.2f}%")
print(f"Final Interview Score: {final_score:.2f}%")

if final_score > 75:
    print("Result: Strong Candidate")
elif final_score > 50:
    print("Result: Average Candidate")
else:
    print("Result: Needs Improvement")