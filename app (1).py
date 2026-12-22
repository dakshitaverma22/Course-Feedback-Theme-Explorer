
import streamlit as st
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter

st.set_page_config(page_title="Course Feedback Explorer",
                   page_icon="📊", layout="wide")

st.title("📊 Course Feedback Theme Explorer")
st.write("Explore student feedback and discover similar comments.")

feedback = [
    "The practical sessions need more time.",
    "The computer lab needs better computers.",
    "Teachers explain topics clearly.",
    "Assignments should be given with more time.",
    "The course content is very useful.",
    "We need more hands-on practice.",
    "The internet connection in the lab is slow.",
    "The teacher explains difficult topics well.",
    "More practical examples should be included.",
    "The classroom needs better facilities.",
    "The course schedule is well organized.",
    "We need additional lab sessions.",
    "The study material is easy to understand.",
    "Assignments are too difficult.",
    "More time should be given for projects.",
    "The teaching method is effective.",
    "The computer systems are outdated.",
    "We need better internet facilities.",
    "The practical classes are helpful.",
    "The course should include industry projects.",
    "Teachers should provide more examples.",
    "The lab sessions are too short.",
    "The syllabus is relevant to current technology.",
    "More doubt-clearing sessions are needed.",
    "The course duration should be increased.",
    "The assignments help us understand concepts.",
    "The classroom environment is comfortable.",
    "We need updated software in the lab.",
    "The teaching pace is sometimes too fast.",
    "More interactive sessions would be useful.",
    "The project guidance is very helpful.",
    "We need more practice exercises.",
    "The course material should be updated.",
    "The lab infrastructure needs improvement.",
    "Teachers are supportive and helpful.",
    "More real-world case studies should be included."
]

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return re.sub(r'\s+', ' ', text).strip()

cleaned = [clean_text(x) for x in feedback]

vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
tfidf_matrix = vectorizer.fit_transform(cleaned)

st.subheader("🔎 Search Similar Feedback")

query = st.text_input(
    "Enter a feedback theme:",
    placeholder="Example: practical sessions need more time"
)

if st.button("Find Similar Feedback"):
    if query.strip():
        query_vector = vectorizer.transform([clean_text(query)])
        scores = cosine_similarity(query_vector, tfidf_matrix).flatten()
        top_indices = scores.argsort()[::-1][:5]

        st.subheader("Top 5 Similar Comments")

        for rank, idx in enumerate(top_indices, 1):
            st.write(f"**{rank}.** {feedback[idx]}")
            st.caption(f"Similarity Score: {scores[idx]:.3f}")

        st.info("Similarity shows textual relevance, not positive or negative sentiment.")

        st.subheader("📌 Frequently Used Terms")
        words = Counter(
            word for comment in cleaned for word in comment.split()
            if word not in vectorizer.get_stop_words()
        )
        common = words.most_common(10)

        st.bar_chart(pd.DataFrame(common, columns=["Word", "Frequency"])
                     .set_index("Word"))
    else:
        st.warning("Please enter a feedback theme.")

st.divider()
st.caption("Course Feedback Theme Explorer | Sample anonymized feedback dataset")
